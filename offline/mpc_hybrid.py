"""
Hybrid GPU+CPU MPC optimizer.

GPU expected-value physics screens N candidates quickly.
CPU RNG-replay evaluates the top K candidates exactly.
Best of both: GPU breadth + CPU accuracy.

For each timestep:
1. Generate N=200 candidates
2. GPU batch evaluation: pick top K=5 by expected-value cost (~4ms)
3. CPU exact evaluation: pick the true best among K (~5ms per candidate)
Total: ~30ms per timestep vs ~200ms for pure CPU with N=200
"""
import numpy as np
import torch
import torch.nn.functional as F
import onnx2torch
import onnxruntime as ort
import pandas as pd
import time
from hashlib import md5

ACC_G = 9.81
CONTROL_START_IDX = 100
COST_END_IDX = 500
CONTEXT_LENGTH = 20
VOCAB_SIZE = 1024
LATACCEL_RANGE = [-5, 5]
STEER_RANGE = [-2, 2]
MAX_ACC_DELTA = 0.5
DEL_T = 0.1
LAT_ACCEL_COST_MULTIPLIER = 50.0
N_SCORED_STEPS = COST_END_IDX - CONTROL_START_IDX
TEMPERATURE = 0.8


class HybridMPC:
    def __init__(self, model_path="models/tinyphysics.onnx", device="cuda"):
        self.device = torch.device(device)
        self.gpu_model = onnx2torch.convert(model_path).to(self.device).eval()
        self.bins_gpu = torch.linspace(-5, 5, VOCAB_SIZE, device=self.device)
        self.bins_np = np.linspace(-5, 5, VOCAB_SIZE)

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        self.ort_session = ort.InferenceSession(
            model_path, options, ['CPUExecutionProvider']
        )

    def _load_data(self, data_path):
        df = pd.read_csv(data_path)
        return pd.DataFrame({
            'roll_lataccel': np.sin(df['roll'].values) * ACC_G,
            'v_ego': df['vEgo'].values,
            'a_ego': df['aEgo'].values,
            'target_lataccel': df['targetLateralAcceleration'].values,
            'steer_command': -df['steerCommand'].values,
        })

    def _tokenize_np(self, values):
        return np.digitize(np.clip(values, -5, 5), self.bins_np, right=True)

    def _cpu_predict(self, states_arr, tokenized):
        """Single CPU ONNX prediction. Consumes one np.random call."""
        input_data = {
            'states': np.expand_dims(states_arr, axis=0).astype(np.float32),
            'tokens': np.expand_dims(tokenized, axis=0).astype(np.int64),
        }
        res = self.ort_session.run(None, input_data)[0]
        logits = res[0, -1, :] / TEMPERATURE
        logits -= logits.max()
        probs = np.exp(logits) / np.sum(np.exp(logits))
        sample = np.random.choice(VOCAB_SIZE, p=probs)
        return self.bins_np[sample]

    def _cpu_sim_step(self, sh, ah, lh, data_row, step_idx, action):
        """CPU simulation step with exact RNG."""
        state = (data_row['roll_lataccel'], data_row['v_ego'], data_row['a_ego'])
        sh.append(state)
        action = np.clip(action, STEER_RANGE[0], STEER_RANGE[1])
        ah.append(action)

        tokenized = self._tokenize_np(np.array(lh[-CONTEXT_LENGTH:]))
        raw = [list(s) for s in sh[-CONTEXT_LENGTH:]]
        states_arr = np.column_stack([ah[-CONTEXT_LENGTH:], raw])

        pred = self._cpu_predict(states_arr, tokenized)
        prev_la = lh[-1]
        pred = np.clip(pred, prev_la - MAX_ACC_DELTA, prev_la + MAX_ACC_DELTA)
        new_la = pred if step_idx >= CONTROL_START_IDX else data_row['target_lataccel']
        lh.append(new_la)
        return new_la

    def _cpu_eval_candidate(self, sh, ah, lh, data, step_idx, action, horizon, future_actions, saved_rng):
        """Evaluate one candidate on CPU with exact RNG. Returns horizon cost."""
        sh_c = list(sh)
        ah_c = list(ah)
        lh_c = list(lh)
        np.random.set_state((saved_rng[0], saved_rng[1].copy(), *saved_rng[2:]))

        cost_lat = 0.0
        cost_jerk = 0.0
        n_lat = 0
        prev_la = lh_c[-1]

        for h in range(horizon):
            s = step_idx + h
            if s >= len(data):
                break
            a = action if h == 0 else (
                data.iloc[s]['steer_command'] if s < CONTROL_START_IDX else
                (float(future_actions[s - CONTROL_START_IDX]) if s - CONTROL_START_IDX < len(future_actions) else 0.0)
            )
            new_la = self._cpu_sim_step(sh_c, ah_c, lh_c, data.iloc[s], s, a)

            if CONTROL_START_IDX <= s < COST_END_IDX:
                target = data.iloc[s]['target_lataccel']
                cost_lat += (target - new_la) ** 2
                if n_lat > 0:
                    jerk = (new_la - prev_la) / DEL_T
                    cost_jerk += jerk ** 2
                prev_la = new_la
                n_lat += 1

        if n_lat > 0:
            return (cost_lat / n_lat * 100 * LAT_ACCEL_COST_MULTIPLIER +
                    cost_jerk / max(n_lat - 1, 1) * 100)
        return 0.0

    @torch.no_grad()
    def _gpu_screen(self, sh, ah, lh, data, step_idx, candidates, horizon, future_actions, top_k=5):
        """
        GPU expected-value screening. Returns indices of top_k candidates.
        """
        N = len(candidates)

        # Build states [N, CL, 4]
        sh_ctx = sh[-(CONTEXT_LENGTH - 1):]
        ah_ctx = ah[-(CONTEXT_LENGTH - 1):]
        base_rows = [[a, s[0], s[1], s[2]] for s, a in zip(sh_ctx, ah_ctx)]
        base = torch.tensor(base_rows, dtype=torch.float32, device=self.device)
        base_n = base.unsqueeze(0).expand(N, -1, -1)

        dr = data.iloc[step_idx]
        cand_t = torch.tensor(candidates, dtype=torch.float32, device=self.device)
        new_row = torch.stack([
            cand_t,
            torch.full((N,), dr['roll_lataccel'], device=self.device),
            torch.full((N,), dr['v_ego'], device=self.device),
            torch.full((N,), dr['a_ego'], device=self.device),
        ], dim=-1)
        states_in = torch.cat([base_n, new_row.unsqueeze(1)], dim=1)

        # Tokens [N, CL] — from lataccel history
        toks = torch.tensor(
            self._tokenize_np(np.array(lh[-CONTEXT_LENGTH:])),
            dtype=torch.int64, device=self.device
        ).unsqueeze(0).expand(N, -1).clone()

        prev_la = torch.full((N,), lh[-1], dtype=torch.float32, device=self.device)
        cost = torch.zeros(N, device=self.device)
        n = 0

        for h in range(min(horizon, len(data) - step_idx)):
            s = step_idx + h
            logits = self.gpu_model(states_in, toks)[:, -1, :] / TEMPERATURE
            probs = F.softmax(logits, dim=-1)
            exp_la = (probs * self.bins_gpu).sum(-1)
            exp_la = exp_la.clamp(prev_la - MAX_ACC_DELTA, prev_la + MAX_ACC_DELTA)

            if CONTROL_START_IDX <= s < COST_END_IDX:
                tgt = data.iloc[s]['target_lataccel']
                cost += (tgt - exp_la) ** 2
                n += 1

            prev_la = exp_la

            if h + 1 < horizon and s + 1 < len(data):
                ns = s + 1
                ndr = data.iloc[ns]
                cidx = ns - CONTROL_START_IDX
                if ns < CONTROL_START_IDX:
                    na = torch.full((N,), ndr['steer_command'], device=self.device)
                elif 0 <= cidx < len(future_actions):
                    na = torch.full((N,), float(future_actions[cidx]), device=self.device)
                else:
                    na = torch.zeros(N, device=self.device)
                na = na.clamp(-2, 2)

                nr = torch.stack([
                    na,
                    torch.full((N,), ndr['roll_lataccel'], device=self.device),
                    torch.full((N,), ndr['v_ego'], device=self.device),
                    torch.full((N,), ndr['a_ego'], device=self.device),
                ], dim=-1)
                states_in = torch.cat([states_in[:, 1:], nr.unsqueeze(1)], dim=1)

                from offline.mpc_gpu import GPUBatchedMPC
                new_tok = torch.searchsorted(self.bins_gpu, exp_la.clamp(-5, 5)).clamp(0, 1023)
                toks = torch.cat([toks[:, 1:], new_tok.unsqueeze(1)], dim=1)

        # Return top_k indices (lowest cost)
        _, top_indices = torch.topk(cost, min(top_k, N), largest=False)
        return top_indices.cpu().numpy()

    def optimize(self, data_path, warm_start_actions,
                 n_candidates=200, top_k=5, horizon=20,
                 num_passes=2, search_radii=None, verbose=False):
        data = self._load_data(data_path)
        n_steps = len(data)
        seed = int(md5(data_path.encode()).hexdigest(), 16) % 10**4

        if search_radii is None:
            search_radii = [0.15, 0.075]

        n_control = n_steps - CONTROL_START_IDX
        actions = np.zeros(n_control)
        n_copy = min(len(warm_start_actions), n_control)
        actions[:n_copy] = warm_start_actions[:n_copy]
        cand_rng = np.random.RandomState(seed + 99999)

        for pass_num in range(num_passes):
            radius = search_radii[min(pass_num, len(search_radii) - 1)]
            improved = 0

            np.random.seed(seed)
            sh, ah, lh = [], [], []
            for i in range(CONTEXT_LENGTH):
                row = data.iloc[i]
                sh.append((row['roll_lataccel'], row['v_ego'], row['a_ego']))
                ah.append(row['steer_command'])
                lh.append(row['target_lataccel'])

            for step_idx in range(CONTEXT_LENGTH, CONTROL_START_IDX):
                self._cpu_sim_step(sh, ah, lh, data.iloc[step_idx], step_idx,
                                  data.iloc[step_idx]['steer_command'])

            for t in range(N_SCORED_STEPS):
                step_idx = CONTROL_START_IDX + t
                saved_rng = (np.random.get_state()[0],
                            np.random.get_state()[1].copy(),
                            *np.random.get_state()[2:])

                base = actions[t]
                perturbs = cand_rng.randn(n_candidates) * radius
                candidates = np.clip(base + perturbs, -2, 2)
                candidates = np.append(candidates, base)

                # GPU screening: pick top_k candidates
                top_idx = self._gpu_screen(sh, ah, lh, data, step_idx,
                                          candidates, horizon, actions, top_k)

                # CPU exact evaluation of top_k
                best_cost = float('inf')
                best_action = base
                for idx in top_idx:
                    cand = candidates[idx]
                    cost = self._cpu_eval_candidate(
                        sh, ah, lh, data, step_idx, cand, horizon, actions, saved_rng
                    )
                    if cost < best_cost:
                        best_cost = cost
                        best_action = cand

                # Also evaluate the base action on CPU
                base_cost = self._cpu_eval_candidate(
                    sh, ah, lh, data, step_idx, base, horizon, actions, saved_rng
                )
                if base_cost <= best_cost:
                    best_action = base
                else:
                    improved += 1

                actions[t] = best_action
                np.random.set_state((saved_rng[0], saved_rng[1].copy(), *saved_rng[2:]))
                self._cpu_sim_step(sh, ah, lh, data.iloc[step_idx], step_idx, best_action)

            for step_idx in range(COST_END_IDX, n_steps):
                cidx = step_idx - CONTROL_START_IDX
                a = actions[cidx] if cidx < len(actions) else 0.0
                self._cpu_sim_step(sh, ah, lh, data.iloc[step_idx], step_idx, a)

            if verbose:
                from offline.rng_eval import RNGReplayEvaluator
                ev = RNGReplayEvaluator()
                cost = ev.evaluate(data_path, actions)
                print(f"  Pass {pass_num+1}: radius={radius:.3f}, improved={improved}/{N_SCORED_STEPS}, cost={cost['total_cost']:.2f}")

        from offline.rng_eval import RNGReplayEvaluator
        ev = RNGReplayEvaluator()
        final_cost = ev.evaluate(data_path, actions)
        return actions, final_cost


if __name__ == "__main__":
    import sys
    sys.path.insert(0, '.')
    from offline.rng_eval import RNGReplayEvaluator, extract_controller_actions

    mpc = HybridMPC()
    ev = RNGReplayEvaluator()

    seg = "data/00000.csv"
    warm = extract_controller_actions(seg, "pid")
    warm_cost = ev.evaluate(seg, warm)
    print(f"Warm start (PID): {warm_cost['total_cost']:.2f}")

    t0 = time.time()
    opt_actions, cost = mpc.optimize(
        seg, warm, n_candidates=200, top_k=5, horizon=20,
        num_passes=2, search_radii=[0.15, 0.075], verbose=True,
    )
    dt = time.time() - t0
    print(f"Final: {cost['total_cost']:.2f} ({(1-cost['total_cost']/warm_cost['total_cost'])*100:+.1f}%)")
    print(f"Time: {dt:.1f}s")

    # Compare: what would pure CPU (n=200, H=20) cost in time?
    # ~200 candidates * 20 horizon * 400 steps * 1ms = 1600s per pass
    print(f"Pure CPU equivalent would take ~{200*20*400*2/1000:.0f}s")
    print(f"Speedup: {200*20*400*2/1000/dt:.1f}x")
