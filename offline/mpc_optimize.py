"""
Per-segment MPC optimizer using coordinate descent with RNG replay.

For each scored timestep:
1. Save simulation state + numpy RNG state
2. Try N candidate actions, each time restoring state and simulating H steps forward
3. Keep the action that minimizes horizon cost
4. Advance with best action

Cost: ~(N+1) * H * 400 ONNX calls per pass per segment.
"""
import numpy as np
import onnxruntime as ort
import pandas as pd
import time
import copy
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
N_SCORED_STEPS = COST_END_IDX - CONTROL_START_IDX  # 400


def copy_rng():
    s = np.random.get_state()
    return (s[0], s[1].copy(), s[2], s[3], s[4])


def restore_rng(s):
    np.random.set_state((s[0], s[1].copy(), s[2], s[3], s[4]))


class SegmentMPCOptimizer:
    def __init__(self, model_path: str = "models/tinyphysics.onnx"):
        self.bins = np.linspace(LATACCEL_RANGE[0], LATACCEL_RANGE[1], VOCAB_SIZE)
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

    def _tokenize(self, values):
        return np.digitize(np.clip(values, -5, 5), self.bins, right=True)

    def _physics_step(self, state_hist, action_hist, lataccel_hist, data_row, step_idx, action):
        """
        Execute one sim step. Uses global numpy RNG (consumes one draw).
        Returns new current_lataccel.
        Modifies lists in place (appends).
        """
        state = (data_row['roll_lataccel'], data_row['v_ego'], data_row['a_ego'])
        state_hist.append(state)
        action = np.clip(action, STEER_RANGE[0], STEER_RANGE[1])
        action_hist.append(action)

        sim_states = state_hist[-CONTEXT_LENGTH:]
        sim_actions = action_hist[-CONTEXT_LENGTH:]
        past_preds = lataccel_hist[-CONTEXT_LENGTH:]

        tokenized = self._tokenize(np.array(past_preds))
        raw = [list(s) for s in sim_states]
        states_arr = np.column_stack([sim_actions, raw])

        input_data = {
            'states': np.expand_dims(states_arr, axis=0).astype(np.float32),
            'tokens': np.expand_dims(tokenized, axis=0).astype(np.int64),
        }
        res = self.ort_session.run(None, input_data)[0]
        logits = res[0, -1, :] / 0.8
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()
        sample = np.random.choice(VOCAB_SIZE, p=probs)
        pred = self.bins[sample]

        prev_lataccel = lataccel_hist[-1]
        pred = np.clip(pred, prev_lataccel - MAX_ACC_DELTA, prev_lataccel + MAX_ACC_DELTA)

        if step_idx >= CONTROL_START_IDX:
            new_lataccel = pred
        else:
            new_lataccel = data_row['target_lataccel']

        lataccel_hist.append(new_lataccel)
        return new_lataccel

    def _evaluate_candidate(self, state_hist, action_hist, lataccel_hist,
                           data, step_idx, candidate_action, horizon, future_actions):
        """
        Evaluate a candidate action by simulating H steps forward.
        Assumes global RNG is set correctly before calling.
        Returns horizon cost.
        """
        # Deep copy histories (we'll append to them)
        sh = list(state_hist)
        ah = list(action_hist)
        lh = list(lataccel_hist)

        cost_lat = 0.0
        cost_jerk = 0.0
        n_terms = 0

        for h in range(horizon):
            s = step_idx + h
            if s >= len(data):
                break

            # Action
            if h == 0:
                action = candidate_action
            else:
                cidx = s - CONTROL_START_IDX
                if s < CONTROL_START_IDX:
                    action = data.iloc[s]['steer_command']
                elif 0 <= cidx < len(future_actions):
                    action = future_actions[cidx]
                else:
                    action = 0.0

            new_la = self._physics_step(sh, ah, lh, data.iloc[s], s, action)

            # Cost contribution (only in scored window)
            if CONTROL_START_IDX <= s < COST_END_IDX:
                target = data.iloc[s]['target_lataccel']
                cost_lat += (target - new_la) ** 2

                if n_terms > 0:
                    jerk = (new_la - prev_la) / DEL_T
                    cost_jerk += jerk ** 2
                prev_la = new_la
                n_terms += 1

        if n_terms > 0:
            cost = (cost_lat / n_terms * 100 * LAT_ACCEL_COST_MULTIPLIER +
                    cost_jerk / max(n_terms - 1, 1) * 100)
        else:
            cost = 0.0

        return cost

    def optimize(self, data_path, warm_start_actions,
                 n_candidates=50, horizon=6, num_passes=2,
                 search_radii=None, verbose=False):
        data = self._load_data(data_path)
        n_steps = len(data)
        seed = int(md5(data_path.encode()).hexdigest(), 16) % 10**4

        if search_radii is None:
            search_radii = [0.15, 0.075]

        n_control = n_steps - CONTROL_START_IDX
        actions = np.zeros(n_control)
        n_copy = min(len(warm_start_actions), n_control)
        actions[:n_copy] = warm_start_actions[:n_copy]

        # Use a separate RNG for generating candidates (not the simulation RNG)
        cand_rng = np.random.RandomState(seed + 99999)

        for pass_num in range(num_passes):
            radius = search_radii[min(pass_num, len(search_radii) - 1)]
            improved = 0

            # Initialize simulation from scratch
            np.random.seed(seed)
            state_hist = []
            action_hist = []
            lataccel_hist = []

            for i in range(CONTEXT_LENGTH):
                row = data.iloc[i]
                state_hist.append((row['roll_lataccel'], row['v_ego'], row['a_ego']))
                action_hist.append(row['steer_command'])
                lataccel_hist.append(row['target_lataccel'])

            # Warmup: steps 20 to 99
            for step_idx in range(CONTEXT_LENGTH, CONTROL_START_IDX):
                action = data.iloc[step_idx]['steer_command']
                self._physics_step(state_hist, action_hist, lataccel_hist,
                                  data.iloc[step_idx], step_idx, action)

            # Scored steps: 100 to 499
            for t in range(N_SCORED_STEPS):
                step_idx = CONTROL_START_IDX + t

                # Save state before this step
                saved_sh = list(state_hist)
                saved_ah = list(action_hist)
                saved_lh = list(lataccel_hist)
                saved_rng = copy_rng()

                # Generate candidates
                base = actions[t]
                perturbs = cand_rng.randn(n_candidates) * radius
                candidates = np.clip(base + perturbs, STEER_RANGE[0], STEER_RANGE[1])
                candidates = np.append(candidates, base)

                best_cost = float('inf')
                best_action = base

                for cand in candidates:
                    # Restore state to before this step
                    restore_rng(saved_rng)

                    cost = self._evaluate_candidate(
                        list(saved_sh), list(saved_ah), list(saved_lh),
                        data, step_idx, cand, horizon, actions
                    )

                    if cost < best_cost:
                        best_cost = cost
                        best_action = cand

                if best_action != base:
                    actions[t] = best_action
                    improved += 1

                # Advance with best action (from clean state)
                state_hist = saved_sh
                action_hist = saved_ah
                lataccel_hist = saved_lh
                restore_rng(saved_rng)
                self._physics_step(state_hist, action_hist, lataccel_hist,
                                  data.iloc[step_idx], step_idx, best_action)

            # Steps after scoring window (500-599)
            for step_idx in range(COST_END_IDX, n_steps):
                cidx = step_idx - CONTROL_START_IDX
                action = actions[cidx] if cidx < len(actions) else 0.0
                self._physics_step(state_hist, action_hist, lataccel_hist,
                                  data.iloc[step_idx], step_idx, action)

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

    optimizer = SegmentMPCOptimizer()
    evaluator = RNGReplayEvaluator()

    seg = "data/00000.csv"
    warm_actions = extract_controller_actions(seg, "pid")
    warm_cost = evaluator.evaluate(seg, warm_actions)
    print(f"Warm start (PID) cost: {warm_cost['total_cost']:.2f}")

    # Test with small params first
    t0 = time.time()
    opt_actions, cost = optimizer.optimize(
        seg, warm_actions,
        n_candidates=10, horizon=3, num_passes=1,
        search_radii=[0.1], verbose=True,
    )
    dt = time.time() - t0
    print(f"Optimized cost: {cost['total_cost']:.2f}")
    reduction = (1 - cost['total_cost'] / warm_cost['total_cost']) * 100
    print(f"Reduction: {reduction:.1f}%")
    print(f"Time: {dt:.1f}s")
    print(f"Projected (n=50, H=6, 2 passes): ~{dt * (50/10) * (6/3) * 2:.0f}s per segment")
