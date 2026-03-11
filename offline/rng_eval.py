"""
RNG Replay Evaluator: deterministic action-sequence evaluation.

Given a segment CSV path and an array of actions, reproduces the EXACT
same simulation as tinyphysics.py, producing identical costs.

The key insight: tinyphysics.py seeds np.random deterministically per segment.
By replaying the same RNG sequence with different actions, we can evaluate
any action sequence and get the exact cost the submission evaluator would compute.
"""
import numpy as np
import onnxruntime as ort
import pandas as pd
from hashlib import md5
from pathlib import Path

# Constants matching tinyphysics.py exactly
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
FUTURE_PLAN_STEPS = 50  # FPS * 5


class RNGReplayEvaluator:
    """Evaluates action sequences with exact RNG replay."""

    def __init__(self, model_path: str = "models/tinyphysics.onnx"):
        self.bins = np.linspace(LATACCEL_RANGE[0], LATACCEL_RANGE[1], VOCAB_SIZE)

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        self.ort_session = ort.InferenceSession(
            model_path, options, ['CPUExecutionProvider']
        )

    def _load_data(self, data_path: str) -> pd.DataFrame:
        df = pd.read_csv(data_path)
        return pd.DataFrame({
            'roll_lataccel': np.sin(df['roll'].values) * ACC_G,
            'v_ego': df['vEgo'].values,
            'a_ego': df['aEgo'].values,
            'target_lataccel': df['targetLateralAcceleration'].values,
            'steer_command': -df['steerCommand'].values,
        })

    def _tokenize(self, value):
        value = np.clip(value, LATACCEL_RANGE[0], LATACCEL_RANGE[1])
        return np.digitize(value, self.bins, right=True)

    def _decode_token(self, token):
        return self.bins[token]

    def _predict(self, states, tokens):
        """Run ONNX model and sample. Consumes one np.random call."""
        input_data = {
            'states': np.expand_dims(states, axis=0).astype(np.float32),
            'tokens': np.expand_dims(tokens, axis=0).astype(np.int64),
        }
        res = self.ort_session.run(None, input_data)[0]
        # Softmax with temperature 0.8
        logits = res[0, -1, :] / 0.8
        logits = logits - np.max(logits)
        probs = np.exp(logits) / np.sum(np.exp(logits))
        # This is the critical RNG-consuming call
        sample = np.random.choice(VOCAB_SIZE, p=probs)
        return self._decode_token(sample)

    def evaluate(self, data_path: str, actions: np.ndarray) -> dict:
        """
        Evaluate an action sequence on a segment, reproducing tinyphysics.py exactly.

        Args:
            data_path: Path to segment CSV (string, must match tinyphysics.py format)
            actions: np.ndarray of shape [N] — actions for steps CONTROL_START_IDX onwards.
                     If shorter than needed, pads with 0.0.

        Returns:
            dict with 'lataccel_cost', 'jerk_cost', 'total_cost'
        """
        data = self._load_data(data_path)
        n_steps = len(data)

        # Seed RNG identically to tinyphysics.py
        seed = int(md5(data_path.encode()).hexdigest(), 16) % 10**4
        np.random.seed(seed)

        # Initialize histories (matching reset())
        # Steps 0..CONTEXT_LENGTH-1: state from data, lataccel = target
        state_history = []  # list of (roll, v, a) tuples
        action_history = []
        current_lataccel_history = []
        target_lataccel_history = []

        for i in range(CONTEXT_LENGTH):
            row = data.iloc[i]
            state_history.append((row['roll_lataccel'], row['v_ego'], row['a_ego']))
            action_history.append(row['steer_command'])
            current_lataccel_history.append(row['target_lataccel'])
            target_lataccel_history.append(row['target_lataccel'])

        current_lataccel = current_lataccel_history[-1]

        # Pad actions if needed
        n_control_steps = n_steps - CONTROL_START_IDX
        if len(actions) < n_control_steps:
            actions = np.concatenate([actions, np.zeros(n_control_steps - len(actions))])

        # Simulate steps CONTEXT_LENGTH to n_steps-1
        for step_idx in range(CONTEXT_LENGTH, n_steps):
            row = data.iloc[step_idx]

            # Record state and target (matching step())
            state = (row['roll_lataccel'], row['v_ego'], row['a_ego'])
            target = row['target_lataccel']
            state_history.append(state)
            target_lataccel_history.append(target)

            # Control step: get action
            if step_idx >= CONTROL_START_IDX:
                action = float(actions[step_idx - CONTROL_START_IDX])
            else:
                action = row['steer_command']
            action = np.clip(action, STEER_RANGE[0], STEER_RANGE[1])
            action_history.append(action)

            # Sim step: run physics model
            # Build inputs from last CONTEXT_LENGTH entries
            sim_states = state_history[-CONTEXT_LENGTH:]
            sim_actions = action_history[-CONTEXT_LENGTH:]
            past_preds = current_lataccel_history[-CONTEXT_LENGTH:]

            tokenized_preds = self._tokenize(np.array(past_preds))
            raw_states = [list(s) for s in sim_states]
            states_array = np.column_stack([sim_actions, raw_states])

            pred = self._predict(states_array, tokenized_preds)
            pred = np.clip(pred, current_lataccel - MAX_ACC_DELTA,
                          current_lataccel + MAX_ACC_DELTA)

            if step_idx >= CONTROL_START_IDX:
                current_lataccel = pred
            else:
                current_lataccel = target

            current_lataccel_history.append(current_lataccel)

        # Compute cost (matching compute_cost())
        targets = np.array(target_lataccel_history)[CONTROL_START_IDX:COST_END_IDX]
        preds = np.array(current_lataccel_history)[CONTROL_START_IDX:COST_END_IDX]

        lat_accel_cost = np.mean((targets - preds) ** 2) * 100
        jerk_cost = np.mean((np.diff(preds) / DEL_T) ** 2) * 100
        total_cost = lat_accel_cost * LAT_ACCEL_COST_MULTIPLIER + jerk_cost

        return {
            'lataccel_cost': lat_accel_cost,
            'jerk_cost': jerk_cost,
            'total_cost': total_cost,
        }


def extract_controller_actions(data_path: str, controller_type: str,
                                model_path: str = "models/tinyphysics.onnx") -> np.ndarray:
    """
    Run a controller through tinyphysics.py and extract its actions.
    Returns array of actions for steps CONTROL_START_IDX to end.
    """
    from tinyphysics import TinyPhysicsModel, TinyPhysicsSimulator
    import importlib

    model = TinyPhysicsModel(model_path, debug=False)
    controller = importlib.import_module(f'controllers.{controller_type}').Controller()
    sim = TinyPhysicsSimulator(model, data_path, controller=controller, debug=False)
    sim.rollout()

    # Actions from CONTROL_START_IDX onwards
    return np.array(sim.action_history[CONTROL_START_IDX:])


if __name__ == "__main__":
    """Verify RNG replay matches tinyphysics.py exactly."""
    import sys
    sys.path.insert(0, '.')
    from tinyphysics import run_rollout

    evaluator = RNGReplayEvaluator()
    model_path = "models/tinyphysics.onnx"

    test_segments = ["data/00000.csv", "data/00050.csv", "data/00100.csv",
                     "data/00500.csv", "data/01000.csv"]

    all_pass = True
    for seg in test_segments:
        # Run through tinyphysics.py
        cost_orig, _, _ = run_rollout(seg, "pid", model_path)

        # Extract PID actions
        actions = extract_controller_actions(seg, "pid", model_path)

        # Replay with our evaluator
        cost_replay = evaluator.evaluate(seg, actions)

        match = abs(cost_orig['total_cost'] - cost_replay['total_cost']) < 1e-4
        status = "PASS" if match else "FAIL"
        all_pass = all_pass and match

        print(f"{seg}: {status}")
        print(f"  Original:  lat={cost_orig['lataccel_cost']:.6f} jerk={cost_orig['jerk_cost']:.6f} total={cost_orig['total_cost']:.6f}")
        print(f"  Replay:    lat={cost_replay['lataccel_cost']:.6f} jerk={cost_replay['jerk_cost']:.6f} total={cost_replay['total_cost']:.6f}")
        if not match:
            print(f"  DELTA: {abs(cost_orig['total_cost'] - cost_replay['total_cost']):.6f}")

    print(f"\n{'ALL TESTS PASSED' if all_pass else 'SOME TESTS FAILED'}")
