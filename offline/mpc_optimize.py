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
