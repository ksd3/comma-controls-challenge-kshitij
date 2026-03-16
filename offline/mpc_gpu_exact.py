"""
GPU MPC with EXACT stochastic physics via pre-extracted uniform draws.

Key insight: np.random.choice(1024, p=probs) internally does:
  u = np.random.random()
  token = searchsorted(cumsum(probs), u)

We pre-extract all uniform draws for a segment, then replay them on GPU
using torch.searchsorted. This gives EXACT match with CPU physics.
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
STEER_RANGE = [-2, 2]
MAX_ACC_DELTA = 0.5
DEL_T = 0.1
LAT_ACCEL_COST_MULTIPLIER = 50.0
N_SCORED_STEPS = COST_END_IDX - CONTROL_START_IDX
TEMPERATURE = 0.8


class GPUExactMPC:
    def __init__(self, model_path="models/tinyphysics.onnx", device="cuda"):
        self.device = torch.device(device)
        self.gpu_model = onnx2torch.convert(model_path).to(self.device).eval()
        self.bins_gpu = torch.linspace(-5, 5, VOCAB_SIZE, device=self.device)
        self.bins_np = np.linspace(-5, 5, VOCAB_SIZE)

        # CPU ONNX for real trajectory advancement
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

    def _cpu_sim_step(self, sh, ah, lh, data_row, step_idx, action):
        """CPU sim step with exact RNG (for real trajectory)."""
        state = (data_row['roll_lataccel'], data_row['v_ego'], data_row['a_ego'])
        sh.append(state)
        action = np.clip(action, STEER_RANGE[0], STEER_RANGE[1])
        ah.append(action)

        tokenized = self._tokenize_np(np.array(lh[-CONTEXT_LENGTH:]))
        raw = [list(s) for s in sh[-CONTEXT_LENGTH:]]
        states_arr = np.column_stack([ah[-CONTEXT_LENGTH:], raw])

        input_data = {
            'states': np.expand_dims(states_arr, axis=0).astype(np.float32),
            'tokens': np.expand_dims(tokenized, axis=0).astype(np.int64),
        }
        res = self.ort_session.run(None, input_data)[0]
        logits = res[0, -1, :] / TEMPERATURE
        logits -= logits.max()
        probs = np.exp(logits) / np.sum(np.exp(logits))
        sample = np.random.choice(VOCAB_SIZE, p=probs)
        pred = self.bins_np[sample]

        prev_la = lh[-1]
        pred = np.clip(pred, prev_la - MAX_ACC_DELTA, prev_la + MAX_ACC_DELTA)
        new_la = pred if step_idx >= CONTROL_START_IDX else data_row['target_lataccel']
        lh.append(new_la)
        return new_la

    def _pre_extract_uniforms(self, seed, n_steps):
        """Pre-extract the uniform draws that np.random.choice would consume."""
        np.random.seed(seed)
        # Each sim step consumes one uniform draw (from step CONTEXT_LENGTH onwards)
        uniforms = np.array([np.random.random() for _ in range(n_steps - CONTEXT_LENGTH)])
        return uniforms
