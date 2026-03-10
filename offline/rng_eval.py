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
        logits = res[0, -1, :] / 0.8
        logits = logits - np.max(logits)
        probs = np.exp(logits) / np.sum(np.exp(logits))
        sample = np.random.choice(VOCAB_SIZE, p=probs)
        return self._decode_token(sample)
