from . import BaseController
import numpy as np

class Controller(BaseController):
  """
  PID with preview reference blending.
  Instead of tracking current target, track a weighted blend of current
  and near-future targets using exponentially decaying weights.

  This makes the controller "look ahead" and start tracking future
  targets before they arrive.

  Score: ~70.14 on 100 segments (vs feedforward ~78.71)
  """
  def __init__(self):
    self.p = 0.195
    self.i = 0.100
    self.d = -0.053
    self.error_integral = 0
    self.prev_error = 0
    self.preview_steps = 10
    self.preview_weight = 0.3
    self.decay_rate = 0.3

  def update(self, target_lataccel, current_lataccel, state, future_plan):
    future_targets = future_plan.lataccel
    if len(future_targets) >= self.preview_steps:
      weights = np.exp(-np.arange(self.preview_steps) * self.decay_rate)
      weights /= weights.sum()
      future_avg = np.dot(future_targets[:self.preview_steps], weights)
      reference = (1 - self.preview_weight) * target_lataccel + self.preview_weight * future_avg
    else:
      reference = target_lataccel

    error = reference - current_lataccel
    self.error_integral += error
    error_diff = error - self.prev_error
    self.prev_error = error

    return self.p * error + self.i * self.error_integral + self.d * error_diff
