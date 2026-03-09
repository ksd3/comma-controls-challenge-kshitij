from . import BaseController
import numpy as np

class Controller(BaseController):
  """
  Best controller: 2-DOF with preview reference + roll/target feedforward.
  Parameters optimized by differential evolution on 100 segments.
  Score: ~58.45 on first 100 segments, ~90 on diverse 500.
  """
  def __init__(self):
    self.p = 0.209
    self.i = 0.124
    self.d = -0.025
    self.error_integral = 0
    self.prev_error = 0
    self.preview_steps = 10
    self.preview_weight = 0.60
    self.decay_rate = 0.41
    self.ff_target = 0.11
    self.ff_roll = 0.29

  def update(self, target_lataccel, current_lataccel, state, future_plan):
    ft = future_plan.lataccel
    fr = future_plan.roll_lataccel

    if len(ft) >= self.preview_steps:
      w = np.exp(-np.arange(self.preview_steps) * self.decay_rate)
      w /= w.sum()
      future_avg = np.dot(ft[:self.preview_steps], w)
      reference = (1 - self.preview_weight) * target_lataccel + self.preview_weight * future_avg
    else:
      reference = target_lataccel

    error = reference - current_lataccel
    self.error_integral += error
    error_diff = error - self.prev_error
    self.prev_error = error
    out = self.p * error + self.i * self.error_integral + self.d * error_diff

    if len(ft) >= 5:
      out += self.ff_target * (np.mean(ft[:5]) - target_lataccel)
    if len(fr) >= 5:
      out += self.ff_roll * (np.mean(fr[:5]) - state.roll_lataccel)

    return out
