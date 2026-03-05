from . import BaseController
import numpy as np

class Controller(BaseController):
  """
  PID + basic feedforward from future targets.
  First improvement over baseline PID: anticipate target changes
  using the 5-step future average.

  Score: ~78.71 on 100 segments (vs PID baseline ~84.85)
  """
  def __init__(self):
    self.p = 0.195
    self.i = 0.100
    self.d = -0.053
    self.error_integral = 0
    self.prev_error = 0
    self.ff_gain = 0.3

  def update(self, target_lataccel, current_lataccel, state, future_plan):
    error = target_lataccel - current_lataccel
    self.error_integral += error
    error_diff = error - self.prev_error
    self.prev_error = error
    pid_out = self.p * error + self.i * self.error_integral + self.d * error_diff

    future_targets = future_plan.lataccel
    if len(future_targets) >= 5:
      near_future_avg = np.mean(future_targets[:5])
      target_rate = near_future_avg - target_lataccel
      ff_out = self.ff_gain * target_rate
    else:
      ff_out = 0.0

    return pid_out + ff_out
