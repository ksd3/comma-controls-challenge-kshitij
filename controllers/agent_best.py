from . import BaseController
import numpy as np

class Controller(BaseController):
  def __init__(self):
    self.p = 0.15144506634398242
    self.i = 0.10810136212074353
    self.d = -0.04982228219782919
    self.error_integral = 0
    self.prev_error = 0
    self.preview_weight = 0.7908327768031763
    self.decay_rate = 0.3301331127179773
    self.ff_target = 0.03231687104558628
    self.ff_roll = 0.3825709918073472
    self.ff_roll_far = 0.1735417913654728
    self.prev_action = 0
    self.smooth = 0.06195874842026714

  def update(self, target_lataccel, current_lataccel, state, future_plan):
    ft = future_plan.lataccel
    fr = future_plan.roll_lataccel

    # Multi-horizon preview
    if len(ft) >= 10:
      w = np.exp(-np.arange(10) * self.decay_rate)
      w /= w.sum()
      future_avg = np.dot(ft[:10], w)
      reference = (1 - self.preview_weight) * target_lataccel + self.preview_weight * future_avg
    else:
      reference = target_lataccel

    error = reference - current_lataccel
    self.error_integral += error
    error_diff = error - self.prev_error
    self.prev_error = error

    out = self.p * error + self.i * self.error_integral + self.d * error_diff

    # Feedforward: near target rate
    if len(ft) >= 5:
      out += self.ff_target * (np.mean(ft[:5]) - target_lataccel)

    # Feedforward: near roll rate
    if len(fr) >= 5:
      out += self.ff_roll * (np.mean(fr[:5]) - state.roll_lataccel)

    # Feedforward: far roll (anticipate roll changes further out)
    if len(fr) >= 20:
      out += self.ff_roll_far * (np.mean(fr[10:20]) - np.mean(fr[:5]))

    # Light smoothing
    if self.smooth > 0:
      out = (1 - self.smooth) * out + self.smooth * self.prev_action
    self.prev_action = out

    return out
