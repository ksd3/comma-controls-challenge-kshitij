"""Fine sweep around best config + try adding feedforward on top."""
import numpy as np
import sys
sys.path.insert(0, '.')
from quick_eval import eval_controller

TEMPLATE = '''from . import BaseController
import numpy as np

class Controller(BaseController):
  def __init__(self):
    self.p = {p}
    self.i = {i}
    self.d = {d}
    self.error_integral = 0
    self.prev_error = 0
    self.preview_steps = {preview_steps}
    self.preview_weight = {preview_weight}
    self.decay_rate = {decay_rate}
    self.ff_gain = {ff_gain}
    self.integral_clamp = {integral_clamp}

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
    if self.integral_clamp > 0:
      self.error_integral = np.clip(self.error_integral, -self.integral_clamp, self.integral_clamp)
    error_diff = error - self.prev_error
    self.prev_error = error

    pid_out = self.p * error + self.i * self.error_integral + self.d * error_diff

    # Additional feedforward: rate of change of target
    ff_out = 0.0
    if self.ff_gain > 0 and len(future_targets) >= 5:
      target_rate = np.mean(future_targets[:5]) - target_lataccel
      ff_out = self.ff_gain * target_rate

    return pid_out + ff_out
'''

configs = [
    # (ps, pw, dr, p, i, d, ff, ic) - fine tuning around best
    (10, 0.5, 0.2, 0.22, 0.12, -0.07, 0.0, 0),    # baseline best
    (10, 0.5, 0.2, 0.22, 0.12, -0.07, 0.1, 0),    # + small ff
    (10, 0.5, 0.2, 0.22, 0.12, -0.07, 0.2, 0),    # + medium ff
    (10, 0.5, 0.2, 0.22, 0.12, -0.07, 0.3, 0),    # + large ff
    (10, 0.6, 0.2, 0.22, 0.12, -0.07, 0.0, 0),    # more preview
    (10, 0.7, 0.2, 0.22, 0.12, -0.07, 0.0, 0),    # even more preview
    (10, 0.5, 0.15, 0.22, 0.12, -0.07, 0.0, 0),   # slower decay
    (10, 0.5, 0.2, 0.25, 0.12, -0.07, 0.0, 0),    # higher P
    (10, 0.5, 0.2, 0.22, 0.15, -0.07, 0.0, 0),    # higher I
    (10, 0.5, 0.2, 0.22, 0.18, -0.07, 0.0, 0),    # even higher I
    (10, 0.5, 0.2, 0.22, 0.12, -0.10, 0.0, 0),    # more D
    (10, 0.5, 0.2, 0.22, 0.12, -0.04, 0.0, 0),    # less D
    (10, 0.6, 0.15, 0.25, 0.15, -0.07, 0.0, 0),   # aggressive combo
    (10, 0.6, 0.15, 0.25, 0.15, -0.07, 0.1, 0),   # aggressive + ff
    (10, 0.5, 0.2, 0.22, 0.15, -0.07, 0.0, 10),   # with integral clamp
    (10, 0.5, 0.2, 0.22, 0.15, -0.07, 0.0, 20),   # wider clamp
    (12, 0.55, 0.18, 0.23, 0.14, -0.06, 0.05, 0),  # interpolated
]

best_cost = float('inf')
best_cfg = None
best_code = None

for cfg in configs:
    ps, pw, dr, p, i, d, ff, ic = cfg
    code = TEMPLATE.format(preview_steps=ps, preview_weight=pw, decay_rate=dr, p=p, i=i, d=d, ff_gain=ff, integral_clamp=ic)
    with open('controllers/agent.py', 'w') as f:
        f.write(code)

    mod_name = 'controllers.agent'
    if mod_name in sys.modules:
        del sys.modules[mod_name]

    lat, jerk, total = eval_controller('agent', 100)
    marker = " ***" if total < best_cost else ""
    print(f"ps={ps:2d} pw={pw:.1f} dr={dr:.2f} P={p:.2f} I={i:.2f} D={d:.3f} ff={ff:.1f} ic={ic:2d} => {total:.2f} (lat={lat:.4f} jerk={jerk:.2f}){marker}")

    if total < best_cost:
        best_cost = total
        best_cfg = cfg
        best_code = code

print(f"\nBest: {best_cfg} => {best_cost:.2f}")
with open('controllers/agent.py', 'w') as f:
    f.write(best_code)
