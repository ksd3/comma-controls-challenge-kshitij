"""Sweep preview controller parameters to find optimal."""
import numpy as np
import sys
sys.path.insert(0, '.')
from quick_eval import eval_controller
from controllers import BaseController

# We'll write a parametric controller and sweep
import importlib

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
'''

configs = [
    # (preview_steps, preview_weight, decay_rate, p, i, d)
    (10, 0.2, 0.3, 0.195, 0.100, -0.053),
    (10, 0.4, 0.3, 0.195, 0.100, -0.053),
    (10, 0.5, 0.3, 0.195, 0.100, -0.053),
    (10, 0.3, 0.1, 0.195, 0.100, -0.053),
    (10, 0.3, 0.5, 0.195, 0.100, -0.053),
    (5, 0.3, 0.3, 0.195, 0.100, -0.053),
    (15, 0.3, 0.3, 0.195, 0.100, -0.053),
    (20, 0.3, 0.3, 0.195, 0.100, -0.053),
    (10, 0.3, 0.3, 0.25, 0.100, -0.053),  # higher P
    (10, 0.3, 0.3, 0.195, 0.15, -0.053),  # higher I
    (10, 0.3, 0.3, 0.195, 0.100, -0.1),   # more negative D
    (10, 0.5, 0.2, 0.22, 0.12, -0.07),    # combined tuning
    (15, 0.5, 0.2, 0.22, 0.12, -0.07),
]

best_cost = float('inf')
best_config = None

for cfg in configs:
    ps, pw, dr, p, i, d = cfg
    code = TEMPLATE.format(preview_steps=ps, preview_weight=pw, decay_rate=dr, p=p, i=i, d=d)
    with open('controllers/agent.py', 'w') as f:
        f.write(code)

    # Clear cached module
    mod_name = 'controllers.agent'
    if mod_name in sys.modules:
        del sys.modules[mod_name]

    lat, jerk, total = eval_controller('agent', 100)
    print(f"steps={ps:2d} weight={pw:.1f} decay={dr:.1f} P={p:.3f} I={i:.3f} D={d:.4f} => total={total:.2f} (lat={lat:.4f} jerk={jerk:.4f})")

    if total < best_cost:
        best_cost = total
        best_config = cfg
        with open('controllers/agent.py', 'r') as f:
            best_code = f.read()

print(f"\nBest: {best_config} => {best_cost:.2f}")

# Write best controller
with open('controllers/agent.py', 'w') as f:
    f.write(best_code)
print("Best controller written to controllers/agent.py")
