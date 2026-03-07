"""Optimize controller parameters using scipy differential evolution."""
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

    pid_out = self.p * error + self.i * self.error_integral + self.d * error_diff

    ff_out = 0.0
    if self.ff_gain > 0 and len(future_targets) >= 5:
      target_rate = np.mean(future_targets[:5]) - target_lataccel
      ff_out = self.ff_gain * target_rate

    return pid_out + ff_out
'''

best_cost = float('inf')
eval_count = 0

def objective(params):
    global best_cost, eval_count
    p, i, d, pw, dr, ff = params
    ps = 10  # fixed

    code = TEMPLATE.format(
        p=p, i=i, d=d,
        preview_steps=ps, preview_weight=pw,
        decay_rate=dr, ff_gain=ff
    )
    with open('controllers/agent.py', 'w') as f:
        f.write(code)

    mod_name = 'controllers.agent'
    if mod_name in sys.modules:
        del sys.modules[mod_name]

    try:
        lat, jerk, total = eval_controller('agent', 100)
    except Exception as e:
        print(f"  ERROR: {e}")
        return 1000.0

    eval_count += 1
    if total < best_cost:
        best_cost = total
        with open('controllers/agent_best.py', 'w') as f:
            f.write(code)
        print(f"  [{eval_count:3d}] NEW BEST: {total:.2f} (lat={lat:.4f} jerk={jerk:.2f}) P={p:.3f} I={i:.3f} D={d:.4f} pw={pw:.2f} dr={dr:.2f} ff={ff:.2f}")
    elif eval_count % 20 == 0:
        print(f"  [{eval_count:3d}] {total:.2f} (best={best_cost:.2f})")

    return total

from scipy.optimize import differential_evolution

# Bounds: [P, I, D, preview_weight, decay_rate, ff_gain]
bounds = [
    (0.10, 0.40),   # P
    (0.05, 0.14),   # I (higher causes blowup)
    (-0.15, 0.0),   # D
    (0.2, 0.8),     # preview_weight
    (0.05, 0.5),    # decay_rate
    (0.0, 0.3),     # ff_gain
]

print("Starting differential evolution optimization...")
print(f"6 parameters, bounds: {bounds}")

result = differential_evolution(
    objective, bounds,
    maxiter=30,
    popsize=15,
    tol=0.1,
    seed=42,
    disp=True,
    workers=1,  # Must be 1 since we modify a file
)

print(f"\nFinal best: {result.fun:.2f}")
print(f"Parameters: P={result.x[0]:.4f} I={result.x[1]:.4f} D={result.x[2]:.4f}")
print(f"  preview_weight={result.x[3]:.4f} decay_rate={result.x[4]:.4f} ff_gain={result.x[5]:.4f}")
print(f"Total evaluations: {eval_count}")

# Write best controller
import shutil
shutil.copy('controllers/agent_best.py', 'controllers/agent.py')
print("Best controller written to controllers/agent.py")
