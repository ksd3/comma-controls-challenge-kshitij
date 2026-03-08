"""Optimize 2-DOF controller with differential evolution."""
import numpy as np
import sys
sys.path.insert(0, '.')
from quick_eval import eval_controller
from scipy.optimize import differential_evolution

TEMPLATE = '''from . import BaseController
import numpy as np

class Controller(BaseController):
  def __init__(self):
    self.p = {p}
    self.i = {i}
    self.d = {d}
    self.error_integral = 0
    self.prev_error = 0
    self.preview_steps = 10
    self.preview_weight = {pw}
    self.decay_rate = {dr}
    self.ff_target = {ff_t}
    self.ff_roll = {ff_r}
    self.prev_roll = None

  def update(self, target_lataccel, current_lataccel, state, future_plan):
    future_targets = future_plan.lataccel
    future_rolls = future_plan.roll_lataccel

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
    feedback = self.p * error + self.i * self.error_integral + self.d * error_diff

    ff_target = 0.0
    if len(future_targets) >= 5:
      target_rate = np.mean(future_targets[:5]) - target_lataccel
      ff_target = self.ff_target * target_rate

    ff_roll = 0.0
    if len(future_rolls) >= 5:
      roll_rate = np.mean(future_rolls[:5]) - state.roll_lataccel
      ff_roll = self.ff_roll * roll_rate

    return feedback + ff_target + ff_roll
'''

best_cost = float('inf')
eval_count = 0

def objective(params):
    global best_cost, eval_count
    p, i, d, pw, dr, ff_t, ff_r = params

    code = TEMPLATE.format(p=p, i=i, d=d, pw=pw, dr=dr, ff_t=ff_t, ff_r=ff_r)
    with open('controllers/agent.py', 'w') as f:
        f.write(code)

    mod_name = 'controllers.agent'
    if mod_name in sys.modules:
        del sys.modules[mod_name]

    try:
        lat, jerk, total = eval_controller('agent', 100)
    except:
        return 1000.0

    eval_count += 1
    if total < best_cost:
        best_cost = total
        with open('controllers/agent_best.py', 'w') as f:
            f.write(code)
        print(f"  [{eval_count:3d}] NEW BEST: {total:.2f} (lat={lat:.4f} jerk={jerk:.2f}) P={p:.3f} I={i:.3f} D={d:.4f} pw={pw:.2f} dr={dr:.2f} ff_t={ff_t:.2f} ff_r={ff_r:.2f}")
    elif eval_count % 25 == 0:
        print(f"  [{eval_count:3d}] {total:.2f} (best={best_cost:.2f})")

    return total

bounds = [
    (0.10, 0.35),   # P
    (0.08, 0.14),   # I
    (-0.10, 0.05),  # D
    (0.3, 0.85),    # preview_weight
    (0.05, 0.50),   # decay_rate
    (0.0, 0.30),    # ff_target
    (0.0, 0.30),    # ff_roll
]

print("Optimizing 2-DOF controller (7 parameters)...")
result = differential_evolution(
    objective, bounds,
    maxiter=40,
    popsize=15,
    tol=0.05,
    seed=123,
    workers=1,
)

print(f"\nFinal best: {result.fun:.2f}")
print(f"P={result.x[0]:.4f} I={result.x[1]:.4f} D={result.x[2]:.4f}")
print(f"pw={result.x[3]:.4f} dr={result.x[4]:.4f} ff_t={result.x[5]:.4f} ff_r={result.x[6]:.4f}")
print(f"Total evaluations: {eval_count}")

import shutil
shutil.copy('controllers/agent_best.py', 'controllers/agent.py')
