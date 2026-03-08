"""Extended controller with more features, optimized with DE on 200 segments."""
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
    self.preview_weight = {pw}
    self.decay_rate = {dr}
    self.ff_target = {ff_t}
    self.ff_roll = {ff_r}
    self.ff_roll_far = {ff_rf}
    self.prev_action = 0
    self.smooth = {smooth}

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
'''

best_cost = float('inf')
eval_count = 0

def objective(params):
    global best_cost, eval_count
    p, i, d, pw, dr, ff_t, ff_r, ff_rf, smooth = params

    code = TEMPLATE.format(p=p, i=i, d=d, pw=pw, dr=dr, ff_t=ff_t, ff_r=ff_r, ff_rf=ff_rf, smooth=smooth)
    with open('controllers/agent.py', 'w') as f:
        f.write(code)

    mod = 'controllers.agent'
    if mod in sys.modules:
        del sys.modules[mod]

    try:
        # Evaluate on 200 segments for more robust scores
        lat, jerk, total = eval_controller('agent', 200)
    except:
        return 1000.0

    eval_count += 1
    if total < best_cost:
        best_cost = total
        with open('controllers/agent_best.py', 'w') as f:
            f.write(code)
        print(f"  [{eval_count:3d}] NEW BEST: {total:.2f} (lat={lat:.4f} jerk={jerk:.2f}) params={[f'{x:.3f}' for x in params]}")
    elif eval_count % 25 == 0:
        print(f"  [{eval_count:3d}] {total:.2f} (best={best_cost:.2f})")

    return total

bounds = [
    (0.12, 0.30),   # P
    (0.08, 0.14),   # I
    (-0.08, 0.03),  # D
    (0.3, 0.80),    # preview_weight
    (0.10, 0.50),   # decay_rate
    (0.0, 0.25),    # ff_target
    (0.0, 0.40),    # ff_roll
    (0.0, 0.20),    # ff_roll_far
    (0.0, 0.15),    # smooth
]

print(f"Optimizing 9-parameter extended controller on 200 segments...")
result = differential_evolution(objective, bounds, maxiter=40, popsize=15, tol=0.05, seed=777, workers=1)
print(f"\nFinal best: {result.fun:.2f} ({eval_count} evals)")

import shutil
shutil.copy('controllers/agent_best.py', 'controllers/agent.py')
