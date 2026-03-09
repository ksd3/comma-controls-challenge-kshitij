from . import BaseController
import numpy as np

class Controller(BaseController):
  """
  Extended 2-DOF: add velocity-change feedforward
  WHY: When speed changes, the relationship between steer and lataccel changes.
  Anticipating speed changes lets us pre-adjust.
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
    self.ff_vel = 0.005  # new: velocity change feedforward

  def update(self, target_lataccel, current_lataccel, state, future_plan):
    future_targets = future_plan.lataccel
    future_rolls = future_plan.roll_lataccel
    future_v = future_plan.v_ego

    # Preview reference
    if len(future_targets) >= self.preview_steps:
      weights = np.exp(-np.arange(self.preview_steps) * self.decay_rate)
      weights /= weights.sum()
      future_avg = np.dot(future_targets[:self.preview_steps], weights)
      reference = (1 - self.preview_weight) * target_lataccel + self.preview_weight * future_avg
    else:
      reference = target_lataccel

    # PID feedback
    error = reference - current_lataccel
    self.error_integral += error
    error_diff = error - self.prev_error
    self.prev_error = error
    feedback = self.p * error + self.i * self.error_integral + self.d * error_diff

    # Feedforward: target
    ff = 0.0
    if len(future_targets) >= 5:
      ff += self.ff_target * (np.mean(future_targets[:5]) - target_lataccel)

    # Feedforward: roll
    if len(future_rolls) >= 5:
      ff += self.ff_roll * (np.mean(future_rolls[:5]) - state.roll_lataccel)

    # Feedforward: velocity change
    if len(future_v) >= 5:
      v_rate = np.mean(future_v[:5]) - state.v_ego
      # At higher speeds, target_lataccel for the same curvature is proportional to v^2
      # So v change means target will shift: feedforward should compensate
      ff += self.ff_vel * v_rate * target_lataccel

    return feedback + ff
