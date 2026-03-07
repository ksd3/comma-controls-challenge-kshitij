from . import BaseController
import numpy as np

class Controller(BaseController):
  """
  2-DOF controller: preview feedback + roll/target feedforward
  WHY: Separate the anticipatory path (feedforward from future) from the
  reactive path (PID error correction). This allows independent tuning.
  Also explicitly compensate for roll changes.
  """
  def __init__(self):
    # Feedback (PID) gains
    self.p = 0.20
    self.i = 0.13
    self.d = -0.01
    self.error_integral = 0
    self.prev_error = 0

    # Preview reference
    self.preview_steps = 10
    self.preview_weight = 0.65
    self.decay_rate = 0.35

    # Feedforward gains
    self.ff_target = 0.12   # feedforward from target rate of change
    self.ff_roll = 0.08     # feedforward from roll rate of change

    # State
    self.prev_roll = None

  def update(self, target_lataccel, current_lataccel, state, future_plan):
    future_targets = future_plan.lataccel
    future_rolls = future_plan.roll_lataccel

    # Preview reference
    if len(future_targets) >= self.preview_steps:
      weights = np.exp(-np.arange(self.preview_steps) * self.decay_rate)
      weights /= weights.sum()
      future_avg = np.dot(future_targets[:self.preview_steps], weights)
      reference = (1 - self.preview_weight) * target_lataccel + self.preview_weight * future_avg
    else:
      reference = target_lataccel

    # Feedback PID
    error = reference - current_lataccel
    self.error_integral += error
    error_diff = error - self.prev_error
    self.prev_error = error
    feedback = self.p * error + self.i * self.error_integral + self.d * error_diff

    # Feedforward: target trajectory rate of change
    ff_target = 0.0
    if len(future_targets) >= 5:
      target_rate = np.mean(future_targets[:5]) - target_lataccel
      ff_target = self.ff_target * target_rate

    # Feedforward: roll disturbance anticipation
    ff_roll = 0.0
    if len(future_rolls) >= 5:
      roll_rate = np.mean(future_rolls[:5]) - state.roll_lataccel
      ff_roll = self.ff_roll * roll_rate

    return feedback + ff_target + ff_roll
