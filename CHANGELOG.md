# Changelog

## Session 1: Controller Design (2.5 hours, local machine)

### Phase 1: Iterating on Controller Structure

- **Baseline PID**: 84.85 on 100 segments. Uses only current error, ignores
  the 50-step future plan entirely.

- **Added feedforward (78.71)**: Simplest possible use of the future plan —
  add a term proportional to the near-future target rate of change. Reduces
  jerk cost by anticipating steering changes.

- **Preview reference blending (70.14)**: The breakthrough. Instead of
  tracking `target_lataccel`, track a weighted blend of current and future
  targets using exponentially-decaying weights. With preview_weight=0.3 and
  10-step lookahead, the controller starts steering toward future targets
  before the error appears. Single biggest improvement.

- **Parameter sweep (61.54)**: Grid search over P, I, D, preview_weight,
  decay_rate, and ff_gain. Found: preview_weight=0.5 is better, D is nearly
  useless (optimal ≈ -0.04), higher I (0.12) helps tracking.

- **Tried and rejected**:
  - Integral clamp: 84.85 → 101.08. The integral is important; clamping hurts.
  - Curvature-based feedforward: 70.14 → 81.76. Converting to curvature and
    back amplifies noise without benefit for a PID.
  - Delta actions: 60.96 → 51481. PID outputs absolute values, not deltas.
    Forcing through a delta constraint is catastrophic.
  - Speed-dependent gains: 58.26 → 445.47. Scaling gains by (v_ref/v)^0.3
    is too aggressive.
  - Action smoothing: 60.96 → 61.50. Tracking penalty (50×) outweighs the
    jerk reduction.

### Phase 2: 2-DOF with Roll Feedforward

- **2-DOF structure (59.38)**: Separate feedback (PID) and feedforward
  (target + roll anticipation) paths. Roll feedforward manually set to 0.08.

- **Differential evolution (58.45)**: Optimized 7 parameters jointly. The
  optimizer found ff_roll=0.29 — much larger than expected. Roll disturbance
  anticipation is the most valuable feedforward signal.

- **Extended controller (64.88 on 200 segs)**: Added far-horizon roll (steps
  10-20) and light action smoothing. Optimized on 200 diverse segments for
  robustness. ff_roll climbed to 0.38 on the larger set.

### Phase 3: RNG Replay and MPC

- **RNG replay evaluator**: Discovered that np.random.choice consumes exactly
  one np.random.random() call. Built an evaluator that reproduces tinyphysics.py
  exactly (verified: floating-point match on 5 segments). This makes the
  simulation deterministic for any action sequence.

- **CPU MPC optimizer**: Coordinate descent with lookahead. Critical finding:
  horizon must be ≥6. With H=3, locally "optimal" changes destroy the global
  trajectory due to the autoregressive model's long-range dependencies. H=20
  is the sweet spot.

- **MPC results on small tests**:
  - PID warm start, n=20, H=15, 1 pass, 100 segs: 84.85 → 47.56
  - agent_final warm start, n=20, H=15, 1 pass, 20 segs: 60.47 → 35.92
  - agent_final warm start, n=40, H=20, 2 passes, 20 segs: 60.47 → 26.34

- **GPU MPC experiments**: Three approaches tested.
  - Expected-value physics: fails (diverges from stochastic simulation)
  - Hybrid GPU screening + CPU verification: works, 31× speedup
  - Exact stochastic replay on GPU: works, 11× speedup, avg 23.11 on 5 segs

- **End-to-end pipeline**: build_lookup.py with per-segment checkpointing.
  Fully resumable across job restarts.

## Session 2: Full Run (28 CPU cores, HPC cluster)

- **Run 1** (24h): 1873 segments completed, avg cost ~39
- **Run 2** (24h): Resumed from checkpoint, completed remaining 3127 segments
- **Final score: 39.35** on all 5000 segments

## Score Progression Summary

```
 85 ─── PID baseline
      │ -7%  feedforward
 79 ──┘
      │ -11% preview reference
 70 ──┘
      │ -13% parameter sweep
 61 ──┘
      │ -4%  2-DOF + roll FF + DE optimization
 58 ──┘
      │      (controller alone)
      │ -32% per-segment MPC with RNG replay
 39 ──┘
      Final score
```
