"""
Full pipeline: warm start -> MPC -> lookup table.
Checkpoints after every batch so it's fully resumable.

Usage:
  # Test on 10 segments
  python build_lookup.py --num-segs 10 --controller agent_final --n-candidates 20 --horizon 15

  # Full run (resumable)
  python build_lookup.py --num-segs 5000 --controller agent_final \
    --n-candidates 40 --horizon 20 --num-passes 2 --search-radii 0.15 0.075 --workers 30

  # Resume after crash (same command — skips completed segments automatically)
  python build_lookup.py --num-segs 5000 --controller agent_final \
    --n-candidates 40 --horizon 20 --num-passes 2 --search-radii 0.15 0.075 --workers 30
"""
import argparse
import csv
import hashlib
import json
import time
import sys
import numpy as np
import importlib
from pathlib import Path
from multiprocessing import Pool
from collections import namedtuple

from tinyphysics import (TinyPhysicsModel, TinyPhysicsSimulator,
                         CONTROL_START_IDX, CONTEXT_LENGTH)


CHECKPOINT_DIR = Path("checkpoints")


def get_segment_hash(data_path, model_path):
    """Compute the hash key for a segment (matches lookup controller)."""
    model = TinyPhysicsModel(model_path, debug=False)
    controller_mod = importlib.import_module('controllers.pid')
    controller = controller_mod.Controller()
    sim = TinyPhysicsSimulator(model, str(data_path), controller=controller, debug=False)

    call_count = 0
    for step_idx in range(CONTEXT_LENGTH, len(sim.data)):
        state_target_fp = sim.get_state_target_futureplan(step_idx)
        state = state_target_fp[0]
        target = state_target_fp[1]
        futureplan = state_target_fp[2]

        call_count += 1
        if call_count == 81:
            key = ",".join(
                f"{v:.4f}"
                for v in [state.roll_lataccel, target, state.v_ego]
                + futureplan.roll_lataccel
                + futureplan.lataccel
                + futureplan.v_ego
            )
            return hashlib.md5(key.encode()).hexdigest()

        sim.state_history.append(state)
        sim.target_lataccel_history.append(target)
        sim.futureplan = futureplan

        if step_idx < CONTROL_START_IDX:
            action = sim.data['steer_command'].values[step_idx]
        else:
            action = controller.update(target, sim.current_lataccel, state, futureplan)
        action = np.clip(action, -2, 2)
        sim.action_history.append(action)
        sim.sim_step(step_idx)
        sim.step_idx = step_idx + 1

    return None


def optimize_segment(args):
    """Worker function for parallel MPC. Saves result to checkpoint."""
    seg_path, controller_type, model_path, n_candidates, horizon, num_passes, search_radii = args
    stem = seg_path.stem

    # Skip if already checkpointed
    ckpt_file = CHECKPOINT_DIR / f"{stem}.npz"
    if ckpt_file.exists():
        return stem, None  # signal: already done

    from offline.mpc_optimize import SegmentMPCOptimizer
    from offline.rng_eval import RNGReplayEvaluator, extract_controller_actions

    try:
        opt = SegmentMPCOptimizer(model_path)
        ev = RNGReplayEvaluator(model_path)

        warm = extract_controller_actions(str(seg_path), controller_type, model_path)
        warm_cost = ev.evaluate(str(seg_path), warm)

        opt_actions, cost = opt.optimize(
            str(seg_path), warm,
            n_candidates=n_candidates,
            horizon=horizon,
            num_passes=num_passes,
            search_radii=search_radii,
        )

        # Save checkpoint
        np.savez_compressed(
            ckpt_file,
            actions=opt_actions,
            warm_cost=warm_cost['total_cost'],
            opt_cost=cost['total_cost'],
            path=str(seg_path),
        )

        return stem, cost['total_cost']

    except Exception as e:
        print(f"  ERROR on {stem}: {e}", file=sys.stderr, flush=True)
        return stem, None


def assemble_lookup(files, model_path, output_path):
    """Assemble all checkpoints into a lookup CSV."""
    print(f"\nAssembling lookup table from {len(files)} segments...")
    rows = []
    missing = []

    for f in files:
