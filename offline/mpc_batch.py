"""
Batch MPC optimization with multiprocessing.
Tests throughput on multiple segments.
"""
import time
import sys
import numpy as np
from pathlib import Path
from functools import partial
from multiprocessing import Pool

sys.path.insert(0, '.')


def optimize_single(seg_path, controller_type, model_path, n_candidates, horizon, num_passes, search_radii):
    """Optimize one segment (runs in worker process)."""
    from offline.mpc_optimize import SegmentMPCOptimizer
    from offline.rng_eval import RNGReplayEvaluator, extract_controller_actions

    opt = SegmentMPCOptimizer(model_path)
    ev = RNGReplayEvaluator(model_path)

    warm = extract_controller_actions(str(seg_path), controller_type, model_path)
    warm_cost = ev.evaluate(str(seg_path), warm)

    opt_actions, cost = opt.optimize(
        str(seg_path), warm,
        n_candidates=n_candidates, horizon=horizon,
        num_passes=num_passes, search_radii=search_radii,
    )

    return {
        'segment': seg_path.stem,
        'warm_cost': warm_cost['total_cost'],
        'opt_cost': cost['total_cost'],
        'reduction_pct': (1 - cost['total_cost'] / warm_cost['total_cost']) * 100,
    }


if __name__ == "__main__":
