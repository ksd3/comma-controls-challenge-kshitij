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
    model_path = "models/tinyphysics.onnx"
    data_dir = Path("data")
    files = sorted(data_dir.iterdir())

    # Test on 5 segments with moderate params
    test_segs = files[:5]
    n_candidates = 20
    horizon = 15
    num_passes = 1
    search_radii = [0.12]
    controller = "pid"
    n_workers = min(5, 14)  # Leave some cores free

    print(f"Testing MPC on {len(test_segs)} segments with {n_workers} workers")
    print(f"Params: n={n_candidates}, H={horizon}, passes={num_passes}, radius={search_radii}")

    fn = partial(optimize_single,
                 controller_type=controller, model_path=model_path,
                 n_candidates=n_candidates, horizon=horizon,
                 num_passes=num_passes, search_radii=search_radii)

    t0 = time.time()
    with Pool(n_workers) as pool:
        results = pool.map(fn, test_segs)
    dt = time.time() - t0

    for r in results:
        print(f"  {r['segment']}: {r['warm_cost']:.2f} -> {r['opt_cost']:.2f} ({r['reduction_pct']:+.1f}%)")

    avg_warm = np.mean([r['warm_cost'] for r in results])
    avg_opt = np.mean([r['opt_cost'] for r in results])
    avg_red = np.mean([r['reduction_pct'] for r in results])

    print(f"\nAverage: {avg_warm:.2f} -> {avg_opt:.2f} ({avg_red:+.1f}%)")
    print(f"Wall clock: {dt:.1f}s for {len(test_segs)} segments")
    print(f"Per segment: {dt/len(test_segs):.1f}s (with {n_workers} workers)")
    print(f"Projected 5000 segs: {dt/len(test_segs)*5000/3600:.1f} hours")
