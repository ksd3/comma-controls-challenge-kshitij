"""Quick evaluation helper with support for random segment sampling."""
import sys
import random
import numpy as np
from pathlib import Path
from functools import partial
from tqdm.contrib.concurrent import process_map
from tinyphysics import run_rollout, DATASET_PATH

def eval_controller(controller_name, num_segs=100, seed=None, model_path="./models/tinyphysics.onnx"):
    files = sorted(DATASET_PATH.iterdir())
    if seed is not None:
        rng = random.Random(seed)
        files = rng.sample(files, min(num_segs, len(files)))
    else:
        files = files[:num_segs]

    rollout_fn = partial(run_rollout, controller_type=controller_name, model_path=model_path, debug=False)
    results = process_map(rollout_fn, files, max_workers=16, chunksize=10, disable=True)
    costs = [r[0] for r in results]

    lat = np.mean([c['lataccel_cost'] for c in costs])
    jerk = np.mean([c['jerk_cost'] for c in costs])
    total = np.mean([c['total_cost'] for c in costs])
    return lat, jerk, total

if __name__ == "__main__":
    controller = sys.argv[1] if len(sys.argv) > 1 else "pid"
    num = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else None
    lat, jerk, total = eval_controller(controller, num, seed)
    print(f"lataccel_cost: {lat:.4f}, jerk_cost: {jerk:.4f}, total_cost: {total:.4f}")
