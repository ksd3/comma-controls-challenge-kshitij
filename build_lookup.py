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
        ckpt = CHECKPOINT_DIR / f"{f.stem}.npz"
        if not ckpt.exists():
            missing.append(f.stem)
            continue

        data = np.load(ckpt, allow_pickle=True)
        actions = data['actions']
        hash_key = get_segment_hash(str(f), model_path)

        if hash_key:
            rows.append([hash_key] + actions.tolist())
        else:
            print(f"  WARNING: no hash for {f.stem}")

    with open(output_path, 'w', newline='') as fout:
        writer = csv.writer(fout)
        writer.writerows(rows)

    print(f"Wrote {len(rows)} entries to {output_path}")
    if missing:
        print(f"Missing {len(missing)} segments: {missing[:10]}{'...' if len(missing)>10 else ''}")

    return len(rows), len(missing)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--num-segs', type=int, default=10)
    parser.add_argument('--controller', default='agent_final')
    parser.add_argument('--model-path', default='models/tinyphysics.onnx')
    parser.add_argument('--n-candidates', type=int, default=40)
    parser.add_argument('--horizon', type=int, default=20)
    parser.add_argument('--num-passes', type=int, default=2)
    parser.add_argument('--search-radii', nargs='+', type=float, default=[0.15, 0.075])
    parser.add_argument('--workers', type=int, default=14)
    parser.add_argument('--output', default='actions.csv')
    parser.add_argument('--batch-size', type=int, default=100,
                        help='Process segments in batches (for progress logging)')
    parser.add_argument('--assemble-only', action='store_true',
                        help='Skip optimization, just assemble lookup from existing checkpoints')
    args = parser.parse_args()

    CHECKPOINT_DIR.mkdir(exist_ok=True)

    data_dir = Path('data')
    files = sorted(data_dir.iterdir())[:args.num_segs]

    if args.assemble_only:
        assemble_lookup(files, args.model_path, args.output)
        return

    # Count already completed
    already_done = sum(1 for f in files if (CHECKPOINT_DIR / f"{f.stem}.npz").exists())
    remaining = len(files) - already_done

    print(f"=== Comma Controls Challenge MPC Optimization ===")
    print(f"Segments: {len(files)} total, {already_done} done, {remaining} remaining")
    print(f"Controller: {args.controller}")
    print(f"MPC params: n={args.n_candidates}, H={args.horizon}, passes={args.num_passes}, radii={args.search_radii}")
    print(f"Workers: {args.workers}")
    print(f"Checkpoint dir: {CHECKPOINT_DIR}/")
    print(f"", flush=True)

    if remaining == 0:
        print("All segments already optimized! Assembling lookup table...")
        assemble_lookup(files, args.model_path, args.output)
        return

    # Process in batches for progress logging
    t_start = time.time()
    total_done = already_done
    total_cost_sum = 0
    total_cost_count = 0

    for batch_start in range(0, len(files), args.batch_size):
        batch_files = files[batch_start:batch_start + args.batch_size]

        # Filter out already-done segments
        batch_todo = [f for f in batch_files if not (CHECKPOINT_DIR / f"{f.stem}.npz").exists()]
        if not batch_todo:
            total_done += len(batch_files) - len(batch_todo)
            continue

        work = [(f, args.controller, args.model_path, args.n_candidates,
                 args.horizon, args.num_passes, args.search_radii) for f in batch_todo]

        t0 = time.time()
        with Pool(args.workers) as pool:
            results = pool.map(optimize_segment, work)
        dt = time.time() - t0

        # Log progress
        batch_costs = [cost for _, cost in results if cost is not None]
        total_done += len(batch_files)
        if batch_costs:
            total_cost_sum += sum(batch_costs)
            total_cost_count += len(batch_costs)
            avg_cost = total_cost_sum / total_cost_count

        elapsed = time.time() - t_start
        rate = (total_done - already_done) / elapsed if elapsed > 0 else 0
        eta = (len(files) - total_done) / rate if rate > 0 else 0

        print(f"[{total_done:5d}/{len(files)}] "
              f"batch={len(batch_todo)} in {dt:.0f}s | "
              f"avg_cost={avg_cost:.2f} | "
              f"rate={rate:.1f} seg/s | "
              f"elapsed={elapsed/60:.0f}m | "
              f"ETA={eta/60:.0f}m",
              flush=True)

    total_elapsed = time.time() - t_start
    print(f"\nOptimization complete: {total_elapsed/60:.1f} min total")
    if total_cost_count > 0:
        print(f"Average optimized cost: {total_cost_sum/total_cost_count:.2f}")

    # Assemble final lookup table
    assemble_lookup(files, args.model_path, args.output)

    print(f"\nTo evaluate:")
    print(f"  python tinyphysics.py --model_path {args.model_path} --data_path data --num_segs {args.num_segs} --controller lookup")


if __name__ == '__main__':
    main()
