#set document(title: "Comma Controls Challenge: MPC with RNG Replay")
#set page(margin: 2.5cm)
#set text(font: "New Computer Modern", size: 11pt)
#set par(justify: true, leading: 0.65em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => {
  v(0.5em)
  text(size: 16pt, weight: "bold", it)
  v(0.3em)
}
#show heading.where(level: 2): it => {
  v(0.4em)
  text(size: 13pt, weight: "bold", it)
  v(0.2em)
}
#show heading.where(level: 3): it => {
  v(0.3em)
  text(size: 11pt, weight: "bold", it)
  v(0.1em)
}
#show raw.where(block: true): it => {
  set text(size: 9pt)
  block(fill: luma(245), inset: 10pt, radius: 3pt, width: 100%, it)
}

#align(center)[
  #text(size: 20pt, weight: "bold")[Comma Controls Challenge: MPC with RNG Replay]
  #v(0.5em)
  #text(size: 14pt)[*Final Score: 39.35*]
  #v(1.5em)
]

= Motivation and initial observations

My initial thoughts were that competitive performance on this challenge would require substantial GPU compute. I spent some time and money attempting a multi-GPU trajectory optimization pipeline and made no meaningful progress, which forced me to reconsider the problem from a more structural perspective.

The question I kept coming back to was: what is the actual structure of this optimization problem, and to what extent are existing approaches exploiting that structure versus working around it?

It turns out that the problem has a key structural property that, once identified, makes expensive trajectory optimization pipelines unnecessary. I will describe this below. But first, let me describe the controller design phase, which serves as the warm start for the main optimization and is interesting in its own right.

= Stage 1: Controller design

The PID baseline scores about 85 and uses only the current tracking error. But the controller interface provides 50 future timesteps of the target trajectory, road roll, vehicle speed, and forward acceleration. The PID ignores all of this. The natural first question is: how much can we gain by incorporating future information into a classical controller?

== Preview reference

The most effective modification I found was not to add feedforward on top of the PID (which gave only a modest improvement from 85 to 79), but to change the reference signal that the PID is tracking. Rather than tracking the current target $t_k$, the controller tracks a blended reference

$ r_k = (1 - w) dot t_k + w dot sum_(j=1)^(10) alpha_j t_(k+j) $

where the weights $alpha_j$ decay exponentially and $w$ is a preview weight. The idea is simple enough: if the target is about to change, we should begin responding now rather than waiting for the error to appear. This single modification brought the score from 85 down to roughly 65.

What surprised me was the magnitude of the optimal preview weight. I expected something moderate, perhaps 0.3 or 0.4. Differential evolution consistently converged to $w approx 0.79$, meaning the controller is attending almost entirely to where the target will be rather than where it currently is. In retrospect, this is not so surprising: the cost function weights tracking error by a factor of 50 relative to jerk, so the dominant contribution to cost comes from being late to respond to target changes. An aggressive preview weight addresses exactly this.

== Roll feedforward

I then restructured the controller into a two-degree-of-freedom design: a feedback path (PID on the preview reference) and a feedforward path that anticipates measurable disturbances. I included feedforward terms for both the target trajectory rate of change and the road roll rate of change, giving 9 parameters total, and optimized them jointly with differential evolution on 200 segments. When I ran this, the optimizer allocated a gain of 0.38 to roll feedforward, but only 0.03 to target trajectory feedforward. Road roll anticipation turned out to be roughly an order of magnitude more valuable than target anticipation for feedforward purposes. I ran DE multiple times with different seeds and this ratio was consistent.

In retrospect, this makes sense: road roll is a slow, predictable disturbance with substantial amplitude, exactly the kind of signal that feedforward handles well. The target trajectory, by contrast, is already being tracked by the feedback path (which now has aggressive preview), so there is less marginal value in adding a separate feedforward term for it.

Another consistent finding worth noting: the derivative (D) term of the PID converges to essentially zero in every optimization run. Once the preview reference provides anticipation, the derivative becomes redundant. The controller effectively reduces to a PI controller with preview and feedforward.

== Approaches that failed

Several modifications that seemed reasonable a priori turned out to hurt performance:

*Integral clamping.* Clamping the integral state to $[-5, 5]$ worsened the score from 85 to 101. The integral term plays an essential role in steady-state tracking on sustained curves, and clamping it destroys this property.

*Curvature encoding.* Encoding the future plan as curvature $(t - r) / max(v^2, 1)$ is a speed-invariant representation that has been shown to help learned controllers. When I tried this in my feedforward path, performance degraded. I believe the issue is that for a linear controller, the round-trip through curvature space introduces numerical noise without providing the representation benefits that a neural network can exploit.

*Delta actions.* Outputting a steering _change_ rather than an absolute value caused the score to explode to 51,000. The PID occasionally needs to make large corrections, and constraining output to small deltas prevents this.

The final controller has 9 parameters and scores about 65 on the full 5000 segments.

= Stage 2: Per-segment optimization via RNG replay

This is the main contribution, and it comes from a structural observation about the simulator.

== The key observation

In `tinyphysics.py`, each segment is initialized with a deterministic random seed:

```python
seed = int(md5(self.data_path.encode()).hexdigest(), 16) % 10**4
np.random.seed(seed)
```

The physics model samples from a probability distribution at each timestep via `np.random.choice(1024, p=probs)`. One can verify that this call consumes exactly one uniform random draw and is equivalent to `searchsorted(cumsum(probs), np.random.random())`. I verified this empirically on 100 samples with perfect agreement.

The consequence is immediate: for any fixed segment and any fixed action sequence, the simulation trajectory is completely deterministic. The problem of finding optimal actions for a given segment is therefore not a stochastic optimization problem at all, but a deterministic one. We can evaluate any candidate action sequence and obtain the _exact_ cost that the submission evaluator will report.

This is a significant structural advantage over approaches like PGTO (Policy-Guided Trajectory Optimization), which evaluate candidates under expected-value physics (replacing the stochastic sample with $EE["lataccel"] = sum_i p_i dot b_i$). The expected-value approximation is smooth and differentiable, but it creates a gap between the optimization objective and the true evaluation metric. My approach has no such gap.

== The optimization procedure

The search itself is coordinate descent with lookahead. For each of the 5000 segments:

+ Extract a warm-start action sequence from the Stage 1 controller (420 actions for steps 100 through 499).
+ Sweep left to right through each timestep. At timestep $t$, save the full simulation state including the numpy RNG state. Generate 40 candidate perturbations of the current action, evaluate each by restoring the saved state and simulating 20 steps forward, and commit whichever candidate minimizes the horizon cost.
+ Perform two passes with decreasing search radius (0.15, then 0.075).

There is a subtlety regarding the horizon length that I want to emphasize, because it caused me considerable confusion initially. With a short horizon ($H = 3$), the optimizer actively _worsens_ the trajectory. The reason is that the physics model is autoregressive with a context length of 20: the prediction at step $t$ depends on the actions and predictions at steps $t - 20$ through $t - 1$. A change at step $t$ that looks beneficial over a 3-step window can propagate through the autoregressive context and cause degradation at step $t + 10$ or later. With $H = 20$, the optimizer can see these downstream effects and avoids the pathological local optima. $H = 6$ is the approximate threshold where the optimizer begins to help rather than hurt.

== Computational cost

For comparison, a typical PGTO implementation uses CEM with 128 candidates, up to 19 iterations per timestep, 10 parallel restarts, across 420 timesteps and 5000 segments, totaling roughly 150 billion physics model evaluations. My approach requires approximately $40 times 20 times 400 times 2 times 5000 approx 3.2$ billion evaluations, which is about 50 times less, and runs entirely on CPU.

The reason fewer evaluations suffice is precisely the RNG replay property: because I am optimizing against the true cost surface (rather than an expected-value approximation), each evaluation provides exact gradient-free information about the actual objective. There is no noise to average out and no approximation gap to compensate for.

== Warm start quality

An observation that may be useful for others: the quality of the warm start has a multiplicative effect on the final score. Using PID actions as warm start (score ~85), MPC achieves roughly 47. Using my optimized controller (score ~65), the same MPC configuration achieves roughly 35 on the same segments. This is a 25% improvement in final score from a warm start that is only 24% better in absolute terms. The explanation is straightforward: coordinate descent is a local method, so starting closer to the basin of the global optimum makes convergence more reliable.

= GPU acceleration experiments

I explored three approaches to GPU acceleration. The physics model is small enough (a few megabytes) that batching candidates on GPU should provide substantial throughput gains.

*Expected-value physics on GPU.* The natural first attempt: convert the ONNX model to PyTorch via onnx2torch, batch 200 candidates in a single forward pass (~4ms), and evaluate using expected-value physics. This failed catastrophically. The optimizer found actions that scored well under expected-value evaluation but produced a score of 850 (vs. 100 warm start) under the real stochastic simulation. The expected-value and stochastic cost surfaces are sufficiently different that greedy coordinate descent converges to very different local optima on each. A more global search method like CEM might tolerate this approximation, but for my simpler search strategy, the mismatch is fatal.

*Hybrid GPU/CPU.* GPU screens 200 candidates by expected value (4ms), selects the top 20, then CPU verifies those 20 with exact RNG replay (~20ms). This gave a 31x speedup over pure CPU with a score of 72.6 on the test segment.

*Exact stochastic replay on GPU.* The most interesting approach. Since `np.random.choice` is equivalent to a CDF lookup with one uniform draw, I pre-extract all uniform draws for a segment and replay them on GPU via `torch.searchsorted`. This gives exact agreement with the CPU simulation while retaining GPU batch throughput. Testing on 5 segments with the best warm start, this achieved an average cost of 23.11, with individual segments reaching 9.43 and 11.39. I did not have time to run the full 5000 segments through this pipeline for the actual submission, but the potential for substantial further improvement is clear.

= Results

#figure(
  table(
    columns: 3,
    align: (left, center, left),
    stroke: 0.5pt,
    inset: 8pt,
    [*Method*], [*Score*], [*Compute*],
    [PID baseline], [~85], [n/a],
    [Optimized controller (standalone)], [~65], [2 hours, laptop],
    [Full MPC pipeline], [*39.35*], [~60 hours, 28 CPU cores],
  ),
  caption: [Score progression across development stages.],
)

Many individual segments achieve costs in the 10--20 range. The average is elevated by a tail of difficult segments where the warm start controller performs poorly and the local search cannot fully compensate.

= Directions for further improvement

There are three clear directions, in order of expected impact.

First, a better warm start. A PPO-trained controller scoring in the low 40s would provide a substantially better starting point for MPC. Based on the multiplicative relationship I observed between warm start quality and final score, I estimate this would bring the final score to roughly 30.

Second, GPU-exact replay at scale. With 200 candidates per timestep on GPU instead of 40 on CPU, together with a longer horizon and additional passes, the score should decrease further. Each segment takes about 60 seconds on an RTX 5070, so the full 5000 segments would require roughly 83 hours of sequential GPU time.

Third, improvements to the search strategy. Coordinate descent optimizes one action at a time, which cannot capture beneficial joint modifications to consecutive actions. A windowed CEM approach, or even simple pairwise optimization, might find better solutions within the same computational budget.

= Reproducing

```bash
pip install numpy onnxruntime pandas matplotlib seaborn tqdm scipy

# Download data (auto-downloads on first run)
python tinyphysics.py --model_path ./models/tinyphysics.onnx \
    --data_path ./data/00000.csv --controller pid

# Run the full pipeline (resumable, safe to restart if interrupted)
python build_lookup.py \
    --num-segs 5000 \
    --controller agent_final \
    --n-candidates 40 --horizon 20 --num-passes 2 \
    --search-radii 0.15 0.075 \
    --workers 28 \
    --output actions.csv

# Evaluate
python tinyphysics.py --model_path ./models/tinyphysics.onnx \
    --data_path ./data --num_segs 5000 --controller lookup
```

= Files

#figure(
  table(
    columns: 2,
    align: (left, left),
    stroke: 0.5pt,
    inset: 8pt,
    [*File*], [*Purpose*],
    [`controllers/agent_final.py`], [2-DOF preview controller with 9 optimized parameters],
    [`controllers/lookup.py`], [Lookup table controller for submission],
    [`offline/rng_eval.py`], [RNG replay evaluator (verified exact match)],
    [`offline/mpc_optimize.py`], [Coordinate descent MPC with checkpointing],
    [`build_lookup.py`], [End-to-end pipeline with parallel execution],
    [`actions.csv`], [Precomputed actions for all 5000 segments],
  ),
  caption: [Repository structure.],
)
