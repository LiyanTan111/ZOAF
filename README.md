# ZOAF: Towards Efficient Zeroth-Order Optimization for Analog/RF Circuit Design

ZOAF is a sample-efficient zero-order optimization framework for analog and
RF circuit parameter design. It treats the SPICE simulator as a **black box**
— no surrogate model, no automatic-differentiation hooks, no symbolic
analysis — and only queries circuit performance through forward simulations.

The method has two ingredients that, together, give it both broad coverage
and tight convergence on highly multi-modal SPICE landscapes:

1. **Multi-start quasi-random sampling.** Initial candidates are drawn from
   Sobol / Halton / Latin-Hypercube sequences instead of uniform random
   points, giving more uniform coverage of the bound box and reducing the
   chance of every restart falling into the same basin.
2. **Two-phase ZO refinement.** From the best sampled candidate, ZOAF runs:
   - a **ZO-SGD phase** that estimates the gradient from `K` random
     unit-direction probes — fast progress over rough terrain;
   - then a **ZO-CGD phase** that does per-coordinate two-point finite
     differences — sharp local refinement.
   The first phase escapes local valleys; the second nails down the optimum.

![Multi-start ZO](Multi-start%20ZO.png)

Illustration of the multi-start ZO optimizer.
**(a)** 2-D Ackley objective landscape.
**(b)** One-shot initial sampling of candidate starting designs.
**(c)** First stage: start from the top-ranked design and perform one ZO
gradient estimation.
**(d)** Two example trajectories — the first start gets trapped in a local
minimum; the second reaches the global minimum.

## Install

```bash
pip install -r requirements.txt
# also: ngspice (system package — see INSTALL.md)
```

## Run

```bash
export PYTHONPATH=$(pwd)

# Two-Stage Cascaded Signal-Conditioning Amplifier — minimize passband ripple
python -m zoaf.zoaf_22param \
    --objective ripple \
    --candidates 10 --sgd_iterations 8 --sgd_K 2 --cgd_iterations 1 \
    --sgd_lr 0.1 --sgd_mu 0.05 --cgd_lr 0.05 --cgd_mu 0.3 \
    --seed 1
```

```bash
# Two-Stage Cascaded Signal-Conditioning Amplifier — minimize peaking
python -m zoaf.zoaf_22param \
    --objective peaking \
    --candidates 10 --sgd_iterations 8 --sgd_K 2 --cgd_iterations 1 \
    --seed 1
```

```bash
# 10-parameter amplifier — maximize DC gain
python -m zoaf.zoaf_10param \
    --objective gain \
    --candidates 10 --sgd_iterations 8 --cgd_iterations 1 \
    --seed 1
```

Available objectives:
- `zoaf.zoaf_10param`: `gain`, `gbp`, `power_efficiency`
- `zoaf.zoaf_22param` (Two-Stage Cascaded Signal-Conditioning Amplifier):
  `gain`, `gbp`, `ripple`, `peaking`, `overshoot`

Run `python -m zoaf.zoaf_22param --help` for the full list of flags.

## Baselines

The same Two-Stage Cascaded Signal-Conditioning Amplifier benchmark can be
optimized with five reference methods under `baselines/`:

```bash
python -m baselines.cmaes_22param --objective peaking --max_evals 100 --seed 1
python -m baselines.de_22param    --objective peaking --budget 100   --popsize 10 --seed 1
python -m baselines.pso_22param   --objective peaking --budget 100                --seed 1
python -m baselines.turbo_22param --objective peaking --total_budget 100 --n_initial 30 --seed 1
python -m baselines.autockt.train_autockt --objective peaking --budget 100

# DNN-Opt: 3 stages — collect data, train DNN, then inference
python -m baselines.dnn_opt.dnn_runner --collect --samples 1000
python -m baselines.dnn_opt.dnn_runner --train --train_focus peaking
python -m baselines.dnn_opt.dnn_runner --optimize --target_peaking 0.1
```

CMA-ES / DE / PSO / TuRBO only need `numpy + scipy + scikit-learn`; AutoCkt
also needs `gymnasium + stable-baselines3`; DNN-Opt needs `torch`.
See `requirements.txt`.

## Reproducing the Two-Stage Cascaded Signal-Conditioning Amplifier benchmark

Headline result (peaking, 100 random seeds, 100-evaluation budget):

![Best-so-far convergence on peaking](figures/convergence_peaking.png)

Solid lines: median across 100 seeds; shaded bands: inter-quartile range
(25th–75th percentile); dotted lines: 10th and 90th percentiles. Convergence
curves for ripple and overshoot are in
[`figures/convergence_ripple.{png,pdf}`](figures/convergence_ripple.pdf)
and
[`figures/convergence_overshoot.{png,pdf}`](figures/convergence_overshoot.pdf).

The headline numbers in the paper are produced by running each method
under the protocol below.

| Setting | Value |
|---|---|
| Random seeds | `1, 2, ..., 100` (one independent run per seed) |
| SPICE budget per run | `100` evaluations |
| Hyper-parameters | as shown in the per-method commands below (paper defaults) |
| Aggregation | per-seed best, then min / 10th pct / median / mean / 90th pct / max |

All commands assume `PYTHONPATH=$(pwd)`. Replace `--seed 1` with each value
in `1..100` to reproduce the full sweep, then aggregate the printed best
value across the 100 runs.

```bash
# ZOAF (ours)
python -m zoaf.zoaf_22param \
    --objective peaking \
    --candidates 10 --sgd_iterations 8 --sgd_K 2 --cgd_iterations 1 \
    --sgd_lr 0.1 --sgd_mu 0.05 --cgd_lr 0.05 --cgd_mu 0.3 \
    --seed 1
```

```bash
# CMA-ES (popsize defaults to 4+⌊3·ln(d)⌋ = 13 for d=22)
python -m baselines.cmaes_22param \
    --objective peaking --max_evals 100 --seed 1
```

```bash
# Differential Evolution (DE)
python -m baselines.de_22param \
    --objective peaking --budget 100 --popsize 10 --seed 1
```

```bash
# Particle Swarm Optimization (PSO)
python -m baselines.pso_22param \
    --objective peaking --budget 100 --seed 1
```

```bash
# TuRBO-1
python -m baselines.turbo_22param \
    --objective peaking --total_budget 100 --n_initial 30 --seed 1
```

```bash
# AutoCkt (PPO). The training script does not expose a --seed flag; seed
# control is via setting numpy / torch / stable-baselines3 RNG globally
# before launching, e.g. `PYTHONHASHSEED=1 python -c "import random, \
# numpy, torch; random.seed(1); numpy.random.seed(1); torch.manual_seed(1)" \
# && python -m baselines.autockt.train_autockt ...`
python -m baselines.autockt.train_autockt --objective peaking --budget 100
```

```bash
# DNN-Opt (3-stage workflow: collect → train → optimise).
# All 3 stages combined to consume 100 SPICE evaluations: 99 random
# samples for surrogate training + 1 Actor-recommended verification.
python -m baselines.dnn_opt.dnn_runner --collect --samples 99
python -m baselines.dnn_opt.dnn_runner --train --train_focus peaking
python -m baselines.dnn_opt.dnn_runner --optimize --target_peaking 0.001
```

Substitute `--objective` with any supported metric (`ripple`, `peaking`,
`overshoot`, `gbp`, `gain`) and the matching `--target_*` flag for DNN-Opt.
Each method prints a final summary line of the form `Best <objective>: <value>`
(ZOAF prints `Best objective: <signed value>`; for minimisation objectives
the printed value is the negation of the physical metric).

## License

MIT
