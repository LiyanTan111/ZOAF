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

# 22-parameter amplifier — minimize passband ripple
python -m zoaf.zoaf_22param \
    --objective ripple \
    --candidates 10 --sgd_iterations 8 --sgd_K 2 --cgd_iterations 1 \
    --sgd_lr 0.1 --sgd_mu 0.05 --cgd_lr 0.05 --cgd_mu 0.3 \
    --seed 1
```

```bash
# 22-parameter amplifier — minimize peaking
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
- 10-param: `gain`, `gbp`, `power_efficiency`
- 22-param: `gain`, `gbp`, `ripple`, `peaking`, `overshoot`

Run `python -m zoaf.zoaf_22param --help` for the full list of flags.

## Baselines

The same 22-parameter benchmark can be optimized with five reference methods
under `baselines/`:

```bash
python -m baselines.cmaes_22param --objective peaking --max_evals 100 --popsize 10 --seed 1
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

## License

MIT
