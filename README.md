<h1 align="center">ZOAF: Towards Efficient Zeroth-Order Optimization for Analog/RF Circuit Design</h1>

<p align="center">
Liyan Tan<sup>1</sup>, Yequan Zhao<sup>1</sup>, Jinming Lu<sup>1</sup>, Ben F. Jamroz<sup>2</sup>, Ari Feldman<sup>2</sup>, Zheng Zhang<sup>1</sup><br>
<sup>1</sup>University of California, Santa Barbara &nbsp;&nbsp; <sup>2</sup>National Institute of Standards and Technology
</p>

<p align="center">
<a href="https://arxiv.org/abs/2606.02869">arXiv</a> &nbsp;·&nbsp;
<a href="https://arxiv.org/pdf/2606.02869">PDF</a> &nbsp;·&nbsp;
<a href="https://liyantan111.github.io/papers/zoaf/">Project page</a>
</p>

ZOAF sizes analog/RF circuits using a SPICE simulator as a black box, without surrogate models, simulator derivatives, or offline training. Because each simulation returns the design objective and all specification margins, ZOAF estimates their sensitivities from shared finite-difference probes and updates the design via feasibility-aware trust-region linear programming (LP).

- **RGE**: forward differences along a few random directions estimate objective and margin sensitivities in a low-dimensional subspace.
- **CGE**: forward differences along all coordinates yield the full Jacobian, which is updated across steps via Broyden approximations.
- **Adaptive scheduling and restarts**: each stage starts with RGE, switches to CGE when progress over a sliding window stalls, and restarts from perturbed best-so-far designs via iterated local search.
- **High-dimensional mode**: for circuits with more than 32 variables, ZOAF uses RGE exclusively with `ceil(d / 8)` directions to preserve the simulation budget.

![ZOAF overview](figures/zoaf_overview.png)

*Workflow of ZOAF: starting from the best of `M` Sobol samples, each iteration estimates sensitivities via RGE (`N` probes) or CGE (`d` probes), solves a trust-region LP step, and contracts the trust region if the candidate degrades performance.*

## Install

```bash
pip install -r requirements.txt     # numpy, scipy
```

The circuit benchmarks also require [ngspice](https://ngspice.sourceforge.io/):

| OS | Command |
|---|---|
| Ubuntu / Debian | `sudo apt-get install ngspice` |
| macOS (Homebrew) | `brew install ngspice` |
| Conda (any OS) | `conda install -c conda-forge ngspice` |

The 45 nm benchmarks invoke `ngspice` from `PATH` (or `$NGSPICE`). The sky130 benchmarks use the netlists and PDK from [AnalogGym](https://github.com/CODA-Team/AnalogGym) and require ngspice 44 or newer:

```bash
git clone https://github.com/CODA-Team/AnalogGym
unzip AnalogGym/PDK/sky130_pdk.zip -d AnalogGym/PDK
export ANALOGGYM_DIR=$PWD/AnalogGym/AnalogGym/Amplifier
export SKY130_DIR=$PWD/AnalogGym/PDK/sky130_pdk
export NGSPICE44=/path/to/ngspice-44/bin/ngspice
```

## Quick start

A two-variable toy problem that runs without a circuit simulator:

```bash
python -m examples.quickstart
```

## Run

The primary eight-circuit suite minimizes DC power subject to all circuit specifications (Table II of the paper):

| `--bench` | Circuit | `d` | Technology | Budget |
|---|---|---|---|---|
| `opamp` | two-stage Miller op-amp | 13 | 45 nm PTM | 1000 |
| `lna` | cascode LNA, 5-6 GHz, with IIP3 | 15 | 45 nm PTM | 3000 |
| `cmota` | current-mirror OTA | 17 | 45 nm PTM | 2000 |
| `fcota` | folded-cascode OTA | 18 | 45 nm PTM | 3000 |
| `smc` | AnalogGym SMC amplifier | 23 | sky130 | 3000 |
| `tcfc` | AnalogGym TCFC amplifier | 24 | sky130 | 3000 |
| `lna2` | two-stage cascode LNA, 5-6 GHz, with IIP3 | 26 | 45 nm PTM | 3000 |
| `dfcfc2_pd` | AnalogGym DFCFC2, per-device sizing | 69 | sky130 | 3000 |

Three additional tasks evaluate ZOAF on alternative design objectives under DC power limits, keeping all original specifications (Table V of the paper; budget 3000):

| `--bench` | Circuit | `d` | Objective | Power limit |
|---|---|---|---|---|
| `tcfc_ugbw` | AnalogGym TCFC | 24 | maximize UGBW (MHz) | <= 100 uW |
| `lna2_area` | two-stage cascode LNA | 26 | minimize inductor area (mm^2) | <= 10 mW |
| `dfcfc2_pd_fom` | AnalogGym DFCFC2-pd | 69 | maximize FoM_S (UGBW * C_L / P) | <= 300 uW |

```bash
python run.py --bench opamp --seed 0
python run.py --bench lna2_area --seed 0
```

Each run writes `results/<bench>/s<seed>.json`, recording per-simulation objectives and feasibility, the first feasible evaluation index, and the best feasible design with all circuit metrics.

## Reproducing the paper

| Setting | Value |
|---|---|
| Seeds | `0, 1, ..., 9` (10 independent runs per benchmark) |
| Budget | 1000 (`opamp`), 2000 (`cmota`), 3000 (all others) |
| Constants | fixed `ZOAFConfig` defaults in `zoaf/optimizer.py` (Table I of the paper) |
| Success | at least one evaluated design satisfying all specifications |
| Reported | feasible run count, simulations to first feasibility, final objective (mean and std over successful runs) |

```bash
for b in opamp lna cmota fcota smc tcfc lna2 dfcfc2_pd; do
  for s in $(seq 0 9); do python run.py --bench $b --seed $s; done
done
# Optional alternative-objective tasks (Table V): tcfc_ugbw lna2_area dfcfc2_pd_fom
python summarize.py
```

`summarize.py` prints the ZOAF rows for Tables III--V. With ngspice 41 (45 nm), ngspice 44.2 (sky130), numpy 1.24, and scipy 1.11, trajectories match the reported results simulation by simulation; newer numpy or scipy versions can diverge after several hundred steps due to different tie-breaking in the LP solver.

![Convergence](figures/convergence.png)

Convergence on four circuits over 10 runs per method. Top: fraction of feasible runs. Bottom: median and interquartile range of the best feasible power found so far. Baselines (CMA-ES, TuRBO, tSS-BO, COBYLA, DNN-Opt, AutoCkt) are excluded from this repository and were evaluated with their public settings (with DNN-Opt reimplemented from its paper).

## Using ZOAF on another problem

Wrap your simulator so it maps a normalized vector `u` in `[0, 1]^d` to an `Evaluation` carrying any scalar objective to minimize and normalized specification slacks (nonnegative when met):

```python
from zoaf import Evaluation, minimize

def f(u):                                   # u in [0, 1]^d
    m = simulate(denormalize(u))            # your simulator
    slacks = [(m["gain_db"] - 60) / 10,     # gain >= 60 dB
              (m["pm_deg"] - 60) / 30]      # PM >= 60 deg
    return Evaluation.from_slacks(objective=m["power_mw"], slacks=slacks)

res = minimize(f, d=12, budget=1000, seed=0)
```

Return `Evaluation.from_slacks(float("inf"), None)` for failed or non-convergent simulations.

## Repository layout

```
zoaf/optimizer.py   ZOAF optimizer
benchmarks/         testbenches and specifications for primary and alternative-objective tasks
models/             45 nm PTM model card and sky130 include template
run.py              runs ZOAF on one benchmark and seed
summarize.py        prints feasibility, simulations to feasibility, and final objective statistics
examples/           simulator-free quickstart example
figures/            README figures
```

## Citation

```bibtex
@article{tan2026zoaf,
  title   = {ZOAF: Towards Efficient Zeroth-Order Optimization for Analog/RF Circuit Design},
  author  = {Tan, Liyan and Zhao, Yequan and Lu, Jinming and Jamroz, Ben F. and Feldman, Ari and Zhang, Zheng},
  journal = {arXiv preprint arXiv:2606.02869},
  year    = {2026}
}
```

## Acknowledgment

This work was supported by the National Institute of Standards and Technology (NIST) under Award #70NANB24H084.

## License

Released under the MIT License; see [`LICENSE`](LICENSE) for details. `models/ptm45_bulk.lib` is the 45 nm bulk Predictive Technology Model (PTM). The AnalogGym netlists and sky130 PDK are not redistributed.
