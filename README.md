<h1 align="center">ZOAF: Towards Efficient Zeroth-Order Optimization for Analog/RF Circuit Design</h1>

<p align="center"><b>Under review</b></p>

<p align="center">
Liyan Tan<sup>1</sup>, Yequan Zhao<sup>1</sup>, Jinming Lu<sup>1</sup>, Ben F. Jamroz<sup>2</sup>, Ari Feldman<sup>2</sup>, Zheng Zhang<sup>1</sup><br>
<sup>1</sup>University of California, Santa Barbara &nbsp;&nbsp; <sup>2</sup>National Institute of Standards and Technology
</p>

<p align="center">
<a href="https://arxiv.org/abs/2606.02869">arXiv</a> &nbsp;·&nbsp;
<a href="https://arxiv.org/pdf/2606.02869">PDF</a> &nbsp;·&nbsp;
<a href="https://liyantan111.github.io/papers/zoaf/">Project page</a>
</p>

ZOAF sizes analog/RF circuits with a SPICE simulator as a black box. It needs no surrogate model,
no simulator derivatives and no training. One simulation returns the power and the margin of every
specification. ZOAF estimates the sensitivities of all of them from the same finite-difference
probes and moves the design by trust-region linear-programming (LP) steps on the linearized
specifications.

- **RGE**: forward differences along a few random directions give the derivatives of the power and
  every margin inside a random subspace.
- **CGE**: forward differences along all coordinates give the full Jacobian, which is then reused
  through Broyden updates.
- Each stage starts with RGE and switches to CGE when a sliding window shows no progress.
  Stages restart from a perturbation of the best design (iterated local search).
- For more than 32 variables ZOAF uses RGE only, with `ceil(d / 8)` directions.

![ZOAF overview](figures/zoaf_overview.png)

One SPICE run of a design returns its power and the margins of all specifications. ZOAF starts from
the best of `M` Sobol points, estimates the derivatives by forward differences along `N` random
directions (RGE) or along all `d` coordinates (CGE), and takes the step given by a small LP inside
the trust region. A step that makes the design worse is undone and the trust region shrinks.

## Install

```bash
pip install -r requirements.txt     # numpy, scipy
```

The benchmarks also need [ngspice](https://ngspice.sourceforge.io/):

| OS | Command |
|---|---|
| Ubuntu / Debian | `sudo apt-get install ngspice` |
| macOS (Homebrew) | `brew install ngspice` |
| Conda (any OS) | `conda install -c conda-forge ngspice` |

The 45 nm benchmarks call `ngspice` from the `PATH` (or `$NGSPICE`). The sky130 benchmarks use the
netlists and PDK of [AnalogGym](https://github.com/CODA-Team/AnalogGym) and need ngspice 44 or
newer:

```bash
git clone https://github.com/CODA-Team/AnalogGym
unzip AnalogGym/PDK/sky130_pdk.zip -d AnalogGym/PDK
export ANALOGGYM_DIR=$PWD/AnalogGym/AnalogGym/Amplifier
export SKY130_DIR=$PWD/AnalogGym/PDK/sky130_pdk
export NGSPICE44=/path/to/ngspice-44/bin/ngspice
```

## Quick start

A two-variable toy problem that needs no simulator:

```bash
python -m examples.quickstart
```

## Run

All benchmarks minimize the power subject to every specification (Table I of the paper).

| `--bench` | Circuit | d | Technology | Budget |
|---|---|---|---|---|
| `opamp` | two-stage Miller op-amp | 13 | 45 nm PTM | 1000 |
| `lna` | cascode LNA, 5-6 GHz, with IIP3 | 15 | 45 nm PTM | 3000 |
| `cmota` | current-mirror OTA | 17 | 45 nm PTM | 2000 |
| `fcota` | folded-cascode OTA | 18 | 45 nm PTM | 3000 |
| `smc` | AnalogGym SMC amplifier | 23 | sky130 | 3000 |
| `tcfc` | AnalogGym TCFC amplifier | 24 | sky130 | 3000 |
| `lna2` | two-stage cascode LNA, 5-6 GHz, with IIP3 | 26 | 45 nm PTM | 3000 |
| `dfcfc2_pd` | AnalogGym DFCFC2, one size per transistor | 69 | sky130 | 3000 |

```bash
python run.py --bench opamp --seed 0
```

The run is written to `results/<bench>/s<seed>.json`: the objective and feasibility of every
simulation, the index of the first feasible design, and the best design with all its metrics.

## Reproducing the paper

| Setting | Value |
|---|---|
| Seeds | `0, 1, ..., 9` (one independent run per seed) |
| Budget | 1000 simulations (`opamp`), 2000 (`cmota`), 3000 (others) |
| Constants | the defaults of `ZOAFConfig` in `zoaf/optimizer.py` (Table IV), the same for every circuit |
| Success | at least one design that meets all specifications |
| Reported | successful runs, simulations to the first feasible design, final power (mean and std over the successful runs) |

```bash
for b in opamp lna cmota fcota smc tcfc lna2 dfcfc2_pd; do
  for s in $(seq 0 9); do python run.py --bench $b --seed $s; done
done
python summarize.py
```

`summarize.py` prints the ZOAF rows of Tables II and III. With ngspice 41 (45 nm), ngspice 44.2
(sky130), numpy 1.24 and scipy 1.11, the runs match the reported ones simulation by simulation.
Newer numpy and scipy versions also work, but a run can leave the reported trajectory after a few
hundred simulations, because the LP solver of scipy may return a different optimal step.

![Convergence](figures/convergence.png)

Convergence on four circuits (10 runs per method). Top: share of runs that have found a feasible
design. Bottom: median and interquartile range of the best feasible power so far.

The baselines (CMA-ES, TuRBO, tSS-BO, COBYLA, DNN-Opt, AutoCkt) are not part of this repository.
They were run with the settings of their public implementations; DNN-Opt has no public code and was
re-implemented from its paper.

## Using ZOAF on another problem

The black box receives a design in the unit box and returns an `Evaluation`. Slacks are normalized
specification margins; a slack of zero or more means the specification is met.

```python
from zoaf import Evaluation, minimize

def f(u):                                   # u in [0, 1]^d
    m = simulate(denormalize(u))            # your simulator
    slacks = [(m["gain_db"] - 60) / 10,     # gain >= 60 dB
              (m["pm_deg"] - 60) / 30]      # PM >= 60 deg
    return Evaluation.from_slacks(objective=m["power_mw"], slacks=slacks)

res = minimize(f, d=12, budget=1000, seed=0)
```

A failed simulation should return `Evaluation.from_slacks(float("inf"), None)`.

## Repository layout

```
zoaf/optimizer.py   ZOAF
benchmarks/         testbenches and specifications of the eight circuits
models/             45 nm PTM model card, sky130 include template
run.py              runs ZOAF on one benchmark and seed
summarize.py        success, simulations to the first feasible design, final power
examples/           toy problem
figures/            figures of this README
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

This work was supported by the National Institute of Standards and Technology
(NIST) under Award #70NANB24H084.

## License

This project is released under the MIT License. See [`LICENSE`](LICENSE) for the full text.
`models/ptm45_bulk.lib` is the 45 nm bulk Predictive Technology Model (PTM). The AnalogGym netlists
and the sky130 PDK are not redistributed.
