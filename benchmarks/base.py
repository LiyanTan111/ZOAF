"""Shared infrastructure of the circuit benchmarks.

Every benchmark is a constrained single-objective sizing problem

    minimise  objective(x)   s.t.  spec_i(x) >= / <= target_i,   lo <= x <= hi

The optimiser sees a normalised design vector u in [0, 1]^d (log-scaled for
quantities spanning decades).  `Problem.evaluate(u)` runs one simulation and
returns a `SimResult`, i.e. a `zoaf.Evaluation` plus the raw metrics.
"""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from zoaf import Evaluation

NGSPICE = os.environ.get("NGSPICE", "ngspice")
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
FAIL_MERIT = 100.0       # merit of a failed / non-convergent simulation

_RES_RE = re.compile(r"^RES\s+(\S+)\s+(\S+)")


def run_ngspice(netlist: str, timeout: float = 30.0, ngspice: Optional[str] = None) -> Dict[str, float]:
    """Run ngspice in batch mode; collect every stdout line `RES <name> <value>`."""
    with tempfile.NamedTemporaryFile("w", suffix=".cir", delete=False) as fh:
        fh.write(netlist)
        path = fh.name
    try:
        out = subprocess.run([ngspice or NGSPICE, "-b", path], capture_output=True, text=True,
                             timeout=timeout).stdout
    except subprocess.TimeoutExpired:
        return {}
    finally:
        os.unlink(path)
    res: Dict[str, float] = {}
    for line in out.splitlines():
        m = _RES_RE.match(line.strip())
        if m:
            try:
                res[m.group(1)] = float(m.group(2))
            except ValueError:
                pass
    return res


@dataclass
class Var:
    name: str
    lo: float
    hi: float
    log: bool = True
    unit: str = ""


@dataclass
class Spec:
    """Performance spec.  Normalised margin (slack, > 0 = satisfied):
    linear: (v - target) / scale  (mirrored for '<=');  log: log10(v / target) [decades].
    Clipped to [-cap, cap] so that one wildly-off metric cannot dominate."""
    metric: str
    sense: str                      # '>=' or '<='
    target: float
    scale: Optional[float] = None   # default |target|
    log: bool = False
    cap: float = 2.0
    weight: float = 1.0

    def slack(self, v: float) -> float:
        if v is None or not np.isfinite(v) or (self.log and v <= 0):
            return -self.cap
        if self.log:
            r = np.log10(v / self.target) if self.sense == ">=" else np.log10(self.target / v)
        else:
            sc = self.scale if self.scale is not None else max(abs(self.target), 1e-12)
            r = (v - self.target) / sc if self.sense == ">=" else (self.target - v) / sc
        return float(np.clip(r, -self.cap, self.cap))

    def violation(self, v: float) -> float:
        """Normalised violation in [0, cap]."""
        if v is None or not np.isfinite(v) or (self.log and v <= 0):
            return self.cap
        if self.log:
            r = np.log10(self.target / v) if self.sense == ">=" else np.log10(v / self.target)
        else:
            sc = self.scale if self.scale is not None else max(abs(self.target), 1e-12)
            r = (self.target - v) / sc if self.sense == ">=" else (v - self.target) / sc
        return float(min(self.cap, max(0.0, r)))


@dataclass
class SimResult(Evaluation):
    metrics: Dict[str, float] = field(default_factory=dict)


class Problem:
    """Subclasses define `vars`, `specs`, `objective_metric`, `objective_ref` and `simulate`.

    `specs` define feasibility.  `vec_specs` (optional) is the list handed to the
    multi-output model; it may "lift" a spec into several smooth constraints
    (one per frequency point or per device) instead of one max/min."""

    name = "base"
    vars: List[Var] = []
    specs: List[Spec] = []
    vec_specs: Optional[List[Spec]] = None
    objective_metric = ""
    objective_ref = 1.0          # normaliser of the objective
    penalty = 5.0                # weight of the violation in the scalar merit

    @property
    def d(self) -> int:
        return len(self.vars)

    def to_phys(self, u: Sequence[float]) -> Dict[str, float]:
        u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
        out = {}
        for ui, v in zip(u, self.vars):
            if v.log:
                out[v.name] = float(np.exp(np.log(v.lo) + ui * (np.log(v.hi) - np.log(v.lo))))
            else:
                out[v.name] = float(v.lo + ui * (v.hi - v.lo))
        return out

    def simulate(self, p: Dict[str, float]) -> Optional[Dict[str, float]]:
        raise NotImplementedError

    def evaluate(self, u: Sequence[float]) -> SimResult:
        try:
            m = self.simulate(self.to_phys(u))
        except Exception:
            m = None
        inf = float("inf")
        if not m or not np.isfinite(m.get(self.objective_metric, np.nan)):
            return SimResult(inf, inf, None, inf, FAIL_MERIT, metrics=m or {})
        obj = float(m[self.objective_metric])
        viol = float(sum(s.weight * s.violation(m.get(s.metric, np.nan)) for s in self.specs))
        merit = obj / self.objective_ref + self.penalty * viol
        merit = min(merit, FAIL_MERIT) if np.isfinite(merit) else FAIL_MERIT
        slacks = np.array([s.slack(m.get(s.metric, np.nan)) for s in (self.vec_specs or self.specs)])
        c = np.log10(obj / self.objective_ref) if obj > 0 else obj / self.objective_ref
        return SimResult(obj, float(c), slacks, viol, float(merit), metrics=m)
