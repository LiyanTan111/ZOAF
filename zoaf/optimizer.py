"""ZOAF: constraint-aware, multi-output zeroth-order optimisation.

Problem (normalised design box u in [0, 1]^d):

    minimise  objective(u)   s.t.  slack_i(u) >= 0  for every spec i

Each call of the black box (one circuit simulation) returns the objective *and*
the whole vector of normalised spec slacks.  ZOAF estimates the derivatives of
all of them at once by finite differences and takes linear-programming steps on
the linearised specs:

  1. Pool      : M = max(10, d) scrambled-Sobol points, ranked feasibility-first.
  2. Stage     : from the start point, alternate ZO estimation and LP steps.
       RGE phase  N random directions (forward differences) -> derivatives of the
                  objective and every slack inside a random subspace -> LP step
                  restricted to that subspace.
       CGE phase  d coordinate differences -> full ZO Jacobian -> trust-region LP
                  step; the Jacobian is then reused with Broyden (secant) updates
                  and only re-estimated after 2 rejected steps or 10 model steps.
       The stage switches RGE -> CGE when a sliding window of W steps shows no
       progress, and ends (early stop) on the same rule after the switch.
  3. Restart   : iterated local search -- perturb the incumbent by U(-s, s)^d;
                 s doubles (up to 0.4) after two restarts without improvement.
  High-dimensional mode (d > 32): N = ceil(d / 8) random directions and no CGE
  phase (a coordinate Jacobian costs d + 1 simulations).

Candidates are compared with feasibility-first (Deb) rules.
"""
from __future__ import annotations

import warnings
from collections import deque
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np
from scipy.optimize import linprog
from scipy.stats import qmc


# ------------------------------------------------------------------ evaluation record
@dataclass
class Evaluation:
    """What the black box returns for one design.

    objective : value to minimise (+inf if the simulation failed)
    c         : objective as seen by the linear model (e.g. log10 of power)
    slacks    : normalised spec margins, >= 0 means satisfied (None if failed)
    violation : total normalised violation, 0 means feasible (+inf if failed)
    merit     : scalar penalised merit, used to rank infeasible points and to
                measure progress in the sliding window
    """
    objective: float
    c: float
    slacks: Optional[np.ndarray]
    violation: float
    merit: float

    @property
    def feasible(self) -> bool:
        return bool(np.isfinite(self.violation) and self.violation <= 0.0)

    @classmethod
    def from_slacks(cls, objective: float, slacks, penalty: float = 5.0) -> "Evaluation":
        """Convenience constructor for a generic problem: violation = sum of
        negative slacks, merit = objective + penalty * violation."""
        if slacks is None or not np.isfinite(objective):
            return cls(float("inf"), float("inf"), None, float("inf"), float("inf"))
        s = np.asarray(slacks, dtype=float)
        viol = float(np.sum(np.maximum(0.0, -s)))
        return cls(float(objective), float(objective), s, viol, float(objective + penalty * viol))


def _better(a: Evaluation, b: Optional[Evaluation]) -> bool:
    """Feasibility-first comparison (Deb's rules)."""
    if b is None:
        return True
    if a.feasible and b.feasible:
        return a.objective < b.objective
    if a.feasible != b.feasible:
        return a.feasible
    if np.isfinite(a.violation) or np.isfinite(b.violation):
        return a.violation < b.violation
    return a.merit < b.merit


# ------------------------------------------------------------------ configuration
@dataclass
class ZOAFConfig:
    N: int = 4                  # random directions per RGE estimate (d <= 32)
    n_div: int = 8              # d > 32: N = ceil(d / n_div)
    cge_max_d: int = 32         # d > cge_max_d: RGE only (no coordinate Jacobian)
    pool_size: Optional[int] = None   # default max(10, d)
    eta0: float = 0.10          # initial trust region (inf-norm, unit box)
    eta_max: float = 0.30
    eta_min: float = 2e-3
    grow: float = 1.25          # trust-region expansion after an accepted step
    shrink: float = 0.5         # ... contraction after a rejected step
    mu_rge: float = 0.05        # finite-difference radius, random directions
    mu_cge: float = 0.02        # finite-difference radius, coordinates
    mu_min: float = 1e-3
    W: int = 8                  # sliding-window length (steps)
    delta_switch: float = 1e-3  # mean relative merit improvement -> RGE to CGE
    delta_stop: float = 1e-4    # ... -> end the stage and restart
    rho: float = 20.0           # LP weight on linearised spec violations
    margin: float = 0.05        # slack demanded by the LP, annealed with the trust region
    sens_eps: float = 1e-3      # specs with |d slack / du| below this are "insensitive"
    jac_refresh: int = 10       # Broyden steps before the Jacobian is re-estimated
    ils_sigma: float = 0.1      # initial restart perturbation
    ils_sigma_max: float = 0.4


@dataclass
class Result:
    x: Optional[np.ndarray]     # best design (unit box), feasibility-first
    best: Optional[Evaluation]
    n_evals: int
    history: List[Evaluation]   # every evaluation, in order


class _Budget(Exception):
    pass


# ------------------------------------------------------------------ optimiser
class ZOAF:
    def __init__(self, f: Callable[[np.ndarray], Evaluation], d: int, seed: int = 0,
                 cfg: ZOAFConfig = ZOAFConfig()):
        self.f, self.d, self.cfg = f, d, cfg
        self.rng = np.random.default_rng(seed)
        self.N = int(np.ceil(d / cfg.n_div)) if d > cfg.N * cfg.n_div else cfg.N
        self.use_cge = d <= cfg.cge_max_d
        self.history: List[Evaluation] = []
        self.best: Optional[Tuple[np.ndarray, Evaluation]] = None
        self.budget = 0
        self._jac = None          # (dc, J): ZO Jacobian of [c; slacks] (CGE)
        self._sub = None          # (U, dc, Ds): directional derivatives (RGE)
        self._eta = cfg.eta0

    # -------------------------------------------------------------- oracle
    def _f(self, u) -> Evaluation:
        if len(self.history) >= self.budget:
            raise _Budget
        u = np.clip(u, 0.0, 1.0)
        r = self.f(u)
        self.history.append(r)
        if self.best is None or _better(r, self.best[1]):
            self.best = (u.copy(), r)
        return r

    @property
    def n_used(self) -> int:
        return len(self.history)

    # -------------------------------------------------------------- LP helpers
    def _req(self, sl, J):
        """Slack demanded by the LP: +margin, except for specs that are satisfied and
        locally insensitive (keep their current slack if it is below the margin)."""
        mg = self.cfg.margin * min(1.0, self._eta / self.cfg.eta0)
        insensitive = np.max(np.abs(J), axis=1) < self.cfg.sens_eps
        return np.where(insensitive & (sl >= 0), np.minimum(mg, sl), mg)

    def _lp(self, cost, A, b, bounds):
        try:
            res = linprog(cost, A_ub=A, b_ub=b, bounds=bounds, method="highs")
        except Exception:
            return None
        return res.x if res.status == 0 else None

    # -------------------------------------------------------------- RGE: random subspace
    def _rge(self, x, fx, mu):
        g, best, U, Dc, Ds = np.zeros(self.d), None, [], [], []
        for _ in range(self.N):
            v = self.rng.standard_normal(self.d)
            v /= np.linalg.norm(v)
            xp = np.clip(x + mu * v, 0, 1)
            if np.linalg.norm(xp - x) < 0.5 * mu:
                xp = np.clip(x - mu * v, 0, 1)
            fp = self._f(xp)
            h = np.linalg.norm(xp - x)
            if h > 0:
                g += (fp.merit - fx.merit) / h * (xp - x) / h
                if fp.slacks is not None and fx.slacks is not None:
                    U.append((xp - x) / h)
                    Dc.append((fp.c - fx.c) / h)
                    Ds.append((fp.slacks - fx.slacks) / h)
            for xx, ff in ((xp, fp), (x, fx)):
                if best is None or _better(ff, best[1]):
                    best = (xx, ff)
        self._sub = (np.array(U).T, np.array(Dc), np.array(Ds).T) if U else None
        return g / self.N, best

    def _rge_step(self, x, fx, eta):
        """LP over the random subspace: s = U a, min dc.a + rho sum(t),
        slack + Ds a + t >= req, t >= 0, box and trust region on x + s."""
        if self._sub is None or fx.slacks is None:
            return None
        U, dc, Ds = self._sub
        k, m = U.shape[1], Ds.shape[0]
        sl = fx.slacks
        A = np.vstack([np.hstack([-Ds, -np.eye(m)]),
                       np.hstack([U, np.zeros((self.d, m))]),
                       np.hstack([-U, np.zeros((self.d, m))])])
        b = np.concatenate([sl - self._req(sl, Ds), np.minimum(eta, 1 - x), -np.maximum(-eta, -x)])
        z = self._lp(np.concatenate([dc, self.cfg.rho * np.ones(m)]), A, b,
                     [(None, None)] * k + [(0, None)] * m)
        return None if z is None else U @ z[:k]

    # -------------------------------------------------------------- CGE: full ZO Jacobian
    def _cge(self, x, fx, mu):
        d = self.d
        g, best, dc, J = np.zeros(d), None, np.zeros(d), None
        for i in range(d):
            if x[i] + mu <= 1.0:
                xp, xm = x.copy(), x
                xp[i] += mu
                fp, fm = self._f(xp), fx
            else:
                xp, xm = x, x.copy()
                xm[i] -= mu
                fp, fm = fx, self._f(xm)
            h = xp[i] - xm[i]
            g[i] = (fp.merit - fm.merit) / h if h > 0 else 0.0
            if h > 0 and fp.slacks is not None and fm.slacks is not None:
                if J is None:
                    J = np.zeros((len(fp.slacks), d))
                dc[i] = (fp.c - fm.c) / h
                J[:, i] = (fp.slacks - fm.slacks) / h
            for xx, ff in ((xp, fp), (xm, fm)):
                if best is None or _better(ff, best[1]):
                    best = (xx, ff)
        self._jac = (dc, J)
        return g, best

    def _cge_step(self, x, fx, eta):
        """Trust-region LP: min dc.s + rho sum(t), slack + J s + t >= req, t >= 0,
        |s|_inf <= eta, 0 <= x + s <= 1."""
        if self._jac is None or self._jac[1] is None or fx.slacks is None:
            return None
        dc, J = self._jac
        m, d = J.shape
        sl = fx.slacks
        lo, hi = np.maximum(-eta, -x), np.minimum(eta, 1 - x)
        z = self._lp(np.concatenate([dc, self.cfg.rho * np.ones(m)]), np.hstack([-J, -np.eye(m)]),
                     sl - self._req(sl, J), [(lo[i], hi[i]) for i in range(d)] + [(0, None)] * m)
        return None if z is None else z[:d]

    def _broyden(self, s, f0, f1):
        ss = float(s @ s)
        if f0.slacks is None or f1.slacks is None or ss < 1e-16:
            return
        dc, J = self._jac
        dc = dc + ((f1.c - f0.c) - dc @ s) * s / ss
        J = J + np.outer((f1.slacks - f0.slacks) - J @ s, s) / ss
        self._jac = (dc, J)

    # -------------------------------------------------------------- main loop
    def run(self, budget: int) -> Result:
        self.budget = budget
        try:
            self._run(budget)
        except _Budget:
            pass
        return Result(None if self.best is None else self.best[0],
                      None if self.best is None else self.best[1], self.n_used, self.history)

    def _run(self, budget):
        c, d = self.cfg, self.d
        M = c.pool_size or max(10, d)
        with warnings.catch_warnings():     # Sobol balance warning for M != 2^k
            warnings.simplefilter("ignore")
            P = qmc.Sobol(d, scramble=True, seed=int(self.rng.integers(2**31 - 1))).random(M)
        F = [self._f(p) for p in P]
        start = min(range(M), key=lambda i: (0, F[i].objective) if F[i].feasible else (1, F[i].merit))
        x, fx = P[start].copy(), F[start]
        sigma, no_imp = c.ils_sigma, 0
        inc_before = self.best[1]
        while True:
            self._stage(x, fx, budget)
            if self.n_used >= budget:
                return
            # iterated local search: perturb the incumbent, widen after 2 failed restarts
            if _better(self.best[1], inc_before):
                sigma, no_imp = c.ils_sigma, 0
            else:
                no_imp += 1
                if no_imp >= 2:
                    sigma, no_imp = min(c.ils_sigma_max, 2 * sigma), 0
            inc_before = self.best[1]
            x = np.clip(self.best[0] + self.rng.uniform(-sigma, sigma, d), 0, 1)
            fx = self._f(x)

    def _stage(self, x, fx, budget):
        c, d = self.cfg, self.d
        phase, switched = "rge", False
        eta = c.eta0
        win = deque(maxlen=c.W)
        need_fd, fails, model_iters = True, 0, 0
        while True:
            cost = self.N + 1 if phase == "rge" else d + 1
            if self.n_used + cost > budget:
                if self.n_used + 2 * self.N + 1 <= budget:
                    phase = "rge"         # spend leftovers on cheap RGE steps
                else:                     # burn the remainder on random local probes
                    while self.n_used < budget:
                        u = np.clip(x + eta * self.rng.standard_normal(d) / np.sqrt(d), 0, 1)
                        fu = self._f(u)
                        if _better(fu, fx):
                            x, fx = u, fu
                    return
            mu = max(c.mu_min, min(c.mu_rge if phase == "rge" else c.mu_cge, eta))
            self._eta = eta
            use_model = phase == "cge" and not need_fd and self._jac is not None and self._jac[1] is not None
            if use_model:
                g, probe = np.zeros(d), None
                model_iters += 1
            elif phase == "rge":
                g, probe = self._rge(x, fx, mu)
            else:
                g, probe = self._cge(x, fx, mu)
                need_fd, fails, model_iters = False, 0, 0
            x0, f0 = x.copy(), fx
            step = self._cge_step(x, fx, eta) if phase == "cge" else self._rge_step(x, fx, eta)
            gn = np.linalg.norm(g)
            if step is None and gn > 0 and np.isfinite(gn):
                step = -eta * g / gn      # fallback: merit-gradient step
            if step is None and use_model:
                need_fd = True
                continue
            ok = False
            if step is not None and np.linalg.norm(step) > 1e-12:
                cand = np.clip(x + step, 0, 1)
                fc = self._f(cand)
                if phase == "cge" and self._jac is not None and self._jac[1] is not None:
                    self._broyden(cand - x0, f0, fc)
                if _better(fc, fx):
                    x, fx, ok = cand, fc, True
            if phase == "cge":
                fails = 0 if ok else fails + 1
                if fails >= 2 or model_iters >= c.jac_refresh:
                    need_fd = True
            if probe is not None and _better(probe[1], fx):
                x, fx = probe[0].copy(), probe[1]
            eta = min(c.eta_max, eta * c.grow) if ok else eta * c.shrink
            win.append(max((f0.merit - fx.merit) / max(abs(f0.merit), 1e-12), 0.0))
            full = len(win) == c.W
            mean_imp = float(np.mean(win))
            if not switched and self.use_cge:
                if ((full and mean_imp <= c.delta_switch) or eta < 4 * c.eta_min) \
                        and budget - self.n_used >= 2 * d + 1:
                    phase, switched = "cge", True
                    eta = max(eta, c.eta0 / 2)
                    win.clear()
                    continue
            if (switched or not self.use_cge) and (eta < c.eta_min or (full and mean_imp <= c.delta_stop)):
                return
            if self.n_used >= budget:
                return


def minimize(f: Callable[[np.ndarray], Evaluation], d: int, budget: int, seed: int = 0,
             cfg: ZOAFConfig = ZOAFConfig()) -> Result:
    """Run ZOAF on `f` (unit box [0, 1]^d) for `budget` evaluations."""
    return ZOAF(f, d, seed, cfg).run(budget)
