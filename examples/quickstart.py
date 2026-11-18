"""ZOAF on a two-variable constrained toy problem (no simulator needed).

    minimize  x0 + x1   s.t.  x0 * x1 >= 0.2,  x0 >= 0.3,  0 <= x <= 1
    optimum   x0 = x1 = sqrt(0.2) = 0.447, objective 0.894
"""
import numpy as np

from zoaf import Evaluation, minimize


def f(u):
    slacks = [(u[0] * u[1] - 0.2) / 0.2, (u[0] - 0.3) / 0.3]     # normalized, >= 0 means met
    return Evaluation.from_slacks(objective=u[0] + u[1], slacks=slacks)


res = minimize(f, d=2, budget=200, seed=0)
print("best x =", np.round(res.x, 4), " objective =", round(res.best.objective, 4),
      " feasible =", res.best.feasible, " sims =", res.n_evals)
