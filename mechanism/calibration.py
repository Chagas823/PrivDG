from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from mechanism.dyads import ADJACENT_PAIRS, STATE_00, STATE_01, STATE_10, STATE_11

VAR_NAMES = ("a", "b", "c", "f", "d", "g", "h")


@dataclass
class CalibrationResult:
    P: np.ndarray  
    variables: dict[str, float]  
    objective: float
    status: str  
    epsilon: float
    census: tuple[float, float, float]  


def _build_P(vars_: dict[str, float]) -> np.ndarray:
    a, b, c, f, d, g, h = (vars_[k] for k in VAR_NAMES)
    r = 1 - c - f - d
    s = 1 - g - 2 * h
    P = np.array(
        [
            [1 - 2 * a - b, a, a, b],
            [c, r, f, d],
            [c, f, r, d],
            [g, h, h, s],
        ],
        dtype=float,
    )
    return P


def solve_calibration_gurobi(
    census: tuple[float, float, float],
    epsilon: float,
    lam: float = 0.3,
    *,
    license_file: str | None = None,
    env=None,
) -> CalibrationResult:

    import gurobipy as gp
    from gurobipy import GRB

    n_e, n_a, n_m = census
    if n_e < 0 or n_a < 0 or n_m < 0:
        raise ValueError("The census must be non-negative.")
    if epsilon <= 0:
        raise ValueError("epsilon  > 0")
    if lam <= 0:
        raise ValueError("lambda > 0")

    own_env = False
    if env is None:
        env = gp.Env(empty=True)
        if license_file is not None:
            env.readParams(license_file)
        env.start()
        own_env = True

    try:
        m = gp.Model("dyadicgrr_calibration", env=env)
        m.Params.OutputFlag = 0

        a = m.addVar(lb=0.0, name="a")
        b = m.addVar(lb=0.0, name="b")
        c = m.addVar(lb=0.0, name="c")
        f = m.addVar(lb=0.0, name="f")
        d = m.addVar(lb=0.0, name="d")
        g = m.addVar(lb=0.0, name="g")
        h = m.addVar(lb=0.0, name="h")

        r = 1 - c - f - d
        s = 1 - g - 2 * h

        P = [
            [1 - 2 * a - b, a, a, b],
            [c, r, f, d],
            [c, f, r, d],
            [g, h, h, s],
        ]

        for i in range(4):
            for j in range(4):
                m.addConstr(P[i][j] >= 0.0, name=f"P_{i}{j}_ge0")
                m.addConstr(P[i][j] <= 1.0, name=f"P_{i}{j}_le1")

        e_eps = math.exp(epsilon)
        for (x, y) in ADJACENT_PAIRS:
            for j in range(4):
                m.addConstr(P[x][j] <= e_eps * P[y][j], name=f"priv_{x}{y}_col{j}_a")
                m.addConstr(P[y][j] <= e_eps * P[x][j], name=f"priv_{x}{y}_col{j}_b")

        m.addConstr(n_e * b + n_a * d + n_m * s == n_m, name="balance_mutual")
        m.addConstr(2 * n_e * a + n_a * (r + f) + 2 * n_m * h == n_a, name="balance_asym")

        m.setObjective(n_a * r + n_m * s + lam * n_e * (1 - 2 * a - b), GRB.MAXIMIZE)

        m.optimize()

        if m.Status == GRB.OPTIMAL:
            vars_val = {
                "a": a.X, "b": b.X, "c": c.X, "f": f.X, "d": d.X, "g": g.X, "h": h.X,
            }
            vars_val["r"] = 1 - vars_val["c"] - vars_val["f"] - vars_val["d"]
            vars_val["s"] = 1 - vars_val["g"] - 2 * vars_val["h"]
            P_num = _build_P(vars_val)
            return CalibrationResult(
                P=P_num,
                variables=vars_val,
                objective=m.ObjVal,
                status="optimal",
                epsilon=epsilon,
                census=(n_e, n_a, n_m),
            )
        elif m.Status == GRB.INFEASIBLE:
             #Unreachable: the row-repeated matrix normalised by
            # S = n_e + n_a + n_m is always feasible (Sec. 4), so this branch
            # can only be triggered by numerical failure. Never fired in our runs.
            return CalibrationResult(
                P=np.array([]), variables={}, objective=float("nan"),
                status="infeasible", epsilon=epsilon, census=(n_e, n_a, n_m),
            )
        else:
            return CalibrationResult(
                P=np.array([]), variables={}, objective=float("nan"),
                status=f"gurobi_status_{m.Status}", epsilon=epsilon, census=(n_e, n_a, n_m),
            )
    finally:
        if own_env:
            env.close()


def symmetric_rr_matrix(epsilon: float) -> np.ndarray:
 
    p = 1.0 / (1.0 + math.exp(epsilon))
    Q = np.array([[1 - p, p], [p, 1 - p]])
    P = np.zeros((4, 4))
    bits = {0: (0, 0), 1: (1, 0), 2: (0, 1), 3: (1, 1)}
    for x, (bx1, bx2) in bits.items():
        for y, (by1, by2) in bits.items():
            P[x, y] = Q[bx1, by1] * Q[bx2, by2]
    return P


def verify_admissibility(P: np.ndarray, epsilon: float, tol: float = 1e-6) -> tuple[bool, list[str]]:

    problems = []
    e_eps = math.exp(epsilon)
    for (x, y) in ADJACENT_PAIRS:
        for j in range(4):
            pxj, pyj = P[x, j], P[y, j]
            if pyj > tol:
                ratio = pxj / pyj
                if ratio > e_eps + tol:
                    problems.append(
                        f"P[{x},{j}]/P[{y},{j}] = {ratio:.4f} > e^eps = {e_eps:.4f}"
                    )
            if pxj > tol:
                ratio = pyj / pxj
                if ratio > e_eps + tol:
                    problems.append(
                        f"P[{y},{j}]/P[{x},{j}] = {ratio:.4f} > e^eps = {e_eps:.4f}"
                    )
    return (len(problems) == 0, problems)


