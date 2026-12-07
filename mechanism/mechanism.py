from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mechanism.dyads import (
    STATE_00, STATE_01, STATE_10, STATE_11,
    Census,  states_to_edges_sparse,
    occupied_dyad_states, n_dyads_of, census_from_occupied
)
from mechanism.calibration import CalibrationResult, symmetric_rr_matrix


def sample_geometric_two_sided(scale: float, rng: np.random.Generator) -> int:

    if scale <= 0:
        raise ValueError("scale (epsilon0/2)  > 0")
    p = 1 - np.exp(-scale)
    g1 = rng.geometric(p) - 1
    g2 = rng.geometric(p) - 1
    return int(g1 - g2)




def noisy_census(census, epsilon0, n_dyads, rng):
    scale = epsilon0 / 2.0

    noisy_e = max(0, census.n_empty + sample_geometric_two_sided(scale, rng))

    noisy_a = max(0, census.n_asym + sample_geometric_two_sided(scale, rng))

    D = n_dyads
    total = noisy_e + noisy_a

    if total > D:
        # Proportional scaling with integer rounding.
        noisy_e = (2 * D * noisy_e + total) // (2 * total)
        noisy_a = D - noisy_e

    noisy_m = D - noisy_e - noisy_a

    return noisy_e, noisy_a, noisy_m




@dataclass
class DyadicGRRResult:
    edges: list[tuple[int, int]]
    n: int
    epsilon_total: float  
    epsilon0: float
    epsilon_prime: float
    calibration: CalibrationResult
    noisy_census_used: tuple[int, int, int]
    true_census: tuple[int, int, int]
    used_fallback_rr: bool


def _clean_probs(probs: np.ndarray) -> np.ndarray:

    probs = np.clip(probs, 0.0, None)
    total = probs.sum()
    if total <= 1e-12:
        return np.full_like(probs, 1.0 / len(probs))
    return probs / total


def _sample_row(P: np.ndarray, row: int, rng: np.random.Generator) -> int:
    probs = _clean_probs(P[row, :])
    return int(rng.choice(4, p=probs))


def _sample_distinct_null_pairs(n, occupied, k, rng, max_draws_factor=64):

    if k <= 0:
        return []
    D = n * (n - 1) // 2
    if k > D - len(occupied):
        raise ValueError("k exceeds the number of available null dyads")
 
    chosen: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    remaining = k
    draws = 0
    budget = max_draws_factor * k + 1024
 
    while remaining > 0:
        free = D - len(occupied) - len(seen)
        accept = max(free / D, 1e-9) * ((n - 1) / n)
        batch = int(min(max(1024, remaining / accept * 1.3), 1 << 22))
 
        u = rng.integers(0, n, size=batch)
        v = rng.integers(0, n, size=batch)
        lo = np.minimum(u, v)
        hi = np.maximum(u, v)
        ok = lo != hi
 
        draws += batch
        if draws > budget:
            raise RuntimeError(
                "inefficient rejection sampling: the fraction of occupied pairs is "
                "close to 1. Use the dense path for this community."
            )
 
        for a, b in zip(lo[ok].tolist(), hi[ok].tolist()):
            key = (a, b)
            if key in occupied or key in seen:
                continue
            seen.add(key)
            chosen.append(key)
            remaining -= 1
            if remaining == 0:
                break
    return chosen
 
 
def _sample_group(keys, row, rng, out):

    k = len(keys)
    if k == 0:
        return
    counts = rng.multinomial(k, _clean_probs(row))
    order = rng.permutation(k)
    ptr = 0
    for state in (STATE_01, STATE_10, STATE_11):
        c = int(counts[state])
        for i in range(ptr, ptr + c):
            out[keys[order[i]]] = state
        ptr += c
 
 
def run_dyadic_grr(
    n: int,
    edges: list[tuple[int, int]],
    epsilon0: float,
    epsilon_prime: float,
    lam: float = 0.3,
    *,
    license_file: str | None = None,
    env=None,
    seed: int | None = None,
    rng: "np.random.Generator | None" = None,
) -> DyadicGRRResult:
 
    if rng is None:
        rng = np.random.default_rng(seed)
 
    if n < 2:
        return DyadicGRRResult(
            edges=[], n=n, epsilon_total=epsilon0 + epsilon_prime,
            epsilon0=epsilon0, epsilon_prime=epsilon_prime, calibration=None,
            noisy_census_used=(0, 0, 0), true_census=(0, 0, 0),
            used_fallback_rr=False,
        )
 
    occupied = occupied_dyad_states(n, edges)
    n_dyads = n_dyads_of(n)
    true_census = census_from_occupied(n, occupied)
 
    n_e_tilde, n_a_tilde, n_m_tilde = noisy_census(true_census, epsilon0, n_dyads, rng)
 
    from mechanism.calibration import solve_calibration_gurobi
 
    calib = solve_calibration_gurobi(
        (n_e_tilde, n_a_tilde, n_m_tilde), epsilon_prime, lam=lam,
        license_file=license_file, env=env,
    )
    used_fallback = calib.status != "optimal"
    P = symmetric_rr_matrix(epsilon_prime) if used_fallback else calib.P
 
    out_states: dict[tuple[int, int], int] = {}
 
    by_state: dict[int, list] = {STATE_01: [], STATE_10: [], STATE_11: []}
    for key, x in occupied.items():
        by_state[x].append(key)
    for x, keys in by_state.items():
        _sample_group(keys, P[x, :], rng, out_states)
 
    n_e = n_dyads - len(occupied)
    if n_e > 0:
        counts = rng.multinomial(n_e, _clean_probs(P[STATE_00, :]))
        k01, k10, k11 = int(counts[STATE_01]), int(counts[STATE_10]), int(counts[STATE_11])
        k = k01 + k10 + k11
        if k > 0:
            picked = _sample_distinct_null_pairs(n, occupied, k, rng)
            for key in picked[:k01]:
                out_states[key] = STATE_01
            for key in picked[k01:k01 + k10]:
                out_states[key] = STATE_10
            for key in picked[k01 + k10:]:
                out_states[key] = STATE_11
 
    return DyadicGRRResult(
        edges=states_to_edges_sparse(out_states),
        n=n,
        epsilon_total=epsilon0 + epsilon_prime,
        epsilon0=epsilon0,
        epsilon_prime=epsilon_prime,
        calibration=calib,
        noisy_census_used=(n_e_tilde, n_a_tilde, n_m_tilde),
        true_census=true_census.as_tuple(),
        used_fallback_rr=used_fallback,
    )
