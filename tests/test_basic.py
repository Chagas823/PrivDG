"""Basic functionality tests for PrivDG and LAURA (run: python -m pytest -q tests).

They check the properties the privacy analysis relies on (admissibility of
the LAURA matrix, budget split, valid census) and that the full pipeline runs
end to end and keeps the node set.
"""
from __future__ import annotations

import contextlib
import io
import math
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from compute_metrics import js_divergence  # noqa: E402
from mechanism.calibration import solve_calibration_gurobi, symmetric_rr_matrix, verify_admissibility  # noqa: E402
from mechanism.dyads import Census  # noqa: E402
from mechanism.mechanism import noisy_census, run_dyadic_grr  # noqa: E402
from pipeline import privDG, split_three_phase_budget  # noqa: E402


def small_graph(n=300, seed=1):
    G = nx.gnp_random_graph(n, 0.03, seed=seed, directed=True)
    rng = np.random.default_rng(seed)
    for u, v in list(G.edges()):
        if rng.random() < 0.3:
            G.add_edge(v, u)
    return G


@pytest.mark.parametrize("census", [(4000, 300, 50), (100, 30, 5), (10, 0, 0), (0, 5, 5)])
@pytest.mark.parametrize("eps", [0.5, 1.0, 4.5])
def test_laura_lp_is_admissible_and_balanced(census, eps):
    res = solve_calibration_gurobi(census, eps, lam=0.3)
    assert res.status == "optimal"
    P = res.P
    assert np.allclose(P.sum(axis=1), 1.0, atol=1e-7)
    assert P.min() >= -1e-9
    ok, problems = verify_admissibility(P, eps)
    assert ok, problems
    n_e, n_a, n_m = census
    v = res.variables
    assert math.isclose(n_e * v["b"] + n_a * v["d"] + n_m * v["s"], n_m, abs_tol=1e-5)
    assert math.isclose(2 * n_e * v["a"] + n_a * (v["r"] + v["f"]) + 2 * n_m * v["h"], n_a, abs_tol=1e-5)


def test_randomized_response_matrix_is_admissible():
    assert verify_admissibility(symmetric_rr_matrix(1.0), 1.0)[0]


def test_noisy_census_is_valid():
    rng = np.random.default_rng(0)
    c = Census(n_empty=1000, n_asym=40, n_mutual=5)
    for _ in range(200):
        e, a, m = noisy_census(c, 0.1, c.n_dyads, rng)
        assert min(e, a, m) >= 0 and e + a + m == c.n_dyads


def test_budget_split_sums_to_epsilon():
    for eps in (1.0, 2.0, 5.0, 10.0):
        macro, internal = split_three_phase_budget(eps)
        assert math.isclose(sum(macro.values()), eps)
        assert math.isclose(sum(internal.values()), eps)
        assert math.isclose(macro["epsilon_recon"], eps / 2)


def test_dyadic_grr_output_is_a_simple_graph():
    G = small_graph(80)
    res = run_dyadic_grr(80, list(G.edges()), epsilon0=0.1, epsilon_prime=0.9, seed=3)
    assert all(u != v and 0 <= u < 80 and 0 <= v < 80 for u, v in res.edges)
    assert len(set(res.edges)) == len(res.edges)


def test_js_divergence_bounds():
    assert js_divergence(np.array([1.0, 0.0]), np.array([1.0, 0.0])) == 0.0
    assert math.isclose(js_divergence(np.array([1.0, 0.0]), np.array([0.0, 1.0])), 1.0)


def run_privdg(G, **kw):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return privDG(G=G.copy(), epsilon=2.0, verbose=False, **kw)


@pytest.mark.parametrize("variant", [
    dict(apply_degree_correction=True, use_rr_baseline=False),   # PrivDG
    dict(apply_degree_correction=True, use_rr_baseline=True),    # PrivDG+RR
    dict(apply_degree_correction=False, use_rr_baseline=False),  # PrivDG w/o degree correction
])
def test_privdg_end_to_end(variant):
    G = small_graph()
    H = run_privdg(G, **variant)
    assert set(H.nodes()) == set(G.nodes())
    assert nx.number_of_selfloops(H) == 0
    assert all(H.degree(v) > 0 for v in H.nodes())          # isolated nodes are reconnected
    assert 0 < H.number_of_edges() < 5 * G.number_of_edges()

