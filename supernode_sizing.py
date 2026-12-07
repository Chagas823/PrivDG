from __future__ import annotations

import math
from typing import Dict, Tuple

import networkx as nx
import numpy as np

from community.community import _geometric_noise
from post_process_geometric_nois.degree_post_process import post_process_directed_degrees


def noisy_degrees_with_total(
    G_orig: nx.DiGraph,
    epsilon5: float,
    verbose: bool = True,
) -> Tuple[Dict, Dict, int]:
    if not np.isfinite(epsilon5) or epsilon5 <= 0:
        raise ValueError("epsilon5 deve ser finito e positivo")

    nodes = list(G_orig.nodes())
    n = len(nodes)
    eps = epsilon5 / 2.0

    raw_out = np.array([G_orig.out_degree(v) for v in nodes], dtype=float)
    raw_out += _geometric_noise(1.0 / eps, size=n)

    raw_in = np.array([G_orig.in_degree(v) for v in nodes], dtype=float)
    raw_in += _geometric_noise(1.0 / eps, size=n)

    post_out, post_in, m_hat, info = post_process_directed_degrees(
        raw_out, raw_in, return_info=True
    )

    assert int(np.sum(post_in)) == m_hat
    assert np.all(post_out >= 0) and np.all(post_in >= 0)
    assert np.all(post_out <= max(0, n-1))
    assert np.all(post_in <= max(0, n-1))
    if n >= 2:
        assert np.all(post_out + post_in >= 1)

    out_target = {v: int(x) for v, x in zip(nodes, post_out)}
    in_target = {v: int(y) for v, y in zip(nodes, post_in)}

    if verbose:
        print(
            "[degree PGD Brito] "
            f"n={n}, S={m_hat}, "
            f"S_ruidoso={info['raw_S']}, "
            f"isolados_corrigidos={info['isolated_repaired']}, "
            f"L2^2={info['squared_error']:.3f}"
        )

    return out_target, in_target, m_hat


def supernode_count_directed(m_hat: float) -> int:
    m_hat = max(1.0, float(m_hat))
    n_s = math.ceil((1.0 + math.sqrt(1.0 + 4.0 * m_hat)) / 2.0)
    return max(2, n_s)


def nodes_per_supernode(n: int, n_s: int) -> int:
    n_s = max(1, min(n_s, n))
    return max(1, math.ceil(n / n_s))


def derive_N(
    G_orig: nx.DiGraph,
    epsilon5: float,
    verbose: bool = True,
) -> Tuple[Dict, Dict, int, int, int]:
    out_target, in_target, m_hat = noisy_degrees_with_total(
        G_orig,
        epsilon5,
        verbose=verbose,
    )

    n = G_orig.number_of_nodes()
    n_s = supernode_count_directed(m_hat)
    N = nodes_per_supernode(n, n_s)

    return out_target, in_target, N, n_s, m_hat
