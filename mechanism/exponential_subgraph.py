from imports import *
from mechanism.mechanism import run_dyadic_grr
from mechanism.calibration import symmetric_rr_matrix
from mechanism.dyads import dense_dyad_states, states_to_edges
from itertools import combinations




def _apply_symmetric_rr(n_local: int, local_edges: list, epsilon_total: float) -> list:
    p = 1.0 / (1.0 + math.exp(epsilon_total))
    rng = np.random.default_rng()

    edge_set = set(local_edges)
    pairs = list(combinations(range(n_local), 2))
    m = len(pairs)

    bit_uv = np.fromiter(((1 if (u, v) in edge_set else 0) for u, v in pairs), dtype=np.uint8, count=m)
    bit_vu = np.fromiter(((1 if (v, u) in edge_set else 0) for u, v in pairs), dtype=np.uint8, count=m)

    flip_uv = rng.random(m) < p
    flip_vu = rng.random(m) < p

    new_uv = bit_uv ^ flip_uv
    new_vu = bit_vu ^ flip_vu

    out_edges = []
    for (u, v), a, b in zip(pairs, new_uv, new_vu):
        if a: out_edges.append((u, v))
        if b: out_edges.append((v, u))
    return out_edges


def apply_laura_level(
    G: nx.DiGraph,
    partition,
    epsilon_total: float,
    epsilon0_fraction: float = 0.1,
    lam: float = 0.3,
    license_file: str | None = None,
    use_rr_baseline: bool = False,
):
    private_subgraphs = {}
    community_info    = []

    epsilon0      = epsilon_total * epsilon0_fraction
    epsilon_prime = epsilon_total - epsilon0

    env = None
    if not use_rr_baseline:
        import gurobipy as gp
        env = gp.Env(empty=True)
        if license_file is not None:
            env.readParams(license_file)
        env.start()

    try:
        for cid, nodes in enumerate(partition):
            nodes = list(set(nodes))
            Gc    = G.subgraph(nodes).copy()

            local_nodes = list(Gc.nodes())
            idx_of      = {node: i for i, node in enumerate(local_nodes)}
            n_local     = len(local_nodes)

            local_edges = [(idx_of[u], idx_of[v]) for u, v in Gc.edges()]

            if use_rr_baseline:
                back_local_edges = _apply_symmetric_rr(n_local, local_edges, epsilon_total)
                used_fallback = False
                true_census = None
                noisy_census_used = None
            else:
                result = run_dyadic_grr(
                    n_local,
                    local_edges,
                    epsilon0=epsilon0,
                    epsilon_prime=epsilon_prime,
                    lam=lam,
                    env=env,
                )
                back_local_edges = result.edges
                used_fallback = result.used_fallback_rr
                true_census = result.true_census
                noisy_census_used = result.noisy_census_used

            back_edges = [
                (local_nodes[u], local_nodes[v]) for u, v in back_local_edges
            ]

            Gc_priv = nx.DiGraph()
            Gc_priv.add_nodes_from(local_nodes)
            Gc_priv.add_edges_from(back_edges)

            private_subgraphs[cid] = Gc_priv
            community_info.append({
                "cid":               cid,
                "n_nodes":           Gc.number_of_nodes(),
                "n_edges":           Gc.number_of_edges(),
                "epsilon0":          epsilon0 if not use_rr_baseline else None,
                "epsilon_prime":     epsilon_prime if not use_rr_baseline else None,
                "epsilon_total":     epsilon_total,
                "mechanism":         "rr_symmetric" if use_rr_baseline else "dyadic_grr",
                "used_fallback_rr":  used_fallback,
                "true_census":       true_census,
                "noisy_census_used": noisy_census_used,
                "skipped":           False,
            })
    finally:
        if env is not None:
            env.close()

    return private_subgraphs, community_info
