from imports import *
from community.community import *
from community.community_adjustment import *
from mechanism.exponential_subgraph import apply_laura_level
from reconstruction.reconnect_communities import (
    extract_inter_community_counts,
    reconnect_communities_havel_hakimi,
    _rewire_isolated_nodes,
    _rewire_isolated_nodes2
)
from reconstruction.degree_correction import compute_noisy_degrees, degree_correction_coin_uniform_nodes
from supernode_sizing import derive_N


DEFAULT_FRACTIONS = (0.25, 0.25, 0.50)


def split_three_phase_budget(epsilon: float, *, fractions=DEFAULT_FRACTIONS):
    if len(fractions) != 3 or any(f <= 0 for f in fractions) or abs(sum(fractions) - 1.0) > 1e-10:
        raise ValueError(f"fractions deve ter 3 valores positivos que somam 1: {fractions}")
    epsilon_comm = epsilon * fractions[0]
    epsilon_intra = epsilon * fractions[1]
    epsilon_recon = epsilon * fractions[2]

    internal = {
        "epsilon1": epsilon_comm / 2.0,
        "epsilon2": epsilon_comm / 2.0,
        "epsilon3": epsilon_intra,
        "epsilon4": epsilon_recon / 2.0,
        "epsilon5": epsilon_recon / 2.0
    }

    macro = {
        "epsilon_comm": epsilon_comm,
        "epsilon_intra": epsilon_intra,
        "epsilon_recon": epsilon_recon
    }
    return macro, internal

def privDG(
    G: nx.DiGraph,
    epsilon: float,
    verbose,
    apply_degree_correction: bool = False,
    use_rr_baseline: bool = False,
    epsilon0_fraction: float = 0.1,
    fractions=DEFAULT_FRACTIONS
):
    def log(s):
        if verbose:
            print(s)

    log(f"number of nodes: {G.number_of_nodes()}")

    log(f"number of edges: {G.number_of_edges()}")

    macro, internal = split_three_phase_budget(epsilon, fractions=fractions)

    epsilon_comm = macro["epsilon_comm"]
    epsilon_intra = macro["epsilon_intra"]
    epsilon_recon = macro["epsilon_recon"]

    epsilon1 = internal["epsilon1"]
    epsilon2 = internal["epsilon2"]
    epsilon3 = internal["epsilon3"]
    epsilon4 = internal["epsilon4"]
    epsilon5 = internal["epsilon5"]

    mechanism_name = "RR" if use_rr_baseline else "LAURA"
    log(
        f"Budget in 3 phases: "
        f"communities={epsilon_comm:.4f}, "
        f"{mechanism_name}={epsilon_intra:.4f}, "
        f"reconstruction={epsilon_recon:.4f}"
    )



    log("1) Phase 1: Private Community Division")

    out_target, in_target, N, n_s, m_hat =derive_N(G_orig=G, epsilon5=epsilon5 )
    log(f"N={N}")



    node_to_comm = community_initialization_directed(G, N, epsilon1)
    node_to_comm = community_adjustment_directed(G, node_to_comm, epsilon2)

    partition = comm_dict_to_lists(node_to_comm)
    log(f"number of communities: {len(partition)}")

    log(f"2) Phase 2: Private Intra-Community Graph Synthesis ({mechanism_name})")

    private_subgraphs, community_info = apply_laura_level(
        G,
        partition,
        epsilon_total=epsilon3,
        use_rr_baseline=use_rr_baseline,
        epsilon0_fraction = epsilon0_fraction
    )


    log("3) Phase 3: Private Reconstruction and Structural Adjustment (Havel-Hakimi)")


    noisy_counts = extract_inter_community_counts(G, partition, epsilon4)
    log("3) Havel-Hakimi")
    G_synth = reconnect_communities_havel_hakimi(
        private_subgraphs,
        partition,
        noisy_counts,
        out_target=out_target,
        in_target=in_target,
    )

    if apply_degree_correction:
        log("3b) Degree correction")
        G_synth = degree_correction_coin_uniform_nodes(
            G_synth, G, None, out_target=out_target, in_target=in_target
        )
    G_synth = _rewire_isolated_nodes2(G_synth)
    return G_synth

