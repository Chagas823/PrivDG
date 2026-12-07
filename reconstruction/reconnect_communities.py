from imports import *
from tqdm import tqdm
from bisect import bisect_right
from community.community import _geometric_noise
from post_process_geometric_nois.post_process import min_l2_norm


def extract_inter_community_counts(
    G: nx.DiGraph,
    partition: List[List],
    epsilon4: float,
) -> Dict[Tuple[int, int], float]:

    node_to_cid: Dict = {}
    for cid, nodes in enumerate(partition):
        for node in nodes:
            node_to_cid[node] = cid

    K = len(partition)

    true_counts: Dict[Tuple[int, int], float] = defaultdict(float)
    for u, v in G.edges():
        cu = node_to_cid[u]
        cv = node_to_cid[v]
        if cu != cv:
            true_counts[(cu, cv)] += 1.0

    pairs = [(i, j) for i in range(K) for j in range(K) if i != j]

    vals = np.array([true_counts.get(p, 0.0) for p in pairs], dtype=float)
    vals = vals + _geometric_noise(1.0 / epsilon4, size=len(vals))
    #vals = _redistribute_negatives(vals)
    vals = min_l2_norm(vals, number_of_steps=500, min_value=0)
    noisy_counts = {p: float(v) for p, v in zip(pairs, vals)}
    return noisy_counts




def _node_current_degrees(private_subgraphs: Dict[int, nx.DiGraph]) -> Tuple[Dict, Dict]:

    out_deg: Dict = {}
    in_deg: Dict = {}

    for Gc in private_subgraphs.values():
        for node in Gc.nodes():
            out_deg[node] = Gc.out_degree(node)
            in_deg[node] = Gc.in_degree(node)

    return out_deg, in_deg


def _compute_deficits(
    out_target: Dict,
    in_target: Dict,
    out_current: Dict,
    in_current: Dict,
) -> Tuple[Dict, Dict]:

    out_deficit: Dict = {}
    in_deficit: Dict = {}

    for node, target in out_target.items():
        current = out_current.get(node, 0)
        out_deficit[node] = max(0, target - current)

    for node, target in in_target.items():
        current = in_current.get(node, 0)
        in_deficit[node] = max(0, target - current)

    return out_deficit, in_deficit


def _havel_hakimi_bipartite_pair(
    src_nodes: List,
    dst_nodes: List,
    target: int,
    out_deficit: Dict,
    in_deficit: Dict,
    existing_edges: set,
    pair_existing_edges=None,
) -> List[Tuple]:

    if target <= 0 or not src_nodes or not dst_nodes:
        return []

    target = min(target, len(src_nodes) * len(dst_nodes))

    src_pool = sorted(src_nodes, key=lambda u: out_deficit.get(u, 0), reverse=True)
    dst_pool = sorted(dst_nodes, key=lambda v: in_deficit.get(v, 0), reverse=True)

    local_out_deficit = {u: out_deficit.get(u, 0) for u in src_nodes}
    local_in_deficit = {v: in_deficit.get(v, 0) for v in dst_nodes}
    new_edges: List[Tuple] = []
    used_pairs = set()

    def demote_after_decrement(pool, index, deficits):

        node = pool[index]
        value = deficits[node]
        end = len(pool) - 1
        while index < end and deficits[pool[index + 1]] > value:
            pool[index] = pool[index + 1]
            index += 1
        pool[index] = node

    while len(new_edges) < target:
        # src_pool permanece ordenado e atualizado a cada alteracao.
        u = src_pool[0]
        if local_out_deficit[u] <= 0:
            break

        # dst_pool tambem permanece ordenado.
        v = None
        v_index = -1
        for index, cand in enumerate(dst_pool):
            if local_in_deficit[cand] <= 0:
                break
            pair = (u, cand)
            if pair in existing_edges or pair in used_pairs:
                continue
            v = cand
            v_index = index
            break

        if v is None:
            local_out_deficit[u] = 0
            demote_after_decrement(src_pool, 0, local_out_deficit)
            continue

        new_edges.append((u, v))
        used_pairs.add((u, v))
        local_out_deficit[u] -= 1
        local_in_deficit[v] -= 1
        demote_after_decrement(src_pool, 0, local_out_deficit)
        demote_after_decrement(dst_pool, v_index, local_in_deficit)

    remaining = target - len(new_edges)
    if remaining > 0:
        if pair_existing_edges is None:
            all_pairs = [
                (u, v) for u in src_nodes for v in dst_nodes
                if (u, v) not in existing_edges and (u, v) not in used_pairs
            ]
            if all_pairs:
                n_fill = min(remaining, len(all_pairs))
                new_edges.extend(random.sample(all_pairs, n_fill))
        else:
            n_dst = len(dst_nodes)
            src_idx = {u: i for i, u in enumerate(src_nodes)}
            dst_idx = {v: j for j, v in enumerate(dst_nodes)}
            blocked = {
                src_idx[u] * n_dst + dst_idx[v]
                for u, v in pair_existing_edges
            }
            blocked.update(
                src_idx[u] * n_dst + dst_idx[v]
                for u, v in used_pairs
            )
            available = len(src_nodes) * n_dst - len(blocked)
            if available > 0:
                n_fill = min(remaining, available)
                ranks = random.sample(range(available), n_fill)
                shifted_blocked = [base - i for i, base in enumerate(sorted(blocked))]
                for rank in ranks:
                    index = rank + bisect_right(shifted_blocked, rank)
                    new_edges.append((src_nodes[index // n_dst], dst_nodes[index % n_dst]))

    return new_edges


def reconnect_communities_havel_hakimi(
    private_subgraphs: Dict[int, nx.DiGraph],
    partition: List[List],
    noisy_counts: Dict[Tuple[int, int], float],
    out_target: Dict,
    in_target: Dict,
    verbose: bool = True,
) -> nx.DiGraph:
    G_synth = nx.DiGraph()
    for cid, Gc in private_subgraphs.items():
        G_synth.add_nodes_from(Gc.nodes())
        G_synth.add_edges_from(Gc.edges())

    out_current, in_current = _node_current_degrees(private_subgraphs)
    out_deficit, in_deficit = _compute_deficits(
        out_target, in_target, out_current, in_current
    )

    existing_edges = set(G_synth.edges())
    K = len(partition)

    node_lists = [list(nodes) for nodes in partition]
    flat_nodes = [u for group in node_lists for u in group]

    pair_existing = None
    if len(flat_nodes) == len(set(flat_nodes)):
        node_to_comm = {u: i for i, group in enumerate(node_lists) for u in group}
        pair_existing = {}
        for u, v in existing_edges:
            ci = node_to_comm.get(u)
            cj = node_to_comm.get(v)
            if ci is not None and cj is not None and ci != cj:
                pair_existing.setdefault((ci, cj), set()).add((u, v))

    for i in range(K):
        src_nodes = node_lists[i]
        for j in range(K):
            if i == j:
                continue

            target = int(round(noisy_counts.get((i, j), 0.0)))
            if target <= 0:
                # O helper original ja retornaria [] sem sortear valores.
                continue
            dst_nodes = node_lists[j]
            new_edges = _havel_hakimi_bipartite_pair(
                src_nodes, dst_nodes, target,
                out_deficit, in_deficit, existing_edges,
                pair_existing_edges=(
                    None if pair_existing is None
                    else pair_existing.get((i, j), ())
                ),
            )

            for u, v in new_edges:
                G_synth.add_edge(u, v)
                existing_edges.add((u, v))
                out_deficit[u] = max(0, out_deficit.get(u, 0) - 1)
                in_deficit[v] = max(0, in_deficit.get(v, 0) - 1)

    return G_synth


def _sample_inter_edges(
    src_nodes: List,
    dst_nodes: List,
    target: int,
) -> List[Tuple]:

    Na, Nb = len(src_nodes), len(dst_nodes)
    target = max(0, min(target, Na * Nb))

    if target == 0:
        return []

    all_pairs = [(u, v) for u in src_nodes for v in dst_nodes]
    return random.sample(all_pairs, target)


def _allocate_stubs(total: int, weights: List[float]) -> List[int]:

    K = len(weights)
    if total == 0 or K == 0:
        return [0] * K

    total_w = sum(weights)
    if total_w == 0:
        base, rem = divmod(total, K)
        result = [base] * K
        for i in range(rem):
            result[i] += 1
        return result

    quotas  = [total * w / total_w for w in weights]
    floors  = [int(q) for q in quotas]
    resids  = [q - f for q, f in zip(quotas, floors)]
    remainder = total - sum(floors)
    order   = sorted(range(K), key=lambda i: resids[i], reverse=True)
    for i in order[:remainder]:
        floors[i] += 1

    return floors



def _rewire_isolated_nodes2(G: nx.DiGraph) -> nx.DiGraph:

    Gc = G.copy()
    nodes = list(Gc.nodes())

    if len(nodes) < 2:
        return Gc

    isolated = [
        v for v in nodes
        if Gc.in_degree(v) == 0
        and Gc.out_degree(v) == 0
    ]

    if not isolated:
        return Gc

    for v in tqdm(
        isolated,
        desc="reconectando nós isolados"
    ):

        # Pode ter deixado de ser isolado por causa
        # de uma aresta adicionada anteriormente.
        if (
            Gc.in_degree(v) != 0
            or Gc.out_degree(v) != 0
        ):
            continue

        if np.random.rand() < 0.5:

            # Queremos:
            #
            # in(v)  = 0
            # out(v) = 1

            candidates = [
                u for u in nodes
                if u != v
            ]

            u = random.choice(candidates)

            Gc.add_edge(v, u)

        else:

            # Queremos:
            #
            # in(v)  = 1
            # out(v) = 0

            candidates = [
                u for u in nodes
                if u != v
            ]

            u = random.choice(candidates)

            Gc.add_edge(u, v)

    return Gc

def _rewire_isolated_nodes(G: nx.DiGraph) -> nx.DiGraph:

    Gc    = G.copy()
    nodes = list(Gc.nodes())
    n     = len(nodes)
    if n < 2:
        return Gc
 
    isolated = [v for v in nodes if Gc.degree(v) == 0]
 
    if not isolated:
        return Gc
 
    for v in tqdm(isolated, desc="reconectando nós isolados"):
        candidates_out = [u for u in nodes if u != v]
        u_out = random.choice(candidates_out)
        Gc.add_edge(v, u_out)
 
        candidates_in = [u for u in nodes if u != v and u != u_out]
        if candidates_in:
            u_in = random.choice(candidates_in)
            Gc.add_edge(u_in, v)
 
    return Gc
