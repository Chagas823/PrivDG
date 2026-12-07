from __future__ import annotations

import glob
import os
import re
import warnings
from dataclasses import asdict, dataclass, fields

import igraph as ig
import numpy as np
import pandas as pd


ORIGINAL_GRAPH_PATH = "data/bitcoin_alpha.txt"
SYNTH_GRAPH_DIR = "results/generated_graphs/bitcoin"
SYNTH_GRAPH_GLOB = "G_synth_eps_*_run_*.txt"
OUTPUT_CSV = "results/privdg_metrics_bitcoin_extend.csv"
TOP_K = 50

ORIGINAL_NODE_IDS_PATH = None

BETWEENNESS_SOURCES = None

CLOSENESS_SAMPLE_NODES = None
RANDOM_SEED = 42


def _read_edges(path: str) -> tuple[list[tuple[int, int]], set[int]]:
    edges, nodes = [], set()
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("%"):
                continue
            parts = line.replace(",", " ").split()
            if len(parts) < 2:
                raise ValueError(f"{path}:{line_no}: expected two vertex IDs")
            try:
                u, v = int(parts[0]), int(parts[1])
            except ValueError as exc:
                raise ValueError(f"{path}:{line_no}: noninteger vertex ID") from exc
            edges.append((u, v))
            nodes.update((u, v))
    return edges, nodes


def load_edgelist_igraph(
    path: str, original_ids: list[int] | None = None
) -> ig.Graph:
    edge_rows, observed_ids = _read_edges(path)
    if original_ids is None:
        if ORIGINAL_NODE_IDS_PATH is not None:
            with open(ORIGINAL_NODE_IDS_PATH, "r", encoding="utf-8") as f:
                observed_ids.update(int(line.strip()) for line in f if line.strip())
        ids = sorted(observed_ids)
    else:
        ids = list(original_ids)
        unknown = observed_ids.difference(ids)
        if unknown:
            raise ValueError(
                f"{path}: synthetic graph contains {len(unknown)} vertex IDs "
                f"not present in the original graph, e.g. {sorted(unknown)[:5]}. "
                "Node-level comparisons require matching original IDs."
            )

    if not ids:
        raise ValueError(f"{path}: no vertices found")
    index = {v: i for i, v in enumerate(ids)}

    original_len = len(edge_rows)
    unique_edges = set((u, v) for u, v in edge_rows if u != v)
    if len(unique_edges) != original_len:
        warnings.warn(
            f"{path}: ignored {original_len - len(unique_edges)} "
            "self-loops/duplicate directed edges"
        )
    graph = ig.Graph(
        n=len(ids),
        edges=[(index[u], index[v]) for u, v in sorted(unique_edges)],
        directed=True,
    )
    graph.vs["orig_id"] = ids
    return graph


def find_synth_graph_files(synth_dir: str, pattern: str) -> list[dict]:
    rx = re.compile(r"G_synth_eps_([0-9]+(?:\.[0-9]+)?)_run_(\d+)\.txt$")
    result = []
    for path in sorted(glob.glob(os.path.join(synth_dir, pattern))):
        match = rx.search(os.path.basename(path))
        if match:
            result.append({
                "path": path,
                "epsilon": float(match.group(1)),
                "run": int(match.group(2)),
            })
    return sorted(result, key=lambda r: (r["epsilon"], r["run"]))


def relative_error(original: float, published: float) -> float:
    return abs(published - original) / original if original != 0 else float("nan")


def _degree_histogram(degrees: np.ndarray, n: int) -> np.ndarray:
    hist = np.bincount(degrees.astype(int), minlength=n)[:n].astype(float)
    return hist / hist.sum() if hist.sum() else np.full(n, 1.0 / n)


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    from scipy.spatial.distance import jensenshannon
    return float(jensenshannon(p, q, base=2) ** 2)


def degree_js_full(g_true: ig.Graph, g_out: ig.Graph, mode: str) -> float:
    n = max(g_true.vcount(), g_out.vcount())
    p = _degree_histogram(np.asarray(g_true.degree(mode=mode)), n)
    q = _degree_histogram(np.asarray(g_out.degree(mode=mode)), n)
    return js_divergence(p, q)


def degree_js_topk(g_true: ig.Graph, g_out: ig.Graph, mode: str, k: int) -> float:
    p = np.sort(np.asarray(g_true.degree(mode=mode), dtype=float))[::-1][:k]
    q = np.sort(np.asarray(g_out.degree(mode=mode), dtype=float))[::-1][:k]
    p = np.pad(p, (0, k - len(p)))
    q = np.pad(q, (0, k - len(q)))
    p = p / p.sum() if p.sum() else np.full(k, 1.0 / k)
    q = q / q.sum() if q.sum() else np.full(k, 1.0 / k)
    return js_divergence(p, q)


def topk_pagerank_mse(pr_true: np.ndarray, pr_out: np.ndarray, k: int) -> float:
    p = np.sort(pr_true)[::-1][:k]
    q = np.sort(pr_out)[::-1][:k]
    p = np.pad(p, (0, k - len(p)))
    q = np.pad(q, (0, k - len(q)))
    return float(np.mean((p - q) ** 2))


def structural_statistics(g: ig.Graph) -> dict:
    edges = set(g.get_edgelist())
    n_mutual = sum(1 for u, v in edges if u < v and (v, u) in edges)
    m = len(edges)
    return {
        "edges": edges,
        "mutual": n_mutual,
        "reciprocity": 2.0 * n_mutual / m if m else float("nan"),
    }


def structural_comparison(s_true: dict, s_out: dict) -> dict:
    original_edges = s_true["edges"]
    published_edges = s_out["edges"]
    retained_edges = len(original_edges & published_edges)
    reciprocal_true = s_true["mutual"]
    reciprocal_out = s_out["mutual"]

    retained_mutual = sum(
        1 for u, v in original_edges
        if u < v
        and (v, u) in original_edges
        and (u, v) in published_edges
        and (v, u) in published_edges
    )

    return {
        "mutual_pairs_true": reciprocal_true,
        "mutual_pairs_out": reciprocal_out,
        "relative_error_mutual_pairs": relative_error(reciprocal_true, reciprocal_out),
        "absolute_error_mutual_pairs": abs(reciprocal_out - reciprocal_true),
        "reciprocity_true": s_true["reciprocity"],
        "reciprocity_out": s_out["reciprocity"],
        "absolute_error_reciprocity": abs(s_out["reciprocity"] - s_true["reciprocity"]),
        "relative_error_reciprocity": relative_error(
            s_true["reciprocity"], s_out["reciprocity"]
        ),
        "retained_edges": retained_edges,
        "edge_retention_rate": retained_edges / len(original_edges)
        if original_edges else float("nan"),
        "edge_precision": retained_edges / len(published_edges)
        if published_edges else float("nan"),
        "retained_mutual_pairs": retained_mutual,
        "mutual_pair_retention_rate": retained_mutual / reciprocal_true
        if reciprocal_true else float("nan"),
    }


def _safe_values(values: np.ndarray) -> np.ndarray:
    return np.nan_to_num(
        np.asarray(values, dtype=float), nan=0.0, posinf=0.0, neginf=0.0
    )


def _mse(original: np.ndarray, published: np.ndarray) -> float:
    if original.shape != published.shape:
        raise ValueError("Centrality arrays do not refer to the same nodes")
    finite = np.isfinite(original) & np.isfinite(published)
    if not np.all(finite):
        return float("nan")
    return float(np.mean((original - published) ** 2))


def _eigenvector_values(g: ig.Graph) -> np.ndarray:
    try:
        vals = np.asarray(
            g.eigenvector_centrality(directed=True, scale=True, weights=None),
            dtype=float,
        )
    except (ValueError, RuntimeError) as exc:
        warnings.warn(f"Eigenvector centrality unavailable: {exc}")
        return np.full(g.vcount(), np.nan)
    if not np.all(np.isfinite(vals)):
        return np.full(g.vcount(), np.nan)
    # Scaled so that the maximum is 1 (scale=True), as in the script used for
    # Figure 11b (privdg_centrality.py); no further normalization.
    return vals


def _betweenness_values(g: ig.Graph, source_ids: np.ndarray | None) -> np.ndarray:
    n = g.vcount()
    if n < 3:
        return np.zeros(n)
    if source_ids is None:
        values = np.asarray(g.betweenness(directed=True), dtype=float)
        return values / ((n - 1) * (n - 2))

    import networkx as nx
    nxg = nx.DiGraph()
    nxg.add_nodes_from(range(n))
    nxg.add_edges_from(g.get_edgelist())
    result = nx.betweenness_centrality(
        nxg, k=len(source_ids), normalized=True, weight=None, seed=RANDOM_SEED
    )
    return np.asarray([result[v] for v in range(n)], dtype=float)


def _sample_ids(n: int, size: int | None, seed: int) -> np.ndarray | None:
    if size is None or size >= n:
        return None
    if size <= 0:
        raise ValueError("Sample sizes must be positive or None")
    return np.sort(np.random.default_rng(seed).choice(n, size=size, replace=False))


def node_centralities(
    g: ig.Graph,
    betweenness_sources: np.ndarray | None,
    closeness_nodes: np.ndarray | None,
) -> dict[str, np.ndarray]:
    v = list(range(g.vcount())) if closeness_nodes is None else closeness_nodes.tolist()
    return {
        "degree_in": np.asarray(g.degree(mode="in"), dtype=float),
        "degree_out": np.asarray(g.degree(mode="out"), dtype=float),
        "degree_total": np.asarray(g.degree(mode="all"), dtype=float),
        "closeness_in": _safe_values(g.closeness(vertices=v, mode="in", normalized=True)),
        "closeness_out": _safe_values(g.closeness(vertices=v, mode="out", normalized=True)),
        "betweenness": _betweenness_values(g, betweenness_sources),
        "eigenvector": _eigenvector_values(g),
        "pagerank": np.asarray(g.pagerank(directed=True, weights=None), dtype=float),
    }


@dataclass
class RunResult:
    epsilon: float
    run: int
    n_true: int
    n_out: int
    m_true: int
    m_out: int
    relative_error_edges: float
    relative_error_density: float
    js_indegree_full: float
    js_outdegree_full: float
    js_indegree_topk: float
    js_outdegree_topk: float
    pagerank_topk_mse: float
    mutual_pairs_true: int
    mutual_pairs_out: int
    relative_error_mutual_pairs: float
    absolute_error_mutual_pairs: int
    reciprocity_true: float
    reciprocity_out: float
    absolute_error_reciprocity: float
    relative_error_reciprocity: float
    retained_edges: int
    edge_retention_rate: float
    edge_precision: float
    retained_mutual_pairs: int
    mutual_pair_retention_rate: float
    degree_in_node_mse: float
    degree_out_node_mse: float
    degree_total_node_mse: float
    closeness_in_node_mse: float
    closeness_out_node_mse: float
    betweenness_node_mse: float
    eigenvector_node_mse: float
    pagerank_node_mse: float


def evaluate_run(
    g_true: ig.Graph,
    g_out: ig.Graph,
    epsilon: float,
    run: int,
    k: int,
    true_structure: dict,
    true_centralities: dict[str, np.ndarray],
    betweenness_sources: np.ndarray | None,
    closeness_nodes: np.ndarray | None,
) -> RunResult:
    if g_true.vs["orig_id"] != g_out.vs["orig_id"]:
        raise ValueError("Vertex identities/order differ between original and synthetic graphs")

    out_structure = structural_statistics(g_out)
    new_structural = structural_comparison(true_structure, out_structure)
    out_centralities = node_centralities(g_out, betweenness_sources, closeness_nodes)

    q_true = g_true.vcount() * (g_true.vcount() - 1)
    q_out = g_out.vcount() * (g_out.vcount() - 1)
    density_true = g_true.ecount() / q_true if q_true else float("nan")
    density_out = g_out.ecount() / q_out if q_out else float("nan")

    metrics = {
        "epsilon": epsilon,
        "run": run,
        "n_true": g_true.vcount(),
        "n_out": g_out.vcount(),
        "m_true": g_true.ecount(),
        "m_out": g_out.ecount(),
        "relative_error_edges": relative_error(g_true.ecount(), g_out.ecount()),
        "relative_error_density": relative_error(density_true, density_out),
        "js_indegree_full": degree_js_full(g_true, g_out, "in"),
        "js_outdegree_full": degree_js_full(g_true, g_out, "out"),
        "js_indegree_topk": degree_js_topk(g_true, g_out, "in", k),
        "js_outdegree_topk": degree_js_topk(g_true, g_out, "out", k),
        "pagerank_topk_mse": topk_pagerank_mse(
            true_centralities["pagerank"], out_centralities["pagerank"], k
        ),
        **new_structural,
    }
    for name, original in true_centralities.items():
        metrics[f"{name}_node_mse"] = _mse(original, out_centralities[name])
    return RunResult(**metrics)


def main() -> None:
    g_true = load_edgelist_igraph(ORIGINAL_GRAPH_PATH)
    original_ids = list(g_true.vs["orig_id"])
    synth_files = find_synth_graph_files(SYNTH_GRAPH_DIR, SYNTH_GRAPH_GLOB)
    if not synth_files:
        print("No synthetic files found; check SYNTH_GRAPH_DIR and SYNTH_GRAPH_GLOB.")
        return

    source_ids = _sample_ids(g_true.vcount(), BETWEENNESS_SOURCES, RANDOM_SEED)
    close_ids = _sample_ids(g_true.vcount(), CLOSENESS_SAMPLE_NODES, RANDOM_SEED)
    print(f"Original graph: n={g_true.vcount()}, m={g_true.ecount()}")
    print(f"Betweenness sources: {'all' if source_ids is None else len(source_ids)}")
    print(f"Closeness nodes: {'all' if close_ids is None else len(close_ids)}")

    original_struct = structural_statistics(g_true)
    original_centr = node_centralities(g_true, source_ids, close_ids)
    results: list[RunResult] = []

    for item in synth_files:
        g_out = load_edgelist_igraph(item["path"], original_ids=original_ids)
        result = evaluate_run(
            g_true, g_out, item["epsilon"], item["run"], TOP_K,
            original_struct, original_centr, source_ids, close_ids,
        )
        results.append(result)
        print(
            f"eps={result.epsilon:<5g} run={result.run:<3} "
            f"m={result.m_out:<8} "
            f"RE_edges={result.relative_error_edges:.4f} "
            f"RE_mutual={result.relative_error_mutual_pairs:.4f} "
            f"R={result.reciprocity_out:.4f} "
            f"retained={result.edge_retention_rate:.4f} "
            f"degree_in_MSE={result.degree_in_node_mse:.3e} "
            f"between_MSE={result.betweenness_node_mse:.3e}"
        )

    df = pd.DataFrame([asdict(r) for r in results])
    os.makedirs(os.path.dirname(OUTPUT_CSV) or ".", exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)

    excluded = {"epsilon", "run", "n_true", "n_out", "m_true", "m_out"}
    agg_cols = [f.name for f in fields(RunResult) if f.name not in excluded]
    summary = df.groupby("epsilon")[agg_cols].agg(["mean", "std"])
    summary.columns = [f"{name}_{stat}" for name, stat in summary.columns]
    summary = summary.reset_index()
    n_runs = df.groupby("epsilon").size().rename("n_runs")
    summary = summary.merge(n_runs, on="epsilon")
    ordered_cols = ["epsilon", "n_runs"] + [
        f"{name}_{stat}" for name in agg_cols for stat in ("mean", "std")
    ]
    summary = summary[ordered_cols]
    summary_path = os.path.splitext(OUTPUT_CSV)[0] + "_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"\nPer-run results: {OUTPUT_CSV}")
    print(f"Mean/std summary: {summary_path}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()