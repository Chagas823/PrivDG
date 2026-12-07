from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
import igraph as ig



ORIGINAL_GRAPH_PATH = "data/bitcoin_alpha.txt"
SYNTH_GRAPH_DIR     = "results/generated_graphs/bitcoin" 
SYNTH_GRAPH_GLOB    = "G_synth_eps_*_run_*.txt"

TOP_K = 50
OUTPUT_CSV = "results/metrics_bitcoin_laura_rapido.csv"



def load_edgelist_igraph(path: str) -> ig.Graph:

    edges_raw = []
    node_set = set()

    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            u, v = int(parts[0]), int(parts[1])
            edges_raw.append((u, v))
            node_set.add(u)
            node_set.add(v)

    nodes_sorted = sorted(node_set)
    idx_of = {node: i for i, node in enumerate(nodes_sorted)}
    n = len(nodes_sorted)

    edges = [(idx_of[u], idx_of[v]) for u, v in edges_raw]

    g = ig.Graph(n=n, edges=edges, directed=True)
    g.vs["orig_id"] = nodes_sorted
    return g


def find_synth_graph_files(synth_dir: str, pattern: str) -> list[dict]:

    paths = glob.glob(os.path.join(synth_dir, pattern))
    rx = re.compile(r"G_synth_eps_([\d.]+)_run_(\d+)\.txt$")

    found = []
    for p in sorted(paths):
        m = rx.search(os.path.basename(p))
        if not m:
            continue
        eps = float(m.group(1))
        run = int(m.group(2))
        found.append({"path": p, "epsilon": eps, "run": run})

    return found



def relative_edge_error(m_true: int, m_out: int) -> float:
    """Secao 6.3.3: erro relativo no numero de arestas."""
    if m_true == 0:
        return float("nan")
    return abs(m_out - m_true) / m_true


def relative_density_error(g_true: ig.Graph, g_out: ig.Graph) -> float:

    n_true = g_true.vcount()
    n_out  = g_out.vcount()

    q_true = n_true * (n_true - 1)
    q_out  = n_out * (n_out - 1)

    dens_true = g_true.ecount() / q_true if q_true > 0 else float("nan")
    dens_out  = g_out.ecount() / q_out if q_out > 0 else float("nan")

    if dens_true == 0 or np.isnan(dens_true):
        return float("nan")
    return abs(dens_out - dens_true) / dens_true


def _degree_histogram(degrees: np.ndarray, n: int) -> np.ndarray:

    hist = np.bincount(degrees, minlength=n)[:n].astype(float)
    total = hist.sum()
    if total == 0:
        return np.full(n, 1.0 / n)
    return hist / total


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:

    try:
        from scipy.spatial.distance import jensenshannon
        return float(jensenshannon(p, q, base=2) ** 2)
    except ImportError:
        m = 0.5 * (p + q)

        def _kl(a, b):
            mask = a > 0
            return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

        return 0.5 * _kl(p, m) + 0.5 * _kl(q, m)


def degree_js_full(g_true: ig.Graph, g_out: ig.Graph, mode: str) -> float:

    n_max = max(g_true.vcount(), g_out.vcount())

    deg_true = np.array(g_true.degree(mode=mode), dtype=int)
    deg_out  = np.array(g_out.degree(mode=mode), dtype=int)

    hist_true = _degree_histogram(deg_true, n_max)
    hist_out  = _degree_histogram(deg_out, n_max)

    return js_divergence(hist_true, hist_out)


def degree_js_topk(g_true: ig.Graph, g_out: ig.Graph, mode: str, k: int) -> float:

    deg_true = np.sort(np.array(g_true.degree(mode=mode), dtype=float))[::-1][:k]
    deg_out  = np.sort(np.array(g_out.degree(mode=mode), dtype=float))[::-1][:k]

    if len(deg_true) < k:
        deg_true = np.pad(deg_true, (0, k - len(deg_true)))
    if len(deg_out) < k:
        deg_out = np.pad(deg_out, (0, k - len(deg_out)))

    total_true = deg_true.sum()
    total_out  = deg_out.sum()

    p = deg_true / total_true if total_true > 0 else np.full(k, 1.0 / k)
    q = deg_out / total_out if total_out > 0 else np.full(k, 1.0 / k)

    return js_divergence(p, q)


def topk_pagerank_mse(g_true: ig.Graph, g_out: ig.Graph, k: int) -> float:

    pr_true = np.sort(np.array(g_true.pagerank(directed=True)))[::-1][:k]
    pr_out  = np.sort(np.array(g_out.pagerank(directed=True)))[::-1][:k]

    if len(pr_true) < k:
        pr_true = np.pad(pr_true, (0, k - len(pr_true)))
    if len(pr_out) < k:
        pr_out = np.pad(pr_out, (0, k - len(pr_out)))

    return float(np.mean((pr_true - pr_out) ** 2))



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


def evaluate_run(g_true: ig.Graph, g_out: ig.Graph, epsilon: float, run: int, k: int = TOP_K) -> RunResult:
    return RunResult(
        epsilon=epsilon,
        run=run,
        n_true=g_true.vcount(),
        n_out=g_out.vcount(),
        m_true=g_true.ecount(),
        m_out=g_out.ecount(),
        relative_error_edges=relative_edge_error(g_true.ecount(), g_out.ecount()),
        relative_error_density=relative_density_error(g_true, g_out),
        js_indegree_full=degree_js_full(g_true, g_out, mode="in"),
        js_outdegree_full=degree_js_full(g_true, g_out, mode="out"),
        js_indegree_topk=degree_js_topk(g_true, g_out, mode="in", k=k),
        js_outdegree_topk=degree_js_topk(g_true, g_out, mode="out", k=k),
        pagerank_topk_mse=topk_pagerank_mse(g_true, g_out, k=k),
    )



def main():
    g_true = load_edgelist_igraph(ORIGINAL_GRAPH_PATH)

    synth_files = find_synth_graph_files(SYNTH_GRAPH_DIR, SYNTH_GRAPH_GLOB)

    if not synth_files:
        print("No synthetic files found -- check SYNTH_GRAPH_DIR/SYNTH_GRAPH_GLOB.")
        return

    results: list[RunResult] = []
    for item in synth_files:
        path, eps, run = item["path"], item["epsilon"], item["run"]
        g_out = load_edgelist_igraph(path)

        res = evaluate_run(g_true, g_out, epsilon=eps, run=run)
        results.append(res)

        print(f"  eps={eps:<4} run={run:<3} "
              f"n={res.n_out:<6} m={res.m_out:<7} "
              f"RE_edges={res.relative_error_edges:.4f} "
              f"RE_dens={res.relative_error_density:.4f} "
              f"JS_in={res.js_indegree_full:.4f} "
              f"JS_out={res.js_outdegree_full:.4f} "
              f"JS_in_top{TOP_K}={res.js_indegree_topk:.4f} "
              f"JS_out_top{TOP_K}={res.js_outdegree_topk:.4f} "
              f"PR_top{TOP_K}_MSE={res.pagerank_topk_mse:.3e}")

    df = pd.DataFrame([asdict(r) for r in results])

    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nPer-run results saved to: {OUTPUT_CSV}")

    print("\n=== Mean +/- standard deviation aggregated by epsilon ===")
    agg_cols = [
        "relative_error_edges", "relative_error_density",
        "js_indegree_full", "js_outdegree_full",
        "js_indegree_topk", "js_outdegree_topk",
        "pagerank_topk_mse",
    ]

    summary = df.groupby("epsilon")[agg_cols].agg(["mean", "std"])

    summary.columns = [f"{col}_{stat}" for col, stat in summary.columns]
    summary = summary.reset_index()

    n_runs = df.groupby("epsilon").size().rename("n_runs")
    summary = summary.merge(n_runs, on="epsilon")

    ordered_cols = ["epsilon", "n_runs"]
    for c in agg_cols:
        ordered_cols += [f"{c}_mean", f"{c}_std"]
    summary = summary[ordered_cols]

    print(summary.to_string(index=False))

    summary_path = OUTPUT_CSV.replace(".csv", "_summary.csv")
    summary.to_csv(summary_path, index=False)
    print(f"\nAggregated summary (mean + std) saved to: {summary_path}")


if __name__ == "__main__":
    main()
