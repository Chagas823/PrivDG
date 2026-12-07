#!/usr/bin/env python3
"""Draw Figure 3 (a-g), Figure 9, Figure 10 and Figure 11 of the paper from
results/metrics/summary.csv, and export the plotted values as CSV tables.

    python experiments/plot_main.py
Outputs go to results/figures/.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from common import METHOD_LABELS, PAPER_DATASETS, RESULTS_DIR  # noqa: E402

PANELS = {
    "figure3a_js_in": ("js_indegree_full", "JS Divergence", "linear", PAPER_DATASETS),
    "figure3b_js_out": ("js_outdegree_full", "JS Divergence", "linear", PAPER_DATASETS),
    "figure3c_js_topk_in": ("js_indegree_topk", "JS Divergence (Top-k)", "log", PAPER_DATASETS),
    "figure3d_js_topk_out": ("js_outdegree_topk", "JS Divergence (Top-k)", "log", PAPER_DATASETS),
    "figure3e_edges": ("relative_error_edges", "Relative Error (Edges)", "log", PAPER_DATASETS),
    "figure3f_density": ("relative_error_density", "Relative Error (Density)", "linear", PAPER_DATASETS),
    "figure3g_pagerank": ("pagerank_topk_mse", "PageRank MSE (Top-k)", "linear", PAPER_DATASETS),
    # p2p-Gnutella30 has no mutual dyads, so it is omitted in Figures 9 and 10.
    "figure9_mutual_dyads": ("relative_error_mutual_pairs", "Relative Error (Mutual Dyads)", "linear",
                             ["bitcoin-alpha", "wiki-vote", "email-enron"]),
    "figure10_reciprocity": ("relative_error_reciprocity", "Relative Error (Reciprocity)", "linear",
                             ["bitcoin-alpha", "wiki-vote", "email-enron"]),
    "figure11a_betweenness": ("betweenness_node_mse", "Betweenness MSE", "linear", PAPER_DATASETS),
    "figure11b_eigenvector": ("eigenvector_node_mse", "Eigenvector MSE", "linear", PAPER_DATASETS),
}
ORDER = ["privdg", "dk-dgdp", "privdg-rr", "privdg-nodc", "privgraph"]
STYLE = {"privdg": ("o", "-"), "dk-dgdp": ("s", "--"), "privdg-rr": ("^", "-."),
         "privdg-nodc": ("v", ":"), "privgraph": ("D", "--")}


def plot_panel(df: pd.DataFrame, metric: str, ylabel: str, scale: str, datasets, out: Path) -> bool:
    col_m, col_s = f"{metric}_mean", f"{metric}_std"
    if col_m not in df or df[col_m].notna().sum() == 0:
        return False
    extra = [d for d in dict.fromkeys(df.dataset) if d not in PAPER_DATASETS]  # e.g. the synthetic graph
    datasets = [d for d in datasets if d in set(df.dataset)] + extra
    if not datasets:
        return False
    methods = [m for m in ORDER if m in set(df.method)] + sorted(set(df.method) - set(ORDER))
    fig, axes = plt.subplots(1, len(datasets), figsize=(max(6.0, 3.4 * len(datasets)), 3.0), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        sub = df[df.dataset == ds]
        for method in methods:
            s = sub[sub.method == method].sort_values("epsilon")
            if s.empty or s[col_m].isna().all():
                continue
            marker, ls = STYLE.get(method, ("x", "-"))
            ax.errorbar(range(len(s)), s[col_m], yerr=s[col_s].fillna(0), marker=marker, linestyle=ls,
                        capsize=2, markersize=4, linewidth=1.2, label=METHOD_LABELS.get(method, method))
            ax.set_xticks(range(len(s)))
            ax.set_xticklabels([f"{e:.1f}" for e in s.epsilon])
        ax.set_title(ds)
        ax.set_xlabel(r"$\epsilon$")
        if scale == "log":
            ax.set_yscale("log")
        ax.grid(alpha=0.2)
    axes[0][0].set_ylabel(ylabel)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(len(labels), 2 * len(datasets)), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=150)
    plt.close(fig)
    cols = ["dataset", "method", "epsilon", "runs", col_m, col_s]
    df[df.dataset.isin(datasets)][cols].to_csv(out.with_suffix(".csv"), index=False)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--summary", type=Path, default=RESULTS_DIR / "metrics" / "summary.csv")
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "figures")
    args = ap.parse_args()
    df = pd.read_csv(args.summary)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, (metric, ylabel, scale, datasets) in PANELS.items():
        if plot_panel(df, metric, ylabel, scale, datasets, args.out / name):
            print(f"  {name}.pdf / .png / .csv")


if __name__ == "__main__":
    main()
