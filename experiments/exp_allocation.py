#!/usr/bin/env python3
"""Appendix F: global privacy-budget allocation (Figures 5 and 6, Table 3).

Runs the full PrivDG pipeline at eps = 2 with five allocations
(eps1, eps2, eps3)/eps of the budget between community division, LAURA and
reconstruction, three runs each, and measures Sim and the JS divergences of
the out- and in-degree distributions.

    python experiments/exp_allocation.py                       # paper setting
    python experiments/exp_allocation.py --datasets bitcoin-alpha --runs 1

Outputs (results/appendix_F_allocation/):
    raw.csv       one row per run
    summary.csv   mean and standard deviation of Sim, JS out and JS in per
                  (dataset, allocation): the values of Table 3 and Figures 5-6
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import time
from pathlib import Path

from common import PAPER_DATASETS, RESULTS_DIR, load_dataset
# Sim and the degree JS divergence as implemented in the original experiment scripts.
from exp_community_budget import degree_js_divergence, graph_similarity

ALLOCATIONS = {
    "E": (1 / 3, 1 / 3, 1 / 3),
    "C": (0.50, 0.25, 0.25),
    "L": (0.25, 0.50, 0.25),
    "R": (0.25, 0.25, 0.50),   # adopted by PrivDG
    "CL": (0.40, 0.40, 0.20),
}
FIELDS = ["dataset", "epsilon", "allocation", "eps1_frac", "eps2_frac", "eps3_frac", "run",
          "sim", "js_out", "js_in", "m_released", "seconds"]


def summarize(out: Path):
    import pandas as pd

    df = pd.read_csv(out / "raw.csv")
    g = df.groupby(["dataset", "epsilon", "allocation"])[["sim", "js_out", "js_in"]].agg(["mean", "std"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    g.insert(0, "runs", df.groupby(["dataset", "epsilon", "allocation"]).size())
    g = g.reset_index()
    g["order"] = g["allocation"].map({a: i for i, a in enumerate(ALLOCATIONS)})
    g = g.sort_values(["dataset", "order"]).drop(columns="order")
    g.to_csv(out / "summary.csv", index=False)
    print(g.round(4).to_string(index=False))
    print(f"\nSummary in {out / 'summary.csv'}")


def main():
    from pipeline import privDG

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=PAPER_DATASETS)
    ap.add_argument("--epsilon", type=float, default=2.0)
    ap.add_argument("--allocations", nargs="+", default=list(ALLOCATIONS), choices=list(ALLOCATIONS))
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "appendix_F_allocation")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    raw = args.out / "raw.csv"
    if args.summarize:
        summarize(args.out)
        return

    done = set()
    if raw.exists():
        with open(raw, newline="") as f:
            done = {(r["dataset"], r["allocation"], int(r["run"])) for r in csv.DictReader(f)}
    new = not raw.exists()
    with open(raw, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for ds in args.datasets:
            G = load_dataset(ds)
            nodes = list(G.nodes())
            out0 = [d for _, d in G.out_degree(nodes)]
            in0 = [d for _, d in G.in_degree(nodes)]
            for run in range(1, args.runs + 1):
                for name in args.allocations:
                    if (ds, name, run) in done:
                        continue
                    t0 = time.time()
                    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                        H = privDG(G=G.copy(), epsilon=args.epsilon, verbose=False, apply_degree_correction=True,
                                   use_rr_baseline=False, fractions=ALLOCATIONS[name])
                    H.add_nodes_from(nodes)
                    row = dict(dataset=ds, epsilon=args.epsilon, allocation=name,
                               eps1_frac=ALLOCATIONS[name][0], eps2_frac=ALLOCATIONS[name][1],
                               eps3_frac=ALLOCATIONS[name][2], run=run,
                               sim=graph_similarity(G, H),
                               js_out=degree_js_divergence(out0, [d for _, d in H.out_degree(nodes)]),
                               js_in=degree_js_divergence(in0, [d for _, d in H.in_degree(nodes)]),
                               m_released=H.number_of_edges(), seconds=round(time.time() - t0, 2))
                    w.writerow(row)
                    fh.flush()
                    print(f"{ds:<15} {name:<3} run={run} Sim={row['sim']:.4f} JSout={row['js_out']:.4f} "
                          f"JSin={row['js_in']:.4f} ({row['seconds']:.1f}s)", flush=True)
    summarize(args.out)


if __name__ == "__main__":
    main()