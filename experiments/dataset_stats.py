#!/usr/bin/env python3
"""Reproduce Table 1 (dataset characteristics) and add the number of mutual
dyads and the reciprocity used in Appendices L and M.

    python experiments/dataset_stats.py
Writes results/table1.csv and results/table1.tex.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common import DATASETS, RESULTS_DIR, dataset_path
from metrics_privdg_extended import load_edgelist_igraph, structural_statistics

LABEL = {"bitcoin-alpha": "bitcoin-alpha", "wiki-vote": "Wiki-Vote",
         "p2p-gnutella30": "p2p-Gnutella30", "email-enron": "email-Enron"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", nargs="+", default=["bitcoin-alpha", "wiki-vote", "p2p-gnutella30", "email-enron"])
    ap.add_argument("--out", type=Path, default=RESULTS_DIR)
    args = ap.parse_args()
    missing = [str(dataset_path(ds)) for ds in args.datasets if not dataset_path(ds).exists()]
    if missing:
        raise SystemExit("missing dataset file(s): " + ", ".join(missing)
                         + "\nDownload the datasets as described in README.md (Software Requirements).")
    rows = []
    for ds in args.datasets:
        g = load_edgelist_igraph(str(dataset_path(ds)))
        n, m = g.vcount(), g.ecount()
        st = structural_statistics(g)
        rows.append({
            "Dataset": LABEL.get(ds, ds), "|V|": n, "|E|": m, "Ratio": round(m / n, 2),
            "d_out_max": max(g.degree(mode="out")), "d_in_max": max(g.degree(mode="in")),
            "Size": "Large" if n > 20_000 else "Small",
            "mutual_dyads": st["mutual"], "reciprocity": round(st["reciprocity"], 4),
            "matches_paper": (n, m) == DATASETS[ds][1:],
        })
    df = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "table1.csv", index=False)
    df.drop(columns=["mutual_dyads", "reciprocity", "matches_paper"]).to_latex(args.out / "table1.tex", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()