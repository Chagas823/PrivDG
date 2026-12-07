#!/usr/bin/env python3
"""Compute the utility metrics of Section 6.3 and Appendices L-N for every
released graph under results/generated_graphs/<method>/<dataset>/.

This script only loops over datasets, methods and files. The metrics are
computed by the evaluation code used for the paper, without changes:
    experiments/metrics_privdg_extended.py   methods that keep the original node
                                             identifiers (PrivDG and its ablations,
                                             PrivGraph): all metrics
    experiments/compute_metrics.py           methods that do not keep them
                                             (dK-DGDP): aggregate metrics only

Released graphs must be named G_synth_eps_<eps>_run_<run>.txt (one directed
edge "u v" per line). For an external baseline, put its graphs in
results/generated_graphs/<method>/<dataset>/ (PrivGraph's undirected edges
already converted into two directed edges, as in Section 6.2).

Outputs
    results/metrics/raw_<dataset>.csv   one row per released graph
    results/metrics/summary.csv         mean and standard deviation per (dataset, method, epsilon)
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from dataclasses import asdict, fields
from pathlib import Path

import compute_metrics as metrics_basic
import metrics_privdg_extended as metrics_ext
from common import PAPER_DATASETS, RESULTS_DIR, dataset_path

FIELDS = ["dataset", "method"] + [f.name for f in fields(metrics_ext.RunResult)] + ["seconds"]


def done_keys(path: Path) -> set:
    if not path.exists():
        return set()
    with open(path, newline="") as f:
        return {(r["method"], float(r["epsilon"]), int(r["run"])) for r in csv.DictReader(f)}


def summarize(out: Path) -> None:
    import pandas as pd

    files = sorted(out.glob("raw_*.csv"))
    if not files:
        sys.exit(f"no raw_*.csv in {out}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    keys = ["dataset", "method", "epsilon"]
    metrics = [c for c in df.columns if c not in keys + ["run", "seconds"] and df[c].dtype.kind in "fi"]
    agg = df.groupby(keys)[metrics].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg.insert(0, "runs", df.groupby(keys).size())
    agg.reset_index().sort_values(keys).to_csv(out / "summary.csv", index=False)
    print(f"summary: {out / 'summary.csv'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graphs", type=Path, default=RESULTS_DIR / "generated_graphs")
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "metrics")
    ap.add_argument("--datasets", nargs="+", default=PAPER_DATASETS)
    ap.add_argument("--methods", nargs="+", default=None, help="default: every folder under --graphs")
    ap.add_argument("--no-node-correspondence", nargs="*", default=["dk-dgdp"],
                    help="methods whose released node identifiers do not match the original")
    ap.add_argument("--top-k", type=int, default=metrics_ext.TOP_K)
    ap.add_argument("--betweenness-sources", type=int, default=metrics_ext.BETWEENNESS_SOURCES,
                    help="sample this many sources for betweenness (default: exact)")
    ap.add_argument("--closeness-nodes", type=int, default=metrics_ext.CLOSENESS_SAMPLE_NODES,
                    help="sample this many nodes for closeness (default: all)")
    ap.add_argument("--summarize", action="store_true", help="only rebuild summary.csv")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        summarize(args.out)
        return

    # Settings read by metrics_privdg_extended.py through its module-level constants.
    metrics_ext.BETWEENNESS_SOURCES = args.betweenness_sources
    metrics_ext.CLOSENESS_SAMPLE_NODES = args.closeness_nodes

    methods = args.methods or sorted(p.name for p in args.graphs.iterdir() if p.is_dir() and p.name != "logs")
    for ds in args.datasets:
        jobs = []
        for method in methods:
            folder = args.graphs / method / ds
            if folder.is_dir():
                for item in metrics_ext.find_synth_graph_files(str(folder), metrics_ext.SYNTH_GRAPH_GLOB):
                    jobs.append((method, item))
        if not jobs:
            continue
        raw_file = args.out / f"raw_{ds}.csv"
        done = done_keys(raw_file)
        jobs = [(m, it) for m, it in jobs if (m, it["epsilon"], it["run"]) not in done]
        print(f"{ds}: {len(jobs)} released graphs to evaluate", flush=True)
        if not jobs:
            continue

        original = str(dataset_path(ds))
        g_true = metrics_ext.load_edgelist_igraph(original)
        original_ids = list(g_true.vs["orig_id"])
        print(f"  original: n={g_true.vcount()}, m={g_true.ecount()}", flush=True)
        reference = None  # structure and centralities of the original graph, computed once
        g_true_basic = None

        new = not raw_file.exists()
        with open(raw_file, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS, restval="")
            if new:
                w.writeheader()
            for i, (method, item) in enumerate(jobs, 1):
                t0 = time.time()
                if method in args.no_node_correspondence:
                    if g_true_basic is None:
                        g_true_basic = metrics_basic.load_edgelist_igraph(original)
                    g_out = metrics_basic.load_edgelist_igraph(item["path"])
                    result = metrics_basic.evaluate_run(g_true_basic, g_out, item["epsilon"], item["run"],
                                                        k=args.top_k)
                else:
                    if reference is None:
                        src = metrics_ext._sample_ids(g_true.vcount(), metrics_ext.BETWEENNESS_SOURCES,
                                                      metrics_ext.RANDOM_SEED)
                        close = metrics_ext._sample_ids(g_true.vcount(), metrics_ext.CLOSENESS_SAMPLE_NODES,
                                                        metrics_ext.RANDOM_SEED)
                        reference = (metrics_ext.structural_statistics(g_true),
                                     metrics_ext.node_centralities(g_true, src, close), src, close)
                    struct, centr, src, close = reference
                    g_out = metrics_ext.load_edgelist_igraph(item["path"], original_ids=original_ids)
                    result = metrics_ext.evaluate_run(g_true, g_out, item["epsilon"], item["run"], args.top_k,
                                                      struct, centr, src, close)
                row = {"dataset": ds, "method": method, **asdict(result), "seconds": round(time.time() - t0, 2)}
                w.writerow(row)
                fh.flush()
                print(f"  [{i}/{len(jobs)}] {method:<12} eps={item['epsilon']:<5g} run={item['run']:<3} "
                      f"RE_edges={row['relative_error_edges']:.4f} JS_in={row['js_indegree_full']:.4f} "
                      f"JS_out={row['js_outdegree_full']:.4f} ({row['seconds']:.1f}s)", flush=True)
    summarize(args.out)


if __name__ == "__main__":
    main()
