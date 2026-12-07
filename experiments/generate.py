#!/usr/bin/env python3
"""Generate private graphs with PrivDG and its two ablations (Section 6.2).

Each (dataset, variant, epsilon, run) produces one released graph, written to
    results/generated_graphs/<variant>/<dataset>/G_synth_eps_<eps>_run_<run>.txt
(the naming read by experiments/metrics_privdg_extended.py).
Existing files are skipped, so an interrupted run can simply be restarted.

Examples
    # quick test: one run on bitcoin-alpha, eps = 2, all variants
    python experiments/generate.py --datasets bitcoin-alpha --epsilons 2 --runs 1

    # configuration of Figure 3 (10 runs, eps in {1, 2, 5, 10})
    python experiments/generate.py --datasets bitcoin-alpha wiki-vote email-enron p2p-gnutella30
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from common import PAPER_DATASETS, PAPER_EPSILONS, RESULTS_DIR, VARIANTS, load_dataset

_GRAPHS: dict = {}


def output_path(out_dir: Path, variant: str, dataset: str, eps: float, run: int) -> Path:
    return out_dir / variant / dataset / f"G_synth_eps_{float(eps)}_run_{run}.txt"


def _job(out_dir: str, variant: str, dataset: str, eps: float, run: int, verbose: bool):
    import networkx as nx
    from pipeline import privDG

    out_dir = Path(out_dir)
    if dataset not in _GRAPHS:
        _GRAPHS[dataset] = load_dataset(dataset)
    G = _GRAPHS[dataset]

    target = output_path(out_dir, variant, dataset, eps, run)
    target.parent.mkdir(parents=True, exist_ok=True)
    log_file = out_dir / "logs" / variant / dataset / f"G_synth_eps_{float(eps)}_run_{run}.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    with open(log_file, "w") as log, contextlib.ExitStack() as stack:
        if not verbose:
            stack.enter_context(contextlib.redirect_stdout(log))
            stack.enter_context(contextlib.redirect_stderr(log))
        H = privDG(G=G.copy(), epsilon=eps, verbose=True, **VARIANTS[variant])
    elapsed = time.time() - t0

    tmp = target.with_name(target.name + ".tmp")
    nx.write_edgelist(H, tmp, data=False)
    os.replace(tmp, target)
    return dict(variant=variant, dataset=dataset, epsilon=eps, run=run,
                n=H.number_of_nodes(), m=H.number_of_edges(), seconds=round(elapsed, 2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=PAPER_DATASETS)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--epsilons", nargs="+", type=float, default=PAPER_EPSILONS)
    ap.add_argument("--runs", type=int, default=10, help="runs per configuration (paper: 10)")
    ap.add_argument("--jobs", type=int, default=1, help="parallel processes")
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "generated_graphs")
    ap.add_argument("--verbose", action="store_true", help="print PrivDG output instead of logging it")
    args = ap.parse_args()

    for ds in args.datasets:  # fail early if a dataset is missing
        load_dataset(ds)

    tasks = []
    for ds in args.datasets:
        for variant in args.variants:
            for eps in args.epsilons:
                for run in range(1, args.runs + 1):
                    if output_path(args.out, variant, ds, eps, run).exists():
                        continue
                    tasks.append((str(args.out), variant, ds, eps, run, args.verbose))
    total = len(tasks)
    print(f"{total} graphs to generate ({args.jobs} process(es)); results in {args.out}")
    if not total:
        return

    args.out.mkdir(parents=True, exist_ok=True)
    timing_file = args.out / "timings.csv"
    new_file = not timing_file.exists()
    with open(timing_file, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["variant", "dataset", "epsilon", "run", "n", "m", "seconds"])
        if new_file:
            w.writeheader()

        def report(i, row):
            w.writerow(row)
            f.flush()
            print(f"[{i}/{total}] {row['dataset']:<15} {row['variant']:<12} eps={row['epsilon']:<4g} "
                  f"run={row['run']:<3} m'={row['m']:<8} {row['seconds']:.1f}s", flush=True)

        if args.jobs <= 1:
            for i, t in enumerate(tasks, 1):
                report(i, _job(*t))
        else:
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(max_workers=args.jobs, mp_context=ctx) as ex:
                futures = [ex.submit(_job, *t) for t in tasks]
                for i, fut in enumerate(as_completed(futures), 1):
                    report(i, fut.result())


if __name__ == "__main__":
    sys.exit(main())
