"""Configuration shared by the experiment scripts: paths, datasets, privacy
budgets and PrivDG variants. No metric is defined here: every metric comes
from the evaluation code used for the paper (metrics_privdg_extended.py,
compute_metrics.py and the functions of exp_community_budget.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

# name -> (file in data/, |V| and |E| reported in Table 1). The sizes are only
# used to check that the file in data/ is the one used in the paper.
DATASETS = {
    "bitcoin-alpha": ("bitcoin_alpha.txt", 3_783, 24_186),
    "wiki-vote": ("Wiki-Vote.txt", 7_115, 103_689),
    "p2p-gnutella30": ("p2p-Gnutella30.txt", 36_682, 88_328),
    "email-enron": ("Email-Enron.txt", 36_692, 367_662),
}
PAPER_DATASETS = ["bitcoin-alpha", "wiki-vote", "email-enron", "p2p-gnutella30"]
PAPER_EPSILONS = [1.0, 2.0, 5.0, 10.0]

# PrivDG variants evaluated in Section 6.2 (arguments of privDG).
VARIANTS = {
    "privdg": dict(apply_degree_correction=True, use_rr_baseline=False),
    "privdg-rr": dict(apply_degree_correction=True, use_rr_baseline=True),
    "privdg-nodc": dict(apply_degree_correction=False, use_rr_baseline=False),
}
METHOD_LABELS = {
    "privdg": "PrivDG",
    "dk-dgdp": "dK-DGDP",
    "privdg-rr": "PrivDG+RR",
    "privdg-nodc": "PrivDG w/o Degree Correction",
    "privgraph": "PrivGraph",
}


def dataset_path(name: str) -> Path:
    if name not in DATASETS:
        raise SystemExit(f"unknown dataset '{name}'. Known: {', '.join(DATASETS)}")
    return DATA_DIR / DATASETS[name][0]


def load_dataset(name: str):
    """Load a dataset as in the original main.py (networkx edge list, integer ids)."""
    import networkx as nx

    path = dataset_path(name)
    if not path.exists():
        raise SystemExit(f"{path} not found: the datasets of Table 1 are expected in data/.")
    G = nx.read_edgelist(path, nodetype=int, create_using=nx.DiGraph())
    _, n_exp, m_exp = DATASETS[name]
    if (G.number_of_nodes(), G.number_of_edges()) != (n_exp, m_exp):
        print(f"WARNING: {name} has n={G.number_of_nodes()}, m={G.number_of_edges()}; "
              f"the paper reports n={n_exp}, m={m_exp} (Table 1).", file=sys.stderr)
    return G
