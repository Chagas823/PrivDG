# Artifact Appendix

Paper title: **PrivDG: A Differentially Private Approach for Directed Graph Publishing**

Requested Badge(s):
  - [x] **Available**
  - [x] **Functional**
  - [x] **Reproduced**

## Description

1. Francisco das Chagas, André L. C. Mendonça, Iago C. Chaves, Wellington
   Franco, Sérgio Lifschitz, Javam C. Machado. *PrivDG: A Differentially
   Private Approach for Directed Graph Publishing*. Proceedings on Privacy
   Enhancing Technologies (PoPETs), 2027.
2. This artifact contains the implementation of PrivDG, a three-phase method
   for publishing directed graphs under edge differential privacy, and of
   LAURA, the dyad-level randomization mechanism whose transition matrix is
   calibrated by a constant-size linear program (Section 4). It also includes
   the two ablations evaluated in Section 6 (PrivDG+RR and PrivDG without
   degree correction), the evaluation harness for every metric in Section 6
   and Appendices E, F, G, J, L, M and N. The four public datasets used in the
   paper are not included; their sources are listed below. The scripts write every value shown in the paper's figures
   and tables to CSV files. The implementations of the two baselines,
   PrivGraph (https://github.com/Privacy-Graph/PrivGraph) and dK-DGDP
   (https://github.com/Alston0/dK-DGDP), are linked in `privgraph/` and
   `dkdgdp/`.

Code layout:

| Path | Content | Paper |
|---|---|---|
| `pipeline.py` | `privDG()`: the full pipeline and the budget split (ε1, ε2, ε3) = (ε/4, ε/4, ε/2) | Sec. 5, Alg. 1 |
| `supernode_sizing.py` | noisy degree sequences, edge estimate and supernode size N | App. A.3, B |
| `community/` | private community division (noisy supergraph + Leiden, exponential-mechanism refinement) | Sec. 5.1 |
| `mechanism/` | LAURA: dyad states and census, LP calibration (`calibration.py`), sampler (`mechanism.py`), per-community application and the RR ablation (`exponential_subgraph.py`) | Sec. 4, 5.2 |
| `reconstruction/` | Havel–Hakimi inter-community reconstruction, degree correction, reconnection of isolated nodes | Sec. 5.3 |
| `post_process_geometric_nois/` | post-processing of noisy count vectors (Algorithm 2) | App. A |
| `experiments/metrics_privdg_extended.py`, `experiments/compute_metrics.py` | the metric code used for the paper | Sec. 6.3, App. L–N |
| `experiments/` (other files) | graph generation (`generate.py`), evaluation driver (`evaluate.py`), figures (`plot_main.py`), Table 1 (`dataset_stats.py`) and appendix experiments | Sec. 6, App. E–J |
| `run_artifact.sh` | runs the tests and every experiment (`test`, `reduced` or `full`) | |
| `data/` | where the four datasets of Table 1 must be placed (not included) | Sec. 6.1 |
| `privgraph/`, `dkdgdp/` | links to the implementations of the two baselines | Sec. 6.2 |
| `tests/` | unit and end-to-end tests | |

### Security/Privacy Issues and Ethical Concerns

The artifact does not disable any security mechanism and runs no vulnerable
code. It uses four public datasets from the Stanford SNAP repository
(bitcoin-alpha, Wiki-Vote, p2p-Gnutella30 and email-Enron) and only their
graph structure, that is, opaque integer node identifiers and directed edges.
No human subjects were involved (see the Ethical Considerations section of the
paper). The Gurobi solver is used under the free size-limited license that ships
with the `gurobipy` pip package; no license file or account is needed.

## Basic Requirements

### Hardware Requirements

1. No special hardware. The functionality test, the reduced experiments and
   PrivDG on the two large datasets run on a laptop-class machine (we tested on
   2 cores of an Intel Xeon at 2.1 GHz with 7 GB of RAM). The PrivDG+RR
   ablation applies randomized response to every node pair of each community,
   so on email-Enron and p2p-Gnutella30 it needs more than 16 GB of RAM; the
   paper's runs used a machine with 80 GB.
   On smaller machines, pass `--variants privdg privdg-nodc` to
   `experiments/generate.py` to skip it.
2. Experiments in the paper were run on an HP workstation with an Intel Xeon
   W5580 CPU at 3.20 GHz, 80 GB of RAM, a 960 GB SSD and a 1 TB HDD. The
   machine also has an NVIDIA GeForce RTX
   2080 GPU (8 GB), which the artifact does not use: all code runs on the CPU.
   Results do not depend on the hardware; only running times do.
3. All experiments are single-threaded. `experiments/generate.py --jobs N`
   runs N configurations in parallel; each process needs the memory above.

### Software Requirements

1. OS: any OS with Docker. We tested on Ubuntu 24.04.5 LTS (x86-64). Without Docker,
   any Linux or macOS with Python 3.13 works.
2. OS packages: none beyond Docker (or Python 3.13 and `pip`).
3. Artifact packaging: Docker (tested with Docker 29.10.1).
   The `Dockerfile` starts from `python:3.13-slim-bookworm`.
4. Python 3.13.
5. Python packages, with pinned versions, in `requirements.txt`: numpy, scipy,
   networkx, igraph, leidenalg, gurobipy, pandas, Jinja2, matplotlib, tqdm,
   pytest. `gurobipy==14.0.0` includes a size-limited license (up to 2,000
   variables and constraints, valid until 2028-11-29). LAURA's LP has 7
   variables and 66 constraints, so no other license is required.
6. ML models: none.
7. Datasets: the four SNAP datasets of Table 1 are not included in the
   repository. Download them from the sources below and save them in `data/`
   (create the folder) with the file names below, as directed edge lists
   with one "source target" pair of integer node ids per line:

   | Dataset | File | Source | \|V\| | \|E\| |
   |---|---|---|---|---|
   | bitcoin-alpha | `data/bitcoin_alpha.txt` | https://snap.stanford.edu/data/soc-sign-bitcoinalpha.csv.gz | 3,783 | 24,186 |
   | Wiki-Vote | `data/Wiki-Vote.txt` | https://snap.stanford.edu/data/wiki-Vote.txt.gz | 7,115 | 103,689 |
   | p2p-Gnutella30 | `data/p2p-Gnutella30.txt` | https://snap.stanford.edu/data/p2p-Gnutella30.txt.gz | 36,682 | 88,328 |
   | email-Enron | `data/Email-Enron.txt` | https://sparse.tamu.edu/SNAP/email-Enron | 36,692 | 367,662 |

   For bitcoin-alpha, only the source and target columns of the SNAP file
   are kept (ratings and timestamps are not used), with node identifiers
   0..|V|-1.

   Without these files, the scripts stop with a message saying which file
   is missing. `experiments/dataset_stats.py` recomputes Table 1 from these files and
   reports, in its `matches_paper` column, whether each one has the number
   of nodes and edges of the paper; every script also warns if a dataset
   does not match.

### Estimated Time and Storage Consumption

Compute times on 2 cores of an Intel Xeon at 2.1 GHz. The bitcoin-alpha
times were measured on the real dataset.

| Step | Human time | Compute time | Disk |
|---|---|---|---|
| Build the Docker image | 2 min | 2–5 min | 1.5 GB |
| Functionality test ([Testing the Environment](#testing-the-environment)) | 2 min | < 2 min | < 50 MB |
| Main results, reduced (Experiment 1, bitcoin-alpha and Wiki-Vote) | 5 min | ~1 h | < 500 MB |
| Main results, full (Experiment 1, four datasets) | 10 min | several hours (use `--jobs`) | ~6 GB |
| Appendix experiments, reduced (Experiment 2, bitcoin-alpha) | 5 min | ~3 min | < 50 MB |
| Appendix experiments, full (Experiment 2) | 10 min | a few hours | < 500 MB |

On bitcoin-alpha, Experiment 1 (120 released graphs) takes 3.5 minutes to
generate with `--jobs 2` and 4.5 minutes to evaluate. Time of one PrivDG run,
per variant (PrivDG / PrivDG+RR / without degree correction): bitcoin-alpha
about 1 s / 8 s / 1 s; Wiki-Vote about 6 s /
17–40 s / 5 s; email-Enron about 80 s / several minutes / 70 s. The evaluation
computes exact betweenness and closeness centrality for every released
graph, which dominates its cost on the two large graphs (about 5 minutes per
centrality measure for a graph of email-Enron's size). `experiments/evaluate.py --betweenness-sources <k>
--closeness-nodes <k>` switches both to sampling for a quicker check.

## Environment

### Accessibility

The artifact is available at https://github.com/Chagas823/PrivDG.
It is released under the MIT license (`LICENSE`).

### Set Up the Environment

```bash
git clone https://github.com/Chagas823/PrivDG.git
cd PrivDG
docker build -t privdg:popets27 .
```

Start a container with the repository mounted, so that results stay on the host:

```bash
docker run --rm -it -v ${PWD}:/workspaces/PrivDG_LAURA -w /workspaces/PrivDG_LAURA privdg:popets27 bash
```

Without Docker:

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Then place the datasets in `data/` (see Software Requirements) and check
them against Table 1 (also writes `results/table1.csv`):

```bash
python experiments/dataset_stats.py
```

Expected output: one row per dataset with |V| and |E| as in Table 1 and
`matches_paper` equal to `True`.

### Testing the Environment

One script runs the whole functionality test (Table 1 check, unit tests and
one quick run):

```bash
docker run --rm -it -v ${PWD}:/workspaces/PrivDG_LAURA -w /workspaces/PrivDG_LAURA privdg:popets27 bash run_artifact.sh test
```

(or `bash run_artifact.sh test` inside the container or the virtual
environment). It takes less than one minute and runs the steps below.

The unit tests check LP admissibility and the balancing equalities, the
validity of the noisy census, the budget split, and end-to-end runs of the
three PrivDG variants:

```bash
python -m pytest -q tests
```

Expected output: `20 passed`. Then generate one released graph per variant
on bitcoin-alpha with ε = 2 and evaluate it:

```bash
python experiments/generate.py --datasets bitcoin-alpha --epsilons 2 --runs 1 --out results/quick/graphs
python experiments/evaluate.py --graphs results/quick/graphs --out results/quick/metrics --datasets bitcoin-alpha
```

Expected output: three lines `[i/3] bitcoin-alpha <variant> eps=2 run=1 ...`
from `generate.py`, three lines with `RE_edges`, `JS_in` and `JS_out` from
`evaluate.py` (for example, `RE_edges` about 0.03 for `privdg` and about 0.4
for `privdg-rr`), and the files `results/quick/metrics/raw_bitcoin-alpha.csv`
and `results/quick/metrics/summary.csv`. igraph may print a `RuntimeWarning` saying that
some eigenvector centralities are nearly zero; it comes from released graphs
that are not strongly connected and does not affect the other metrics.

## Artifact Evaluation

### Main Results and Claims

All results are averages over independent runs of randomized mechanisms,
so individual numbers change from one execution to the next, but the means
and the orderings between methods should match the paper within the
reported standard deviations. All metrics are computed with the evaluation
code used for the paper (`experiments/metrics_privdg_extended.py`,
`experiments/compute_metrics.py` and the metric functions of
`experiments/exp_community_budget.py`).

#### Main Result 1: Edge count and density

PrivDG keeps the number of edges and the density close to the original: the
relative edge error stays below 0.11 in every configuration. Replacing LAURA
with randomized response (PrivDG+RR) inflates the edge count, with errors
between 0.22 and 0.54, and removing degree correction gives the lowest edge
error on every dataset except p2p-Gnutella30. Independent variable: ε ∈
{1, 2, 5, 10}; dependent variables: relative error of |E| and of the density.
Section 6.3.3, 6.3.4, Figures 3e and 3f. [Experiment 1](#experiment-1-main-results-figure-3-and-appendices-l-n).

#### Main Result 2: Largest degrees (top-k)

PrivDG preserves the 50 largest in- and out-degrees, and its top-50 JS
divergence decreases as ε grows. For ε ≥ 5, PrivDG has a lower top-50
divergence than PrivDG without degree correction on bitcoin-alpha, Wiki-Vote
and email-Enron, with differences of up to two orders of magnitude, and LAURA
is one to two orders of magnitude better than randomized response on the
bitcoin-alpha and Wiki-Vote out-degrees. Section 6.3.2, Figures 3c and 3d.
[Experiment 1](#experiment-1-main-results-figure-3-and-appendices-l-n).

#### Main Result 3: Full degree distributions

LAURA lowers the JS divergence of the full in- and out-degree distributions
with respect to PrivDG+RR in 30 of the 32 configurations (exceptions:
p2p-Gnutella30 in-degree for ε ≤ 2). For ε ≥ 5, PrivDG has a lower
divergence than the variant without degree correction in every
configuration. Section 6.3.1, Figures 3a and 3b.
[Experiment 1](#experiment-1-main-results-figure-3-and-appendices-l-n).

#### Main Result 4: Top-k PageRank

On p2p-Gnutella30, PrivDG has a top-50 PageRank MSE 3 to 23 times lower than
PrivDG+RR, decreasing monotonically with ε. On bitcoin-alpha and email-Enron,
PrivDG+RR is lower for ε ≤ 2 and PrivDG overtakes it for ε ≥ 5.
Section 6.3.5, Figure 3g.
[Experiment 1](#experiment-1-main-results-figure-3-and-appendices-l-n).

#### Main Result 5: Mutual dyads and reciprocity

On bitcoin-alpha and email-Enron, the relative error of PrivDG in the number
of mutual dyads and in reciprocity decreases from about 0.8 to about 0.5 as ε
grows from 1 to 10, and stays below PrivDG+RR (0.80–0.97) for ε ≥ 2. The
variant without degree correction is lower still. Appendices L and M,
Figures 9 and 10.
[Experiment 1](#experiment-1-main-results-figure-3-and-appendices-l-n).

#### Main Result 6: Node-level centrality

Since PrivDG keeps the node set, the betweenness and eigenvector centrality of
each node can be compared. Across both measures, PrivDG has a lower MSE than
PrivDG+RR in 25 of the 32 configurations, and its betweenness error decreases
with ε on bitcoin-alpha, email-Enron and p2p-Gnutella30. Appendix N,
Figure 11.
[Experiment 1](#experiment-1-main-results-figure-3-and-appendices-l-n).

#### Main Result 7: Privacy of LAURA (Theorem 4.6)

Every transition matrix returned by the LP is ε′-admissible and satisfies the
balancing equalities (5)–(6). This is checked by `tests/test_basic.py` with
the independent checker `verify_admissibility`. If the LP solver does not
return an optimal solution at run time, `run_dyadic_grr` falls back to the
symmetric randomized-response matrix, which is also ε′-admissible (also
checked by the tests). [Experiment 0](#experiment-0-functionality-test).

#### Main Result 8: Parameter choices (Appendices E, F, G, J)

- **λ (Appendix E, Figure 4):** λ ∈ {0.2, 0.3, 0.5} yields numerically
  equivalent transition matrices in all configurations.
- **Budget allocation (Appendix F, Figures 5–6, Table 3):** at ε = 2,
  allocation R = (0.25, 0.25, 0.5) has the highest Sim on all four datasets
  (for example, 0.074 against 0.063 for the equal split on bitcoin-alpha), and
  the lowest Sim always comes from C or CL.
- **Census budget share β (Appendix G, Figure 7):** a larger β lowers the
  census error (RAEcen is at most 0.11% already at β = 0.1), while at ε = 5,
  Sim decreases monotonically with β (from 0.079 to 0.063 on bitcoin-alpha).
- **Community-division budget α (Appendix J, Figure 8):** modularity of the
  private partition grows with α (from 0.017 to 0.291 on email-Enron at
  ε = 5, against 0.631 for non-private Leiden), while the degree
  distributions are closest to the original at α = 1/12.

[Experiment 2](#experiment-2-appendix-experiments-figures-4-8-table-3).

### Experiments

`run_artifact.sh` runs every experiment below in sequence and writes all
results under `results/`:

```bash
bash run_artifact.sh test      # Experiment 0 (less than one minute)
bash run_artifact.sh reduced   # Experiments 0-2 at reduced scale
bash run_artifact.sh full      # Experiments 0-2 at full scale, as in the paper
```

`JOBS=<n> bash run_artifact.sh full` runs `generate.py` with `n` parallel
processes. With Docker, pass the variable with `-e JOBS=<n>`.

All commands are run from the repository root inside the container. Each
script skips the configurations already present in its output, so it can be
interrupted and restarted with the same command.

#### Experiment 0: Functionality test

- Time: 2 human-minutes + < 2 compute-minutes.

See [Testing the Environment](#testing-the-environment). Supports Main
Result 7.

#### Experiment 1: Main results (Figure 3 and Appendices L-N)

- Time: small: 5 human-minutes + about 1 compute-hour; full: 10
  human-minutes + several compute-hours.
- Storage: about 6 GB for the full run (released graphs).

Reduced scale (bitcoin-alpha and Wiki-Vote):

```bash
python experiments/dataset_stats.py
python experiments/generate.py --datasets bitcoin-alpha wiki-vote
python experiments/evaluate.py --datasets bitcoin-alpha wiki-vote
python experiments/plot_main.py
```

Full scale (the four datasets, as in the paper; `--jobs` sets the number of
parallel processes):

```bash
python experiments/dataset_stats.py
python experiments/generate.py --jobs 4
python experiments/evaluate.py
python experiments/plot_main.py
```

These commands (1) write Table 1 to `results/table1.csv`; (2) run PrivDG, PrivDG+RR and PrivDG without degree correction for ε ∈
{1, 2, 5, 10} and 10 runs each (`experiments/generate.py`), saving every
released graph as `results/generated_graphs/<variant>/<dataset>/G_synth_eps_<ε>_run_<r>.txt`;
(3) computes all metrics with the evaluation code used for the paper
(`experiments/metrics_privdg_extended.py`, called by `experiments/evaluate.py`)
into `results/metrics/raw_<dataset>.csv`
and their means and standard deviations, per dataset, method and ε, into
`results/metrics/summary.csv`. The columns of `summary.csv` that correspond
to each figure of the paper are:

| Paper | Column of `results/metrics/summary.csv` (`<column>_mean`, `<column>_std`) |
|---|---|
| Figure 3a, 3b | `js_indegree_full`, `js_outdegree_full` |
| Figure 3c, 3d | `js_indegree_topk`, `js_outdegree_topk` |
| Figure 3e, 3f | `relative_error_edges`, `relative_error_density` |
| Figure 3g | `pagerank_topk_mse` |
| Figure 9 | `relative_error_mutual_pairs` |
| Figure 10 | `relative_error_reciprocity` |
| Figure 11a, 11b | `betweenness_node_mse`, `eigenvector_node_mse` |

`experiments/plot_main.py` draws these figures from `summary.csv` into
`results/figures/` (one PDF and one PNG per panel, plus a CSV file with the
plotted values). Compare them with Figures 3, 9, 10 and 11 of the paper: for the three PrivDG
variants, the values should follow the same trends in ε, keep the same
ordering between methods and lie within the error bars of the paper.
The number of runs can be lowered with `generate.py --runs 3`, and the RR
ablation skipped with `generate.py --variants privdg privdg-nodc` (see
Hardware Requirements).

To add the external baselines to the figures, place their released graphs in
`results/generated_graphs/dk-dgdp/<dataset>/G_synth_eps_<ε>_run_<r>.txt` and
`results/generated_graphs/privgraph/<dataset>/G_synth_eps_<ε>_run_<r>.txt`
(PrivGraph's undirected edges converted into two directed edges, as in
Section 6.2) and rerun `python experiments/evaluate.py`. `<dataset>` is the
name used by the scripts: `bitcoin-alpha`, `wiki-vote`, `email-enron` or
`p2p-gnutella30`.
Since dK-DGDP may add virtual nodes, its graphs are evaluated with
`experiments/compute_metrics.py`, which does not assume node correspondence,
and it is excluded from the node-level metrics.

#### Experiment 2: Appendix experiments (Figures 4-8, Table 3)

- Time: small: 5 human-minutes + about 3 compute-minutes; full: 10
  human-minutes + several compute-hours.

Full scale (paper configuration):

```bash
python experiments/exp_lambda.py --runs 25 --no-plots --output-dir results/appendix_E_lambda
python experiments/exp_allocation.py
python experiments/exp_census_budget.py --project . \
    --dataset bitcoin-alpha=data/bitcoin_alpha.txt --dataset email-enron=data/Email-Enron.txt \
    --out results/appendix_G_census_budget
python experiments/exp_community_budget.py --project . \
    --dataset bitcoin-alpha=data/bitcoin_alpha.txt --dataset email-enron=data/Email-Enron.txt \
    --out results/appendix_J_community_budget
```

Reduced scale (bitcoin-alpha only): add `--datasets bitcoin-alpha` to
`exp_lambda.py` (with `--runs 3`) and to `exp_allocation.py`, and keep only
the `bitcoin-alpha=...` dataset in the other two commands.

Each script writes the values of its figure or table to a `summary.csv`
file (in `results/appendix_E_lambda/`, the file is `summary_distances.csv`).

| Appendix | Script | Configuration (full) | Output |
|---|---|---|---|
| E, Figure 4 | `experiments/exp_lambda.py` | 4 datasets, ε ∈ {1, 2, 5, 10}, λ ∈ {0.05, …, 2}, 25 runs | `results/appendix_E_lambda/summary_distances.csv` (MAE and MSE per λ and ε) |
| F, Figures 5–6, Table 3 | `experiments/exp_allocation.py` | 4 datasets, ε = 2, 5 allocations, 3 runs | `results/appendix_F_allocation/summary.csv` (mean and standard deviation of Sim, JS out and JS in per allocation: the values of Table 3 and Figures 5–6) |
| G, Figure 7 | `experiments/exp_census_budget.py` | bitcoin-alpha and email-Enron, ε ∈ {2, 5}, β ∈ {0.1, 0.2, 0.3, 0.5}, 5 runs | `results/appendix_G_census_budget/summary.csv` |
| J, Figure 8 | `experiments/exp_community_budget.py` | bitcoin-alpha and email-Enron, ε ∈ {2, 5}, α ∈ {1/12, …, 2/3}, 5 runs | `results/appendix_J_community_budget/summary.csv` |

Each summary also reports, for the paired runs, the difference with respect to
the default value (β = 0.1, α = 1/4) and its 95% confidence interval. Supports
Main Result 8.

The column names of the Appendix G and J summaries are in Portuguese
(`_media` = mean, `_dp` = standard deviation, `_dif_vs_010` and
`_dif_vs_025` = paired difference with respect to the default value,
`_ic95_inf` and `_ic95_sup` = bounds of its 95% confidence interval). The
metrics are:

| Column | Metric |
|---|---|
| `rae_censo` | RAEcen, relative absolute error of the noisy dyad census |
| `erro_rel_mutuos`, `erro_rel_assim` | relative error of the number of mutual and asymmetric dyads |
| `erro_rel_arestas` | relative error of the number of edges |
| `reciprocidade_liberada` | reciprocity of the released graph |
| `sim`, `js_out`, `js_in` | Sim and the JS divergence of the out- and in-degree distributions |
| `modularidade_privada`, `nmi` | modularity of the private partition and its NMI with the non-private partition |
| `k_privado`, `N` | number of private communities and supernode size N |

## Limitations

- **Randomness.** PrivDG is a randomized mechanism. The runs of Experiment 1
  are not seeded, so the artifact reproduces Figures 3 and 9–11
  statistically, not bit for bit. The appendix scripts `exp_lambda.py`,
  `exp_census_budget.py` and `exp_community_budget.py` use fixed default
  seeds (`--seed`, `--base-seed`). With 10 runs, the
  means of the large-variance metrics (for example, top-k PageRank on
  Wiki-Vote at ε = 5, see Appendix N) can differ from the paper by more than
  5% while staying within one standard deviation.
- **Running time and memory.** Exact betweenness and closeness centrality
  on email-Enron and p2p-Gnutella30 make the evaluation of these two
  datasets slow (see Estimated Time); the PrivDG+RR ablation on them needs a
  machine with more than 16 GB of RAM (see Hardware Requirements). All other results
  run on a laptop-class machine.

## Notes on Reusability

- **Other graphs.** Any directed edge list can be used: add it to `DATASETS`
  in `experiments/common.py` (or call `privDG(G, epsilon, verbose, apply_degree_correction=True)` directly
  on a `networkx.DiGraph`).
- **LAURA alone.** `mechanism.mechanism.run_dyadic_grr(n, edges, epsilon0,
  epsilon_prime, lam)` releases a directed graph with LAURA without the rest
  of the pipeline, and `mechanism.calibration.solve_calibration_gurobi` solves
  the calibration LP for any dyad census. Other utility objectives
  (Appendix K) only require changing `m.setObjective` in `calibration.py`;
  the admissibility constraints, and therefore the privacy guarantee, are
  unchanged.
- **Budget allocation.** `privDG(..., fractions=(f1, f2, f3))` changes the
  split between the three phases, and `epsilon0_fraction` the census share of
  LAURA.
- **Ablations.** `use_rr_baseline=True` replaces LAURA with randomized
  response and `apply_degree_correction=False` disables degree correction;
  new variants can be registered in `VARIANTS` in `experiments/common.py`.
- **Changes with respect to the code used for the paper.** `privDG` accepts
  `fractions` (used by the Appendix F experiment), its progress messages
  follow `verbose`, and a bug that prevented `exp_lambda.py` from finding the
  datasets was fixed. None of these changes alters the mechanisms or their
  privacy accounting. The node-level centralities of Figure 11 were computed
  for the paper by a separate script; its betweenness and eigenvector
  centrality are now computed by `experiments/metrics_privdg_extended.py`
  with the same definitions (exact directed betweenness normalized by
  (n-1)(n-2); igraph directed eigenvector centrality scaled so that its
  maximum is 1), so `evaluate.py` produces the values of Figure 11.