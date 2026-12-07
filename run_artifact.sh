#!/usr/bin/env bash
# Runs the PrivDG artifact end to end: checks the datasets, runs the tests and
# produces the results of the paper as CSV files and figures under results/.
#
# Usage (from the repository root, inside the Docker container or a venv):
#   ./run_artifact.sh test      # functionality test            (~1 min)
#   ./run_artifact.sh reduced   # reduced-scale experiments     (~1-2 h)
#   ./run_artifact.sh full      # every experiment of the paper (many hours)
#
# JOBS=<n> sets the number of parallel processes of generate.py (default 1).
# Each step skips what is already in results/, so an interrupted run can be
# restarted with the same command.
set -euo pipefail

cd "$(dirname "$0")"
MODE="${1:-test}"
JOBS="${JOBS:-1}"

step() { printf '\n==== %s\n' "$*"; }

check_and_test() {
    step "Table 1: datasets (results/table1.csv)"
    python experiments/dataset_stats.py

    step "Unit and end-to-end tests (expected: 20 passed)"
    python -m pytest -q tests
}

case "$MODE" in
test)
    check_and_test
    step "Quick run: one released graph per variant, bitcoin-alpha, eps = 2"
    python experiments/generate.py --datasets bitcoin-alpha --epsilons 2 --runs 1 \
        --out results/quick/graphs
    python experiments/evaluate.py --graphs results/quick/graphs \
        --out results/quick/metrics --datasets bitcoin-alpha
    step "Done: results/quick/metrics/summary.csv"
    ;;

reduced)
    check_and_test
    step "Experiment 1 (reduced): bitcoin-alpha and Wiki-Vote"
    python experiments/generate.py --datasets bitcoin-alpha wiki-vote --jobs "$JOBS"
    python experiments/evaluate.py --datasets bitcoin-alpha wiki-vote
    python experiments/plot_main.py

    step "Experiment 2 (reduced): appendix experiments on bitcoin-alpha"
    python experiments/exp_lambda.py --datasets bitcoin-alpha --runs 3 --no-plots \
        --output-dir results/appendix_E_lambda
    python experiments/exp_allocation.py --datasets bitcoin-alpha
    python experiments/exp_census_budget.py --project . \
        --dataset bitcoin-alpha=data/bitcoin_alpha.txt --out results/appendix_G_census_budget
    python experiments/exp_community_budget.py --project . \
        --dataset bitcoin-alpha=data/bitcoin_alpha.txt --out results/appendix_J_community_budget
    step "Done: results/metrics/summary.csv, results/figures/, results/appendix_*/"
    ;;

full)
    check_and_test
    step "Experiment 1 (full): four datasets, as in the paper"
    python experiments/generate.py --jobs "$JOBS"
    python experiments/evaluate.py
    python experiments/plot_main.py

    step "Experiment 2 (full): appendix experiments"
    python experiments/exp_lambda.py --runs 25 --no-plots --output-dir results/appendix_E_lambda
    python experiments/exp_allocation.py
    python experiments/exp_census_budget.py --project . \
        --dataset bitcoin-alpha=data/bitcoin_alpha.txt --dataset email-enron=data/Email-Enron.txt \
        --out results/appendix_G_census_budget
    python experiments/exp_community_budget.py --project . \
        --dataset bitcoin-alpha=data/bitcoin_alpha.txt --dataset email-enron=data/Email-Enron.txt \
        --out results/appendix_J_community_budget
    step "Done: results/metrics/summary.csv, results/figures/, results/appendix_*/"
    ;;

*)
    echo "usage: $0 {test|reduced|full}" >&2
    exit 2
    ;;
esac
