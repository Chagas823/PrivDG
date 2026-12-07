from __future__ import annotations

import argparse
import csv
import math
import statistics
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(ROOT))
# Bug fix: these must be tuples (trailing comma); a bare string was iterated
# character by character and the dataset was never found.
DATASET_CANDIDATES = {
    "bitcoin-alpha": ("bitcoin_alpha.txt",),
    "wiki-vote": ("Wiki-Vote.txt",),
    "email-enron": ("Email-Enron.txt",),
    "p2p-gnutella30": ("p2p-Gnutella30.txt",),
}
DEFAULT_EPSILONS = (1.0, 2.0, 5.0, 10.0)
DEFAULT_LAMBDAS = (0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0)
REFERENCE_LAMBDA = 1.0
EPS0_FRACTION = 0.1
STATES = ("00", "01", "10", "11")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/appendix_E_lambda"))
    parser.add_argument("--datasets", nargs="+", choices=DATASET_CANDIDATES.keys(),
                        default=["bitcoin-alpha", "wiki-vote", "email-enron", "p2p-gnutella30"])
    parser.add_argument("--epsilons", nargs="+", type=float, default=DEFAULT_EPSILONS)
    parser.add_argument("--lambdas", nargs="+", type=float, default=DEFAULT_LAMBDAS)
    parser.add_argument("--runs", type=int, default=None,
                        help="Por padrao: 3 em nova execucao; todas se usar --from-csv.")
    parser.add_argument("--seed", type=int, default=20261108)
    parser.add_argument("--epsilon0-fraction", type=float, default=EPS0_FRACTION)
    parser.add_argument("--reference-lambda", type=float, default=REFERENCE_LAMBDA,
                        help="1 = sem peso adicional no termo das diades vazias.")
    parser.add_argument("--license-file", type=str, default=None)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--from-csv", type=Path, metavar="MATRICES_CSV",
                        help="Reutiliza matrizes anteriores (kind=true/noisy), sem Gurobi.")
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def get_dataset_path(data_dir: Path, dataset: str) -> Path:
    for name in DATASET_CANDIDATES[dataset]:
        candidate = data_dir / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Dataset {dataset} ausente em {data_dir}. "
        f"Nomes aceitos: {DATASET_CANDIDATES[dataset]}"
    )


def count_census(path: Path):
    import networkx as nx
    from mechanism.dyads import Census
    G = nx.read_edgelist(path, nodetype=int, create_using=nx.DiGraph(), data=False)
    G.remove_edges_from(list(nx.selfloop_edges(G)))
    n, m = G.number_of_nodes(), G.number_of_edges()
    if n < 2:
        raise ValueError(f"Grafo muito pequeno: {path}")
    mutual = sum(1 for u, v in G.edges() if u < v and G.has_edge(v, u))
    asym = m - 2 * mutual
    empty = n * (n - 1) // 2 - asym - mutual
    if empty < 0:
        raise AssertionError(f"Censo invalido: {path}")
    return Census(n_empty=empty, n_asym=asym, n_mutual=mutual), n, m


def rng_for(seed: int, dataset: str, epsilon: float, run: int) -> np.random.Generator:
    token = f"{seed}|{dataset}|{epsilon:.12g}|{run}".encode("utf-8")
    return np.random.default_rng(zlib.crc32(token) & 0xffffffff)


def errors(P: np.ndarray, P_ref: np.ndarray) -> tuple[float, float]:
    P = np.asarray(P, dtype=float)
    P_ref = np.asarray(P_ref, dtype=float)
    if P.shape != (4, 4) or P_ref.shape != (4, 4):
        raise ValueError("Matrizes de transicao devem ter dimensao 4x4")
    delta = P - P_ref
    return float(np.abs(delta).mean()), float(np.square(delta).mean())


def check_matrix(P: np.ndarray) -> np.ndarray:
    P = np.asarray(P, dtype=float)
    if P.shape != (4, 4) or not np.all(np.isfinite(P)):
        raise ValueError("Matriz invalida (forma, NaN ou infinito)")
    if not np.allclose(P.sum(axis=1), 1.0, rtol=0, atol=1e-5):
        raise ValueError("Matriz nao e estocastica por linha")
    if P.min() < -1e-5:
        raise ValueError("Matriz com probabilidades negativas")
    return P


def solve(census: tuple[int, int, int], epsilon_prime: float, lam: float, env):
    from mechanism.calibration import solve_calibration_gurobi
    result = solve_calibration_gurobi(census, epsilon=epsilon_prime, lam=lam, env=env)
    if result.status != "optimal":
        raise RuntimeError(f"Calibracao nao otima: status={result.status}, eps'={epsilon_prime}, "
                           f"lambda={lam}, census={census}")
    return check_matrix(result.P)


def matrix_record(dataset: str, eps: float, lam: float, run: int,
                  kind: str, census: tuple, P: np.ndarray) -> dict:
    row = {"dataset": dataset, "epsilon": eps, "lambda": lam,
           "run": run, "kind": kind,
           "N_E": census[0], "N_A": census[1], "N_M": census[2]}
    row.update({f"p_{a}_{b}": float(P[i, j])
                for i, a in enumerate(STATES) for j, b in enumerate(STATES)})
    return row


def new_comparison(dataset: str, eps: float, eps0_fraction: float,
                   lam: float, run: int, ref_lambda: float,
                   true_census: tuple, noisy_census: tuple,
                   P: np.ndarray, P_ref: np.ndarray) -> dict:
    mae, mse = errors(P, P_ref)
    return {
        "dataset": dataset, "epsilon": eps,
        "epsilon0": eps * eps0_fraction,
        "epsilon_prime": eps * (1 - eps0_fraction),
        "reference_lambda": ref_lambda,
        "lambda": lam, "run": run,
        "N_E": true_census[0], "N_A": true_census[1], "N_M": true_census[2],
        "noisy_N_E": noisy_census[0],
        "noisy_N_A": noisy_census[1],
        "noisy_N_M": noisy_census[2],
        "mae": mae, "mse": mse,
    }


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Nenhum resultado para salvar em {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(raw: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in raw:
        groups[(row["dataset"], float(row["epsilon"]), float(row["lambda"]))].append(row)
    summary = []
    for (dataset, eps, lam), rows in sorted(groups.items()):
        record = {"dataset": dataset, "epsilon": eps, "lambda": lam,
                  "reference_lambda": rows[0]["reference_lambda"],
                  "runs": len(rows)}
        for metric in ("mae", "mse"):
            vals = [float(row[metric]) for row in rows]
            record[f"{metric}_mean"] = statistics.mean(vals)
            record[f"{metric}_std"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
        summary.append(record)
    return summary


def make_plots(summary: list[dict], out: Path, datasets: list[str],
               epsilons: list[float], lambdas: list[float], ref_lambda: float) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib ausente: CSVs salvos sem figuras.")
        return

    for eps in epsilons:
        for metric, ylabel in (("mae", "Mean absolute error (MAE)"),
                              ("mse", "Mean squared error (MSE)")):
            fig, ax = plt.subplots(figsize=(7.8, 4.9))
            for dataset in datasets:
                filtered = sorted((row for row in summary
                                   if row["dataset"] == dataset and float(row["epsilon"]) == eps),
                                  key=lambda row: float(row["lambda"]))
                if not filtered:
                    continue
                xs = [float(row["lambda"]) for row in filtered]
                ys = [float(row[f"{metric}_mean"]) for row in filtered]
                sd = [float(row[f"{metric}_std"]) for row in filtered]
                ax.errorbar(xs, ys, yerr=sd, marker="o", linewidth=1.4,
                            capsize=2.5, label=dataset.replace("_", "-"))
            ax.axvline(ref_lambda, linestyle=":", linewidth=1.2, alpha=0.7,
                       color="gray")
            ax.set_xscale("log")
            ax.set_xticks(lambdas)
            ax.set_xticklabels([f"{x:g}" for x in lambdas])
            ax.set_xlabel(r"$\lambda$ (noisy census)")
            ax.set_ylabel(ylabel + " across 16 transition probabilities")
            ax.set_title(f"$\\varepsilon$ = {eps:g} | Reference: original census, "
                         f"$\\lambda$ = {ref_lambda:g}")
            ax.set_ylim(bottom=0)
            ax.grid(True, alpha=0.2)
            ax.legend(loc="upper right")
            fig.tight_layout()
            path = out / f"epsilon_{eps:g}_{metric}.png"
            fig.savefig(path, dpi=180)
            plt.close(fig)
            print(f"  figura: {path.name}")


def reuse_csv(path: Path, args: argparse.Namespace,
              datasets: list[str], epsilons: list[float], lambdas: list[float]):
    with path.open(newline="", encoding="utf-8") as fh:
        source = list(csv.DictReader(fh))
    if not source:
        raise ValueError(f"Arquivo de matrizes vazio: {path}")

    selected_ds, selected_eps, selected_lam = set(datasets), set(epsilons), set(lambdas)
    refs = {}
    noisy = []
    for row in source:
        ds, eps, lam = row["dataset"], float(row["epsilon"]), float(row["lambda"])
        if ds not in selected_ds or eps not in selected_eps:
            continue
        run, kind = int(row["run"]), row["kind"]
        P = check_matrix([[float(row[f"p_{a}_{b}"]) for b in STATES] for a in STATES])
        census = tuple(int(float(row[col])) for col in ("N_E", "N_A", "N_M"))
        if kind in ("true", "reference") and run == 0 and math.isclose(lam, args.reference_lambda,
                                                                       abs_tol=1e-12):
            key = (ds, eps)
            if key in refs and not np.allclose(refs[key][0], P, atol=1e-10):
                raise ValueError(f"Mais de uma matriz de referencia distinta para {key}")
            refs[key] = (P, census)
        elif kind == "noisy" and lam in selected_lam and (args.runs is None or run <= args.runs):
            noisy.append((ds, eps, lam, run, census, P))

    required = {(ds, eps) for ds in datasets for eps in epsilons}
    missing = required - set(refs)
    if missing:
        raise ValueError(f"Nao encontrei referencia true com lambda={args.reference_lambda} "
                         f"para {sorted(missing)} no CSV. Execute normalmente para calcular.")
    if not noisy:
        raise ValueError("Nenhuma matriz ruidosa compativel encontrada no CSV")

    matrix_rows = [matrix_record(ds, eps, args.reference_lambda, 0, "reference", census, P)
                   for (ds, eps), (P, census) in sorted(refs.items())]
    raw = []
    for ds, eps, lam, run, noisy_census, P in sorted(noisy, key=lambda x: x[:4]):
        P_ref, true_census = refs[(ds, eps)]
        raw.append(new_comparison(ds, eps, args.epsilon0_fraction, lam, run,
                                  args.reference_lambda, true_census, noisy_census, P, P_ref))
        matrix_rows.append(matrix_record(ds, eps, lam, run, "noisy", noisy_census, P))
    return raw, matrix_rows


def run_experiment(args: argparse.Namespace, datasets: list[str],
                   epsilons: list[float], lambdas: list[float]):
    from mechanism.mechanism import noisy_census
    import gurobipy as gp
    paths = {ds: get_dataset_path(resolve(args.data_dir), ds) for ds in datasets}
    runs = args.runs if args.runs is not None else 3
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    if args.license_file:
        env.readParams(args.license_file)
    env.start()
    raw = []
    matrix_rows = []
    try:
        for ds, path in paths.items():
            true_census, n, m = count_census(path)
            original = true_census.as_tuple()
            print(f"\n{ds}: {n} nos, {m} arestas, censo={original}", flush=True)
            for eps in epsilons:
                eps0 = args.epsilon0_fraction * eps
                eps_prime = eps - eps0
                P_ref = solve(original, eps_prime, args.reference_lambda, env)
                matrix_rows.append(matrix_record(ds, eps, args.reference_lambda, 0,
                                                 "reference", original, P_ref))
                print(f"  epsilon={eps:g}, referencia: lambda={args.reference_lambda:g}", flush=True)
                for run in range(1, runs + 1):
                    rng = rng_for(args.seed, ds, eps, run)
                    noisy_tuple = tuple(int(x) for x in noisy_census(
                        true_census, eps0, true_census.n_dyads, rng))
                    if min(noisy_tuple) < 0 or sum(noisy_tuple) != true_census.n_dyads:
                        raise AssertionError("Censo ruidoso invalido")
                    for lam in lambdas:
                        P_noisy = solve(noisy_tuple, eps_prime, lam, env)
                        raw.append(new_comparison(ds, eps, args.epsilon0_fraction,
                                                  lam, run, args.reference_lambda,
                                                  original, noisy_tuple, P_noisy, P_ref))
                        matrix_rows.append(matrix_record(ds, eps, lam, run,
                                                         "noisy", noisy_tuple, P_noisy))
                    print(f"    execucao {run}/{runs}, censo ruidoso={noisy_tuple}", flush=True)
    finally:
        env.close()
    return raw, matrix_rows


def main() -> None:
    args = arguments()
    if args.runs is not None and args.runs < 1:
        raise SystemExit("--runs deve ser >= 1")
    if not 0 < args.epsilon0_fraction < 1:
        raise SystemExit("--epsilon0-fraction deve pertencer a (0,1)")
    if args.reference_lambda <= 0 or not math.isfinite(args.reference_lambda):
        raise SystemExit("A referencia neste experimento requer lambda positivo; padrao = 1")
    datasets = list(dict.fromkeys(args.datasets))
    epsilons = sorted(set(args.epsilons))
    lambdas = sorted(set(args.lambdas))
    if any(not math.isfinite(x) or x <= 0 for x in epsilons + lambdas):
        raise SystemExit("Epsilons e lambdas avaliados devem ser positivos e finitos")
    output_dir = resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.from_csv:
        print("Reutilizando matrizes existentes; Gurobi nao sera chamado.")
        raw, matrices = reuse_csv(resolve(args.from_csv), args, datasets, epsilons, lambdas)
    else:
        raw, matrices = run_experiment(args, datasets, epsilons, lambdas)
    summary = aggregate(raw)
    save_csv(output_dir / "raw_distances.csv", raw)
    save_csv(output_dir / "summary_distances.csv", summary)
    save_csv(output_dir / "matrices.csv", matrices)
    print(f"\nSaidas: {output_dir}")
    print(f"{len(raw)} comparacoes; {len(summary)} combinacoes dataset/epsilon/lambda")
    if not args.no_plots:
        make_plots(summary, output_dir, datasets, epsilons, lambdas, args.reference_lambda)


if __name__ == "__main__":
    main()