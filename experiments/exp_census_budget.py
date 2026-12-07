from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import inspect
import io
import json
import math
import platform
import random
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

DEFAULT_BETAS = [0.1, 0.2, 0.3, 0.5]
DEFAULT_EPSILONS = [2.0, 5.0]
REFERENCE_BETA = 0.1
BASE_SEED = 20261112
DEFAULT_OUTPUT_DIR = Path("resultados_epsilon0")

PRIVDG_STEPS = [
    "split_three_phase_budget(epsilon,",
    "derive_N(",
    "community_initialization_directed(",
    "community_adjustment_directed(",
    "comm_dict_to_lists(",
    "apply_laura_level(",
    "extract_inter_community_counts(",
    "reconnect_communities_havel_hakimi(",
    "degree_correction_coin_uniform_nodes(",
    "_rewire_isolated_nodes2(",
]

RAW_FIELDS = [
    "dataset", "epsilon", "run", "seed", "beta",
    "eps_comunidades", "eps_laura", "eps_reconstrucao", "eps0", "eps_matriz",
    "k_privado", "comunidades_com_censo", "lp_fallback",
    "rae_censo", "erro_rel_mutuos", "erro_rel_assim", "erro_rel_vazios",
    "sim", "js_out", "js_in", "erro_rel_arestas",
    "reciprocidade_liberada", "reciprocidade_original",
    "m_original", "m_liberado", "segundos",
]


def _as_int(x: str):
    try:
        return int(x)
    except ValueError:
        return x


def read_graph(path: Path):
    import networkx as nx

    G = nx.DiGraph()
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line[0] in "#%":
                continue
            parts = line.replace(",", " ").split()
            if len(parts) < 2:
                continue
            u, v = _as_int(parts[0]), _as_int(parts[1])
            if not isinstance(u, int) and not isinstance(v, int) and not G.number_of_nodes():
                continue
            if u != v:
                G.add_edge(u, v)
    return G


def graph_similarity(G, H) -> float:
    E = {(str(u), str(v)) for u, v in G.edges() if u != v}
    F = {(str(u), str(v)) for u, v in H.edges() if u != v}
    if not E and not F:
        return 1.0
    return 2.0 * len(E & F) / (len(E) + len(F))


def degree_js_divergence(degrees_a, degrees_b) -> float:
    ca, cb = Counter(degrees_a), Counter(degrees_b)
    kmax = max(max(ca, default=0), max(cb, default=0))
    p = np.array([ca.get(k, 0) for k in range(kmax + 1)], dtype=float)
    q = np.array([cb.get(k, 0) for k in range(kmax + 1)], dtype=float)
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)

    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def reciprocity(G) -> float:
    m = G.number_of_edges()
    if m == 0:
        return 0.0
    return sum(1 for u, v in G.edges() if G.has_edge(v, u)) / m


def census_errors(community_info):
    D = dE = dA = dM = NE = NA = NM = 0.0
    used = 0
    for c in community_info:
        true, noisy = c.get("true_census"), c.get("noisy_census_used")
        if true is None or noisy is None:
            continue
        ne, na, nm = (float(x) for x in true)
        if ne + na + nm == 0:
            continue
        re, ra, rm = (float(x) for x in noisy)
        D += ne + na + nm
        dE += abs(re - ne)
        dA += abs(ra - na)
        dM += abs(rm - nm)
        NE += ne
        NA += na
        NM += nm
        used += 1
    if used == 0:
        return dict(rae=float("nan"), m=float("nan"), a=float("nan"), e=float("nan"), n=0)

    def relative(d, n):
        return d / n if n > 0 else float("nan")

    return dict(rae=(dE + dA + dM) / D, m=relative(dM, NM), a=relative(dA, NA),
                e=relative(dE, NE), n=used)


class PrivDGSteps:
    def __init__(self, project: Path, degree_correction: bool, verbose: bool, skip_check: bool):
        project = project.resolve()
        if not (project / "pipeline.py").exists():
            sys.exit(f"nao achei pipeline.py em {project}. Use --projeto com a raiz do projeto.")
        sys.path.insert(0, str(project))

        import pipeline
        from community.community import community_initialization_directed, comm_dict_to_lists
        from community.community_adjustment import community_adjustment_directed
        from mechanism.exponential_subgraph import apply_laura_level
        from reconstruction.reconnect_communities import (
            extract_inter_community_counts, reconnect_communities_havel_hakimi, _rewire_isolated_nodes2)
        from reconstruction.degree_correction import degree_correction_coin_uniform_nodes
        from supernode_sizing import derive_N

        self.pipeline = pipeline
        self.pipeline_file = Path(inspect.getfile(pipeline))
        self.split = pipeline.split_three_phase_budget
        self.derive_N = derive_N
        self.init_communities = community_initialization_directed
        self.adjust_communities = community_adjustment_directed
        self.to_lists = comm_dict_to_lists
        self.laura = apply_laura_level
        self.inter_counts = extract_inter_community_counts
        self.havel_hakimi = reconnect_communities_havel_hakimi
        self.correct_degrees = degree_correction_coin_uniform_nodes
        self.rewire_isolated = _rewire_isolated_nodes2
        self.degree_correction = degree_correction
        self.verbose = verbose

        if "epsilon0_fraction" not in inspect.signature(apply_laura_level).parameters:
            sys.exit("apply_laura_level nao tem o parametro epsilon0_fraction")
        self._check_sequence(skip_check)

    def _check_sequence(self, skip: bool):
        source = inspect.getsource(self.pipeline.privDG)
        lines = [line.split("#", 1)[0] for line in source.splitlines()]
        code = "\n".join(lines)
        pos, missing = 0, []
        for step in PRIVDG_STEPS:
            i = code.find(step, pos)
            if i < 0:
                missing.append(step)
            else:
                pos = i + len(step)
        if missing:
            msg = ("O privDG em pipeline.py nao tem mais a sequencia de passos que este script "
                   f"reproduz. Passos nao encontrados (em ordem): {missing}")
            if skip:
                print("AVISO:", msg)
            else:
                sys.exit(msg + "\nSe a mudanca nao afeta o experimento, rode com --ignorar-checagem.")

    def run(self, G, epsilon: float, beta: float):
        buffer = io.StringIO()
        silence = contextlib.ExitStack()
        if not self.verbose:
            silence.enter_context(contextlib.redirect_stdout(buffer))
            silence.enter_context(contextlib.redirect_stderr(buffer))
        with silence:
            macro, internal = self.split(epsilon)
            out_target, in_target, N, n_s, m_hat = self.derive_N(G_orig=G, epsilon5=internal["epsilon5"])
            node_to_comm = self.init_communities(G, N, internal["epsilon1"])
            node_to_comm = self.adjust_communities(G, node_to_comm, internal["epsilon2"])
            partition = self.to_lists(node_to_comm)
            subgraphs, community_info = self.laura(
                G, partition, epsilon_total=internal["epsilon3"],
                use_rr_baseline=False, epsilon0_fraction=beta)
            counts = self.inter_counts(G, partition, internal["epsilon4"])
            H = self.havel_hakimi(subgraphs, partition, counts,
                                  out_target=out_target, in_target=in_target)
            if self.degree_correction:
                H = self.correct_degrees(H, G, None, out_target=out_target, in_target=in_target)
            H = self.rewire_isolated(H)
        return H, partition, community_info, macro, internal


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()[:16]


def run_key(dataset, epsilon, run, beta):
    return (dataset, f"{float(epsilon):.6g}", int(run), f"{float(beta):.6f}")


def completed_runs(file: Path) -> set:
    if not file.exists():
        return set()
    with open(file, newline="") as f:
        return {run_key(r["dataset"], r["epsilon"], r["run"], r["beta"]) for r in csv.DictReader(f)}


SUMMARY_METRICS = ["rae_censo", "erro_rel_mutuos", "erro_rel_assim", "sim", "js_out", "js_in",
                   "erro_rel_arestas", "reciprocidade_liberada", "k_privado"]
PAIRED_METRICS = ["rae_censo", "erro_rel_mutuos", "sim", "js_out", "js_in",
                  "erro_rel_arestas", "reciprocidade_liberada"]


def _t975(dof: int) -> float:
    table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
             8: 2.306, 9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131, 20: 2.086, 25: 2.060, 30: 2.042}
    if dof <= 0:
        return float("nan")
    if dof in table:
        return table[dof]
    return table[max(k for k in table if k < dof)] if dof < 30 else 1.96


def summarize(folder: Path):
    import pandas as pd

    files = sorted(folder.glob("raw_*.csv"))
    if not files:
        sys.exit(f"nenhum raw_*.csv em {folder}")
    df = pd.concat([pd.read_csv(a) for a in files], ignore_index=True)
    df["beta_r"] = df["beta"].round(6)
    rows = []
    for (ds, eps, beta), g in df.groupby(["dataset", "epsilon", "beta_r"]):
        row = {"dataset": ds, "epsilon": eps, "beta": beta, "n_runs": len(g)}
        for m in SUMMARY_METRICS:
            row[f"{m}_media"] = g[m].mean()
            row[f"{m}_dp"] = g[m].std(ddof=1) if len(g) > 1 else float("nan")
        base = df[(df.dataset == ds) & (df.epsilon == eps)
                  & (df.beta_r == round(REFERENCE_BETA, 6))].set_index("run")
        paired = g.set_index("run").join(base, rsuffix="_ref", how="inner")
        for m in PAIRED_METRICS:
            d = paired[m] - paired[f"{m}_ref"]
            n = len(d)
            row[f"{m}_dif_vs_010"] = d.mean() if n else float("nan")
            if n > 1:
                half = _t975(n - 1) * d.std(ddof=1) / math.sqrt(n)
                row[f"{m}_dif_ic95_inf"] = d.mean() - half
                row[f"{m}_dif_ic95_sup"] = d.mean() + half
            else:
                row[f"{m}_dif_ic95_inf"] = row[f"{m}_dif_ic95_sup"] = float("nan")
        rows.append(row)

    res = pd.DataFrame(rows).sort_values(["dataset", "epsilon", "beta"])
    res.to_csv(folder / "summary.csv", index=False)
    for (ds, eps), g in res.groupby(["dataset", "epsilon"]):
        g.to_csv(folder / f"{ds}_eps_{int(eps) if float(eps).is_integer() else eps}.csv", index=False)

    pd.set_option("display.width", 200)
    cols = ["dataset", "epsilon", "beta", "n_runs", "rae_censo_media", "erro_rel_mutuos_media",
            "sim_media", "js_out_media", "js_in_media", "erro_rel_arestas_media"]
    print(res[cols].round(4).to_string(index=False))
    print(f"\nResumo em {folder / 'summary.csv'}")


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", "--projeto", dest="projeto", type=Path, default=Path("."),
                    help="raiz do projeto, onde esta pipeline.py (padrao: pasta atual)")

    ap.add_argument("--dataset", action="append", default=[], metavar="NOME=CAMINHO")
    ap.add_argument("--epsilons", type=float, nargs="+", default=DEFAULT_EPSILONS)
    ap.add_argument("--betas", type=float, nargs="+", default=DEFAULT_BETAS,
                    help="valores de epsilon0_fraction (padrao: 0.1 0.2 0.3 0.5)")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--base-seed", "--semente-base", dest="semente_base", type=int, default=BASE_SEED)

    ap.add_argument("--out", "--saida", dest="saida", type=Path, default=DEFAULT_OUTPUT_DIR)

    ap.add_argument("--no-degree-correction", "--sem-correcao-graus", dest="sem_correcao_graus", action="store_true")

    ap.add_argument("--skip-check", "--ignorar-checagem", dest="ignorar_checagem", action="store_true",
                    help="roda mesmo se a sequencia de passos do privDG tiver mudado")

    ap.add_argument("--verbose", action="store_true", help="mostra a saida do pipeline")
    ap.add_argument("--summarize", "--resumir", dest="resumir", action="store_true")
    args = ap.parse_args()

    output_dir = args.saida.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.resumir:
        summarize(output_dir)
        return
    if not args.dataset:
        ap.error("informe pelo menos um --dataset (ou use --resumir)")
    for b in args.betas:
        if not 0 < b < 1:
            ap.error(f"beta deve estar em (0, 1): {b}")
    if not any(abs(b - REFERENCE_BETA) < 1e-9 for b in args.betas):
        print(f"AVISO: beta = {REFERENCE_BETA} nao esta na grade; o resumo nao tera diferencas pareadas.")

    datasets = []
    for item in args.dataset:
        if "=" not in item:
            ap.error(f"--dataset deve ser NOME=CAMINHO: {item}")
        name, path = item.split("=", 1)
        path = Path(path).resolve()
        if not path.exists():
            ap.error(f"arquivo nao encontrado: {path}")
        datasets.append((name, path))

    privdg = PrivDGSteps(args.projeto, not args.sem_correcao_graus, args.verbose, args.ignorar_checagem)
    macro1, _ = privdg.split(1.0)
    phase_split = (macro1["epsilon_comm"], macro1["epsilon_intra"], macro1["epsilon_recon"])
    print(f"PrivDG: {privdg.pipeline_file}")
    print(f"  divisao entre fases (do projeto): {tuple(round(x, 4) for x in phase_split)}")
    print(f"  correcao de graus: {'sim' if privdg.degree_correction else 'nao'}")

    for name, path in datasets:
        G = read_graph(path)
        n, m = G.number_of_nodes(), G.number_of_edges()
        print(f"\n== {name}: n = {n}, m = {m}  ({path})")
        nodes = list(G.nodes())
        labels = {str(x) for x in nodes}
        out_orig = [d for _, d in G.out_degree(nodes)]
        in_orig = [d for _, d in G.in_degree(nodes)]
        original_reciprocity = reciprocity(G)

        raw_file = output_dir / f"raw_{name}.csv"
        done = completed_runs(raw_file)
        is_new = not raw_file.exists()
        manifest = {
            "dataset": name, "arquivo": str(path), "sha256_arquivo": sha256(path), "n": n, "m": m,
            "pipeline": str(privdg.pipeline_file), "sha256_pipeline": sha256(privdg.pipeline_file),
            "divisao_fases": phase_split, "correcao_graus": privdg.degree_correction,
            "betas": args.betas, "epsilons": args.epsilons, "runs": args.runs,
            "semente_base": args.semente_base, "python": platform.python_version(),
            "inicio": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        manifest_file = output_dir / f"manifesto_{name}.json"
        if manifest_file.exists() and done:
            previous = json.loads(manifest_file.read_text())
            for k in ("sha256_arquivo", "sha256_pipeline", "correcao_graus", "semente_base"):
                if previous.get(k) != manifest[k]:
                    sys.exit(f"{manifest_file}: '{k}' mudou desde a execucao anterior "
                             f"({previous.get(k)} -> {manifest[k]}). Use outra --saida.")
        manifest_file.write_text(json.dumps(manifest, indent=2))

        with open(raw_file, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=RAW_FIELDS)
            if is_new:
                w.writeheader()
            total = len(args.epsilons) * args.runs * len(args.betas)
            i = 0
            for ie, eps in enumerate(args.epsilons):
                for run in range(1, args.runs + 1):
                    seed = args.semente_base + 100_000 * ie + run
                    for beta in args.betas:
                        i += 1
                        if run_key(name, eps, run, beta) in done:
                            continue
                        random.seed(seed)
                        np.random.seed(seed % (2**32 - 1))
                        t0 = time.time()
                        H, partition, info, macro, internal = privdg.run(G, eps, beta)
                        elapsed = time.time() - t0

                        eps2 = internal["epsilon3"]
                        eps0_used = {round(float(c["epsilon0"]), 12) for c in info if c.get("epsilon0") is not None}
                        if eps0_used != {round(beta * eps2, 12)}:
                            raise RuntimeError(f"o LAURA usou eps0 = {eps0_used}, esperado {beta * eps2}")

                        shared = sum(1 for x in H.nodes() if str(x) in labels)
                        if H.number_of_nodes() and shared / H.number_of_nodes() < 0.99:
                            raise RuntimeError("os nos do grafo liberado nao tem os rotulos do original")

                        ce = census_errors(info)
                        H.add_nodes_from(nodes)
                        js_out = degree_js_divergence(out_orig, [d for _, d in H.out_degree(nodes)])
                        js_in = degree_js_divergence(in_orig, [d for _, d in H.in_degree(nodes)])
                        row = {
                            "dataset": name, "epsilon": eps, "run": run, "seed": seed, "beta": round(beta, 6),
                            "eps_comunidades": macro["epsilon_comm"], "eps_laura": eps2,
                            "eps_reconstrucao": macro["epsilon_recon"],
                            "eps0": beta * eps2, "eps_matriz": eps2 - beta * eps2,
                            "k_privado": len(partition), "comunidades_com_censo": ce["n"],
                            "lp_fallback": sum(1 for c in info if c.get("used_fallback_rr")),
                            "rae_censo": ce["rae"], "erro_rel_mutuos": ce["m"],
                            "erro_rel_assim": ce["a"], "erro_rel_vazios": ce["e"],
                            "sim": graph_similarity(G, H), "js_out": js_out, "js_in": js_in,
                            "erro_rel_arestas": abs(H.number_of_edges() - m) / m,
                            "reciprocidade_liberada": reciprocity(H),
                            "reciprocidade_original": original_reciprocity,
                            "m_original": m, "m_liberado": H.number_of_edges(), "segundos": round(elapsed, 2),
                        }
                        w.writerow(row)
                        f.flush()
                        print(f"   [{i}/{total}] eps={eps:g} run={run} beta={beta:.2f}  "
                              f"RAEcenso={ce['rae']:.2e}  errM={ce['m']:.3f}  Sim={row['sim']:.4f}  "
                              f"JSout={js_out:.4f}  JSin={js_in:.4f}  ({elapsed:.1f}s)")

    summarize(output_dir)


if __name__ == "__main__":
    main()