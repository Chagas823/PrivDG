from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import importlib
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

DEFAULT_ALPHAS = [1 / 12, 1 / 6, 1 / 4, 1 / 3, 1 / 2, 2 / 3]
DEFAULT_EPSILONS = [2.0, 5.0]
REFERENCE_ALPHA = 0.25
REMAINDER_RATIO = (0.25, 0.50)
BASE_SEED = 20261112
LEIDEN_REFERENCE_SEEDS = [0, 1, 2, 3, 4]
DEFAULT_OUTPUT_DIR = Path("resultados")

RAW_FIELDS = [
    "dataset", "epsilon", "run", "seed", "alpha",
    "eps_comunidades", "eps_laura", "eps_reconstrucao",
    "N", "k_privado", "k_leiden",
    "nmi", "modularidade_privada", "modularidade_leiden",
    "sim", "js_out", "js_in", "erro_rel_arestas",
    "m_original", "m_liberado", "n_liberado", "segundos",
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


def membership(node_to_community: dict, nodes: list) -> list[int]:
    ids, out = {}, []
    for node in nodes:
        c = node_to_community[node]
        out.append(ids.setdefault(c, len(ids)))
    return out


def enable_seeding():
    import leidenalg

    if getattr(np.random.default_rng, "_seeded", False):
        return
    original_rng = np.random.default_rng
    original_find_partition = leidenalg.find_partition

    def default_rng(seed=None):
        if seed is None:
            seed = int(np.random.randint(0, 2**31 - 1))
        return original_rng(seed)

    def find_partition(*args, seed=None, **kwargs):
        if seed is None:
            seed = int(np.random.randint(0, 2**31 - 1))
        return original_find_partition(*args, seed=seed, **kwargs)

    default_rng._seeded = True
    np.random.default_rng = default_rng
    leidenalg.find_partition = find_partition


def set_seed(seed: int):
    np.random.seed(seed % (2**32 - 1))
    random.seed(seed)


class Capture:

    def __init__(self):
        self.clear()

    def clear(self):
        self.partition = None
        self.n_adjustments = 0
        self.N = None
        self.macro = None


def _replace_in_all_modules(original, new):
    replacements = 0
    for mod in list(sys.modules.values()):
        d = getattr(mod, "__dict__", None)
        if not d:
            continue
        for name, value in list(d.items()):
            if value is original:
                setattr(mod, name, new)
                replacements += 1
    return replacements


def _replicate_budget_split(epsilon, fractions):
    e_comm, e_intra, e_recon = (epsilon * f for f in fractions)
    internal = {
        "epsilon1": e_comm / 2.0,
        "epsilon2": e_comm / 2.0,
        "epsilon3": e_intra,
        "epsilon4": e_recon / 2.0,
        "epsilon5": e_recon / 2.0,
    }
    macro = {"epsilon_comm": e_comm, "epsilon_intra": e_intra, "epsilon_recon": e_recon}
    return macro, internal


class PrivDG:
    def __init__(self, project: Path, module: str, degree_correction: bool, verbose: bool):
        project = project.resolve()
        if not project.is_dir():
            sys.exit(f"--projeto nao existe: {project}")
        sys.path.insert(0, str(project))
        enable_seeding()
        self.pipeline = importlib.import_module(module)
        self.pipeline_file = Path(inspect.getfile(self.pipeline))
        if not hasattr(self.pipeline, "privDG"):
            sys.exit(f"{self.pipeline_file} nao define privDG")
        self.degree_correction = degree_correction
        self.verbose = verbose
        self.capture = Capture()
        self.current_fractions = None
        self.accepts_fractions = "fractions" in inspect.signature(self.pipeline.privDG).parameters

        self._wrap_adjustment()
        self._wrap_budget_split()
        self._wrap_derive_N()

    def _wrap_adjustment(self):
        try:
            mod = importlib.import_module("community.community_adjustment")
            original = mod.community_adjustment_directed
        except (ImportError, AttributeError):
            original = getattr(self.pipeline, "community_adjustment_directed", None)
        if original is None:
            sys.exit("Nao achei community_adjustment_directed (community/community_adjustment.py). "
                     "Ela e usada para capturar a particao privada.")
        capture = self.capture

        def adjustment(*args, **kwargs):
            result = original(*args, **kwargs)
            capture.partition = dict(result)
            capture.n_adjustments += 1
            return result

        _replace_in_all_modules(original, adjustment)

    def _wrap_budget_split(self):
        original = getattr(self.pipeline, "split_three_phase_budget", None)
        if original is None:
            sys.exit(f"{self.pipeline_file} nao define split_three_phase_budget")
        capture, owner = self.capture, self

        if self.accepts_fractions:
            def budget_split(epsilon, *args, **kwargs):
                macro, internal = original(epsilon, *args, **kwargs)
                capture.macro = dict(macro)
                return macro, internal
        else:
            def budget_split(epsilon, *args, **kwargs):
                macro, internal = _replicate_budget_split(epsilon, owner.current_fractions)
                capture.macro = dict(macro)
                return macro, internal

        _replace_in_all_modules(original, budget_split)

    def _wrap_derive_N(self):
        try:
            mod = importlib.import_module("supernode_sizing")
            original = mod.derive_N
        except (ImportError, AttributeError):
            return
        capture = self.capture

        def derive_N(*args, **kwargs):
            r = original(*args, **kwargs)
            if isinstance(r, tuple) and len(r) >= 3 and isinstance(r[2], (int, np.integer)):
                capture.N = int(r[2])
            return r

        _replace_in_all_modules(original, derive_N)

    def run(self, G, epsilon: float, fractions: tuple[float, float, float]):
        import networkx as nx

        self.capture.clear()
        self.current_fractions = fractions
        kwargs = dict(apply_degree_correction=self.degree_correction)
        if self.accepts_fractions:
            kwargs["fractions"] = fractions
        buffer = io.StringIO()
        with contextlib.redirect_stdout(sys.stdout if self.verbose else buffer):
            r = self.pipeline.privDG(G.copy(), epsilon, self.verbose, **kwargs)

        H = r
        if isinstance(r, (tuple, list)):
            H = next((x for x in r if isinstance(x, nx.DiGraph)), None)
        if not isinstance(H, nx.DiGraph):
            raise RuntimeError(f"privDG devolveu {type(r)}; esperava um nx.DiGraph")

        if self.capture.macro is None:
            raise RuntimeError("privDG nao chamou split_three_phase_budget")
        expected = [epsilon * f for f in fractions]
        used = [self.capture.macro["epsilon_comm"], self.capture.macro["epsilon_intra"],
                self.capture.macro["epsilon_recon"]]
        if any(abs(a - b) > 1e-9 for a, b in zip(expected, used)):
            raise RuntimeError(f"divisao usada {used} difere da pedida {expected}")
        if self.capture.partition is None:
            raise RuntimeError("privDG nao chamou community_adjustment_directed")
        if self.capture.n_adjustments != 1:
            raise RuntimeError(
                f"community_adjustment_directed foi chamada {self.capture.n_adjustments} vezes")
        return H, self.capture.partition, self.capture.N, used


def to_igraph(G, nodes):
    import igraph as ig

    idx = {n: i for i, n in enumerate(nodes)}
    g = ig.Graph(n=len(nodes), directed=True)
    g.add_edges([(idx[u], idx[v]) for u, v in G.edges()])
    return g


def leiden_reference(G, nodes, g):
    import igraph as ig
    import leidenalg

    parts = [leidenalg.find_partition(g, leidenalg.ModularityVertexPartition, seed=s).membership
             for s in LEIDEN_REFERENCE_SEEDS]
    ref = parts[0]
    stability = [ig.compare_communities(ref, p, method="nmi") for p in parts[1:]]
    return {
        "membership": ref,
        "k": len(set(ref)),
        "modularidade": g.modularity(ref, directed=True),
        "nmi_leiden_vs_leiden_media": float(np.mean(stability)) if stability else float("nan"),
        "nmi_leiden_vs_leiden_min": float(np.min(stability)) if stability else float("nan"),
    }


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()[:16]


def run_key(dataset, epsilon, run, alpha):
    return (dataset, f"{float(epsilon):.6g}", int(run), f"{float(alpha):.6f}")


def completed_runs(file: Path) -> set:
    if not file.exists():
        return set()
    with open(file, newline="") as f:
        return {run_key(r["dataset"], r["epsilon"], r["run"], r["alpha"]) for r in csv.DictReader(f)}


def fractions_for(alpha: float) -> tuple[float, float, float]:
    a, b = REMAINDER_RATIO
    remainder = 1.0 - alpha
    return (alpha, remainder * a / (a + b), remainder * b / (a + b))


SUMMARY_METRICS = ["nmi", "modularidade_privada", "sim", "js_out", "js_in", "erro_rel_arestas", "k_privado", "N"]


def _t975(dof: int) -> float:
    table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
             8: 2.306, 9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131, 20: 2.086, 25: 2.060, 30: 2.042}
    if dof <= 0:
        return float("nan")
    if dof in table:
        return table[dof]
    smaller = [k for k in table if k < dof]
    return table[max(smaller)] if dof < 30 else 1.96


def summarize(folder: Path):
    import pandas as pd

    files = sorted(folder.glob("raw_*.csv"))
    if not files:
        sys.exit(f"nenhum raw_*.csv em {folder}")
    df = pd.concat([pd.read_csv(a) for a in files], ignore_index=True)
    df["alpha_r"] = df["alpha"].round(6)
    groups = df.groupby(["dataset", "epsilon", "alpha_r"])

    rows = []
    for (ds, eps, alpha), g in groups:
        row = {"dataset": ds, "epsilon": eps, "alpha": alpha, "n_runs": len(g)}
        for m in SUMMARY_METRICS:
            row[f"{m}_media"] = g[m].mean()
            row[f"{m}_dp"] = g[m].std(ddof=1) if len(g) > 1 else float("nan")
        base = df[(df.dataset == ds) & (df.epsilon == eps)
                  & (df.alpha_r == round(REFERENCE_ALPHA, 6))].set_index("run")
        paired = g.set_index("run").join(base, rsuffix="_ref", how="inner")
        for m in ["nmi", "sim", "js_out", "js_in"]:
            d = paired[m] - paired[f"{m}_ref"]
            n = len(d)
            row[f"{m}_dif_vs_025"] = d.mean() if n else float("nan")
            if n > 1:
                half = _t975(n - 1) * d.std(ddof=1) / math.sqrt(n)
                row[f"{m}_dif_ic95_inf"] = d.mean() - half
                row[f"{m}_dif_ic95_sup"] = d.mean() + half
            else:
                row[f"{m}_dif_ic95_inf"] = row[f"{m}_dif_ic95_sup"] = float("nan")
        rows.append(row)

    res = pd.DataFrame(rows).sort_values(["dataset", "epsilon", "alpha"])
    res.to_csv(folder / "summary.csv", index=False)

    for (ds, eps), g in res.groupby(["dataset", "epsilon"]):
        g.to_csv(folder / f"{ds}_eps_{int(eps) if float(eps).is_integer() else eps}.csv", index=False)

    pd.set_option("display.width", 200)
    cols = ["dataset", "epsilon", "alpha", "n_runs", "nmi_media", "sim_media", "js_out_media", "js_in_media"]
    print(res[cols].round(4).to_string(index=False))
    print(f"\nResumo em {folder / 'summary.csv'}")


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", "--projeto", dest="projeto", type=Path, help="raiz do projeto PrivDG (onde estao pipeline.py, community/ ...)")
    ap.add_argument("--module", "--modulo", dest="modulo", default="pipeline", help="modulo que define privDG (padrao: pipeline)")
    ap.add_argument("--dataset", action="append", default=[], metavar="NOME=CAMINHO",
                    help="pode repetir; ex.: bitcoin=dados/bitcoin.txt")
    ap.add_argument("--epsilons", type=float, nargs="+", default=DEFAULT_EPSILONS)
    ap.add_argument("--alphas", type=float, nargs="+", default=DEFAULT_ALPHAS)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--base-seed", "--semente-base", dest="semente_base", type=int, default=BASE_SEED)

    ap.add_argument("--out", "--saida", dest="saida", type=Path, default=DEFAULT_OUTPUT_DIR)
    ap.add_argument("--no-degree-correction", "--sem-correcao-graus", dest="sem_correcao_graus", action="store_true",
        help="roda a variante sem correcao de graus (o padrao e com, como no artigo)")
    ap.add_argument("--verbose", action="store_true", help="mostra a saida do privDG")
    ap.add_argument("--summarize", "--resumir", dest="resumir", action="store_true", help="so junta os raw_*.csv em summary.csv")
    args = ap.parse_args()

    output_dir = args.saida.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.resumir:
        summarize(output_dir)
        return

    if not args.projeto or not args.dataset:
        ap.error("informe --projeto e pelo menos um --dataset (ou use --resumir)")
    for a in args.alphas:
        if not 0 < a < 1:
            ap.error(f"alpha deve estar em (0, 1): {a}")
    if not any(abs(a - REFERENCE_ALPHA) < 1e-9 for a in args.alphas):
        print(f"AVISO: alpha = {REFERENCE_ALPHA} (divisao adotada) nao esta na grade; "
              "as diferencas pareadas do resumo ficarao vazias.")

    datasets = []
    for item in args.dataset:
        if "=" not in item:
            ap.error(f"--dataset deve ser NOME=CAMINHO: {item}")
        name, path = item.split("=", 1)
        path = Path(path).resolve()
        if not path.exists():
            ap.error(f"arquivo nao encontrado: {path}")
        datasets.append((name, path))

    privdg = PrivDG(args.projeto, args.modulo, not args.sem_correcao_graus, args.verbose)
    print(f"PrivDG: {privdg.pipeline_file}  (fractions no privDG: "
          f"{'sim' if privdg.accepts_fractions else 'nao, divisao imposta pelo script'}; "
          f"correcao de graus: {'sim' if privdg.degree_correction else 'nao'})")

    import igraph as ig
    import leidenalg
    import networkx as nx

    for name, path in datasets:
        G = read_graph(path)
        n, m = G.number_of_nodes(), G.number_of_edges()
        print(f"\n== {name}: n = {n}, m = {m}  ({path})")

        nodes = list(G.nodes())
        g_orig = to_igraph(G, nodes)
        out_orig = [d for _, d in G.out_degree(nodes)]
        in_orig = [d for _, d in G.in_degree(nodes)]

        ref = leiden_reference(G, nodes, g_orig)
        ref_file = output_dir / f"referencia_{name}.json"
        ref_file.write_text(json.dumps({k: v for k, v in ref.items() if k != "membership"}
                                       | {"dataset": name, "n": n, "m": m,
                                          "sementes_leiden": LEIDEN_REFERENCE_SEEDS}, indent=2))
        print(f"   Leiden nao privado: k = {ref['k']}, Q = {ref['modularidade']:.3f}, "
              f"NMI entre sementes do Leiden = {ref['nmi_leiden_vs_leiden_media']:.3f}")

        raw_file = output_dir / f"raw_{name}.csv"
        done = completed_runs(raw_file)
        is_new = not raw_file.exists()
        manifest = {
            "dataset": name, "arquivo": str(path), "sha256_arquivo": sha256(path),
            "n": n, "m": m, "pipeline": str(privdg.pipeline_file),
            "sha256_pipeline": sha256(privdg.pipeline_file),
            "fractions_no_privDG": privdg.accepts_fractions,
            "correcao_graus": privdg.degree_correction,
            "alphas": args.alphas, "epsilons": args.epsilons, "runs": args.runs,
            "proporcao_resto_laura_reconstrucao": REMAINDER_RATIO,
            "semente_base": args.semente_base,
            "python": platform.python_version(),
            "versoes": {"numpy": np.__version__, "networkx": nx.__version__,
                        "igraph": ig.__version__,
                        "leidenalg": getattr(leidenalg, "__version__", getattr(leidenalg, "version", "?"))},
            "inicio": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        manifest_file = output_dir / f"manifesto_{name}.json"
        if manifest_file.exists():
            previous = json.loads(manifest_file.read_text())
            for k in ("sha256_arquivo", "sha256_pipeline", "correcao_graus", "semente_base"):
                if previous.get(k) != manifest[k] and done:
                    sys.exit(f"{manifest_file}: '{k}' mudou desde a execucao anterior "
                             f"({previous.get(k)} -> {manifest[k]}). Use outra --saida "
                             "para nao misturar resultados.")
        manifest_file.write_text(json.dumps(manifest, indent=2))

        with open(raw_file, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=RAW_FIELDS)
            if is_new:
                w.writeheader()
            total = len(args.epsilons) * args.runs * len(args.alphas)
            i = 0
            for ie, eps in enumerate(args.epsilons):
                for run in range(1, args.runs + 1):
                    seed = args.semente_base + 100_000 * ie + run
                    for alpha in args.alphas:
                        i += 1
                        if run_key(name, eps, run, alpha) in done:
                            continue
                        fractions = fractions_for(alpha)
                        set_seed(seed)
                        t0 = time.time()
                        H, partition, N, used = privdg.run(G, eps, fractions)
                        elapsed = time.time() - t0

                        labels = {str(x) for x in nodes}
                        shared = sum(1 for x in H.nodes() if str(x) in labels)
                        if H.number_of_nodes() and shared / H.number_of_nodes() < 0.99:
                            raise RuntimeError(
                                f"so {shared} de {H.number_of_nodes()} nos do grafo liberado "
                                "tem rotulo do original; Sim e JS ficariam errados")

                        memb = membership(partition, nodes)
                        nmi = ig.compare_communities(ref["membership"], memb, method="nmi")
                        q_priv = g_orig.modularity(memb, directed=True)
                        H.add_nodes_from(nodes)
                        js_out = degree_js_divergence(out_orig, [d for _, d in H.out_degree(nodes)])
                        js_in = degree_js_divergence(in_orig, [d for _, d in H.in_degree(nodes)])
                        row = {
                            "dataset": name, "epsilon": eps, "run": run, "seed": seed,
                            "alpha": round(alpha, 6),
                            "eps_comunidades": used[0], "eps_laura": used[1], "eps_reconstrucao": used[2],
                            "N": N, "k_privado": len(set(memb)), "k_leiden": ref["k"],
                            "nmi": nmi, "modularidade_privada": q_priv,
                            "modularidade_leiden": ref["modularidade"],
                            "sim": graph_similarity(G, H), "js_out": js_out, "js_in": js_in,
                            "erro_rel_arestas": abs(H.number_of_edges() - m) / m,
                            "m_original": m, "m_liberado": H.number_of_edges(),
                            "n_liberado": H.number_of_nodes(), "segundos": round(elapsed, 2),
                        }
                        w.writerow(row)
                        f.flush()
                        print(f"   [{i}/{total}] eps={eps:g} run={run} alpha={alpha:.3f}  "
                              f"NMI={nmi:.4f}  Sim={row['sim']:.4f}  "
                              f"JSout={js_out:.4f}  JSin={js_in:.4f}  ({elapsed:.1f}s)")

    summarize(output_dir)


if __name__ == "__main__":
    main()