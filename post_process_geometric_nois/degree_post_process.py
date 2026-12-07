from __future__ import annotations

import numpy as np

from post_process_geometric_nois.post_process import post_processing_projection


class _Pool:

    def __init__(self):
        self.items: list[int] = []
        self.pos: dict[int, int] = {}

    def add(self, i: int) -> None:
        if i not in self.pos:
            self.pos[i] = len(self.items)
            self.items.append(i)

    def discard(self, i: int) -> None:
        old = self.pos.pop(i, None)
        if old is None:
            return
        last = self.items.pop()
        if old < len(self.items):
            self.items[old] = last
            self.pos[last] = old

    def choice(self, rng: np.random.Generator) -> int:
        return self.items[int(rng.integers(len(self.items)))]

    def __bool__(self) -> bool:
        return bool(self.items)


def _restore_integer_sum(
    pgd_values: np.ndarray,
    target_sum: int,
    max_degree: int,
    rng: np.random.Generator,
) -> np.ndarray:

    x = np.asarray(np.rint(pgd_values), dtype=np.int64).copy()
    np.clip(x, 0, max_degree, out=x)
    deficit = int(target_sum - x.sum())

    while deficit != 0:
        if deficit > 0:
            candidates = np.flatnonzero(x < max_degree)
            if candidates.size == 0:
                raise RuntimeError("Nao ha capacidade para completar a soma S")
            count = min(deficit, int(candidates.size))
            picked = rng.choice(candidates, size=count, replace=False)
            x[picked] += 1
            deficit -= count
        else:
            candidates = np.flatnonzero(x > 0)
            if candidates.size == 0:
                raise RuntimeError("Nao ha graus positivos para reduzir ate S")
            count = min(-deficit, int(candidates.size))
            picked = rng.choice(candidates, size=count, replace=False)
            x[picked] -= 1
            deficit += count

    return x


def _fix_isolated_targets(
    out_degrees: np.ndarray,
    in_degrees: np.ndarray,
    rng: np.random.Generator,
) -> int:

    original_out = int(out_degrees.sum())
    original_in = int(in_degrees.sum())
    pool_out, pool_in = _Pool(), _Pool()

    def update_donors(i: int) -> None:
        incident = int(out_degrees[i] + in_degrees[i])
        if incident >= 2 and out_degrees[i] >= 1:
            pool_out.add(i)
        else:
            pool_out.discard(i)
        if incident >= 2 and in_degrees[i] >= 1:
            pool_in.add(i)
        else:
            pool_in.discard(i)

    for i in range(len(out_degrees)):
        update_donors(i)

    repaired = 0
    isolated = np.flatnonzero((out_degrees + in_degrees) == 0)
    for i in rng.permutation(isolated):
        i = int(i)
        if out_degrees[i] + in_degrees[i] != 0:
            continue
        choose_out = bool(rng.integers(0, 2))
        for is_out in (choose_out, not choose_out):
            donors = pool_out if is_out else pool_in
            if not donors:
                continue
            j = donors.choice(rng)
            vector = out_degrees if is_out else in_degrees
            vector[j] -= 1
            vector[i] += 1
            update_donors(j)
            update_donors(i)
            repaired += 1
            break
        else:
            raise RuntimeError(
                "Nao e possivel eliminar isolados preservando S. "
                "S deve ser pelo menos ceil(n/2)."
            )

    assert int(out_degrees.sum()) == original_out
    assert int(in_degrees.sum()) == original_in
    assert np.all(out_degrees + in_degrees >= 1)
    return repaired


def post_process_directed_degrees(
    raw_out,
    raw_in,
    *,
    number_of_steps: int = 500,
    seed: int | None = None,
    return_info: bool = False,
):

    a = np.asarray(raw_out, dtype=np.float64)
    b = np.asarray(raw_in, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape:
        raise ValueError("Os vetores in/out devem ser 1D e do mesmo tamanho")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Graus ruidosos devem ser finitos")
    if not isinstance(number_of_steps, (int, np.integer)) or number_of_steps <= 0:
        raise ValueError("number_of_steps deve ser um inteiro positivo")

    n = len(a)
    if n == 0:
        empty = np.array([], dtype=np.int64)
        info = {"raw_S": 0, "S": 0, "isolated_repaired": 0}
        return (empty, empty.copy(), 0, info) if return_info else (empty, empty.copy(), 0)
    if n == 1:
        empty = np.zeros(1, dtype=np.int64)
        info = {"raw_S": 0, "S": 0, "isolated_repaired": 0}
        return (empty, empty.copy(), 0, info) if return_info else (empty, empty.copy(), 0)

    rng = np.random.default_rng(seed)
    raw_mean = (float(a.sum()) + float(b.sum())) / 2.0
    raw_S = int(np.rint(raw_mean))

    min_S = (n + 1) // 2
    max_S = n * (n - 1)
    S = max(min_S, min(max_S, raw_S))

    steps = [0.01] * number_of_steps
    out_pgd = post_processing_projection(a, target=S, steps=steps, min_value=0)[-1]
    in_pgd = post_processing_projection(b, target=S, steps=steps, min_value=0)[-1]

    out_degree = _restore_integer_sum(out_pgd, S, n - 1, rng)
    in_degree = _restore_integer_sum(in_pgd, S, n - 1, rng)

    repaired = _fix_isolated_targets(out_degree, in_degree, rng)

    assert int(out_degree.sum()) == int(in_degree.sum()) == S
    assert np.all((out_degree >= 0) & (in_degree >= 0))
    assert np.all((out_degree <= n-1) & (in_degree <= n-1))
    assert np.all(out_degree + in_degree >= 1)

    info = {"raw_S": raw_S, "S": S, "isolated_repaired": repaired,
            "noisy_mean_S": raw_mean,
            "squared_error": float(np.sum((out_degree-a)**2 + (in_degree-b)**2))}
    if return_info:
        return out_degree, in_degree, S, info
    return out_degree, in_degree, S
