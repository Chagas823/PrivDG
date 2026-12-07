from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Iterable


STATE_00, STATE_01, STATE_10, STATE_11 = 0, 1, 2, 3
STATE_NAMES = ("00", "01", "10", "11")

ADJACENT_PAIRS: tuple[tuple[int, int], ...] = (
    (STATE_00, STATE_01),
    (STATE_00, STATE_10),
    (STATE_01, STATE_11),
    (STATE_10, STATE_11),
)




@dataclass
class Census:

    n_empty: int
    n_asym: int
    n_mutual: int

    @property
    def n_dyads(self) -> int:
        return self.n_empty + self.n_asym + self.n_mutual

    @property
    def n_edges(self) -> int:
        return self.n_asym + 2 * self.n_mutual

    def as_tuple(self) -> tuple[int, int, int]:
        return (self.n_empty, self.n_asym, self.n_mutual)




def _bits_to_state(bit_uv: int, bit_vu: int) -> int:

    if bit_uv == 0 and bit_vu == 0:
        return STATE_00
    if bit_uv == 1 and bit_vu == 0:
        return STATE_01
    if bit_uv == 0 and bit_vu == 1:
        return STATE_10
    return STATE_11


def dense_dyad_states(n: int, edges: Iterable[tuple[int, int]]) -> dict[tuple[int, int], int]:
    edge_set = set()
    for (u, v) in edges:
        if u == v:
            raise ValueError(f"simple graph cannot have a self-loop: ({u}, {v})")
        if not (0 <= u < n and 0 <= v < n):
            raise ValueError(f"edge ({u}, {v}) out of node range [0, {n})")
        edge_set.add((u, v))

    states: dict[tuple[int, int], int] = {}
    for u, v in combinations(range(n), 2):
        bit_uv = 1 if (u, v) in edge_set else 0
        bit_vu = 1 if (v, u) in edge_set else 0
        states[(u, v)] = _bits_to_state(bit_uv, bit_vu)
    return states


def census_from_states(states: dict[tuple[int, int], int]) -> Census:
    n_e = sum(1 for s in states.values() if s == STATE_00)
    n_a = sum(1 for s in states.values() if s in (STATE_01, STATE_10))
    n_m = sum(1 for s in states.values() if s == STATE_11)
    return Census(n_empty=n_e, n_asym=n_a, n_mutual=n_m)


def census_from_graph(n: int, edges: Iterable[tuple[int, int]]) -> Census:
    states = dense_dyad_states(n, edges)
    return census_from_states(states)


def states_to_edges(n: int, states: dict[tuple[int, int], int]) -> list[tuple[int, int]]:
    edges: list[tuple[int, int]] = []
    for (u, v), s in states.items():
        if s == STATE_01:
            edges.append((u, v))
        elif s == STATE_10:
            edges.append((v, u))
        elif s == STATE_11:
            edges.append((u, v))
            edges.append((v, u))
        # STATE_00: nenhuma aresta
    return edges


def are_neighbors(states_g: dict, states_h: dict) -> bool:

    if set(states_g.keys()) != set(states_h.keys()):
        raise ValueError("both graphs must have the same set of dyads (same n)")

    diffs = [k for k in states_g if states_g[k] != states_h[k]]
    if len(diffs) != 1:
        return False
    k = diffs[0]
    x, y = states_g[k], states_h[k]
    pair = tuple(sorted((x, y)))
    return pair in {tuple(sorted(p)) for p in ADJACENT_PAIRS}





_MASK_TO_STATE = {1: 1, 2: 2, 3: 3}  # {STATE_01, STATE_10, STATE_11}
 
 
def occupied_dyad_states(n: int, edges) -> dict[tuple[int, int], int]:

    bits: dict[tuple[int, int], int] = {}
    for (u, v) in edges:
        if u == v:
            raise ValueError(f"simple graph cannot have a self-loop: ({u}, {v})")
        if not (0 <= u < n and 0 <= v < n):
            raise ValueError(f"edge ({u}, {v}) out of node range [0, {n})")
        if u < v:
            key, bit = (u, v), 1
        else:
            key, bit = (v, u), 2
        bits[key] = bits.get(key, 0) | bit
    return {k: _MASK_TO_STATE[m] for k, m in bits.items()}
 
 
def n_dyads_of(n: int) -> int:
    return n * (n - 1) // 2
 
 
def census_from_occupied(n: int, occupied: dict) -> "Census":
    n_m = 0
    for s in occupied.values():
        if s == STATE_11:
            n_m += 1
    n_a = len(occupied) - n_m
    return Census(n_empty=n_dyads_of(n) - n_a - n_m, n_asym=n_a, n_mutual=n_m)
 
 
def states_to_edges_sparse(out_states: dict) -> list[tuple[int, int]]:
    edges: list[tuple[int, int]] = []
    for (u, v), s in out_states.items():
        if s == STATE_01:
            edges.append((u, v))
        elif s == STATE_10:
            edges.append((v, u))
        elif s == STATE_11:
            edges.append((u, v))
            edges.append((v, u))
    return edges
