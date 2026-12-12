#!/usr/bin/env python

import time
from abc import abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import chain
from typing import LiteralString, Protocol

Input = list[str] | list[LiteralString]

CONTROL_1: Input = """\
A is at 10606,13707
B is +17,-161 from A
C is -91,+60 from D
E is at 10379,13888
G is +0,-0 from H
SHOVEL is between F and C
F is at 9960,13817
D is between E and B
""".splitlines()

Pos = tuple[int, int]


class Eq(Protocol):
    var: str

    @abstractmethod
    def eval(self, *vars: int) -> int: ...


@dataclass(slots=True, frozen=True)
class At(Eq):
    var: str
    k: int

    def __repr__(self) -> str:
        return f"{self.var} = {self.k}"

    def eval(self, *vars: int) -> int:
        return self.k


@dataclass(slots=True, frozen=True)
class From(Eq):
    var: str
    k: int
    other: str

    def __repr__(self) -> str:
        return f"{self.var} = {self.other} + {self.k}"

    def eval(self, *vars: int) -> int:
        return vars[0] + self.k


@dataclass(slots=True, frozen=True)
class Btw(Eq):
    var: str
    a: str
    b: str

    def __repr__(self) -> str:
        return f"{self.var} = ({self.a} + {self.b})/2"

    def eval(self, *vars: int) -> int:
        return (vars[0] + vars[1]) // 2


def parse_eqs(line: str) -> tuple[Eq, Eq]:
    if "is at" in line:
        var, *_, coords = line.split()
        coords = tuple(map(int, coords.split(",")))
        return (
            At(f"{var}_x", coords[0]),
            At(f"{var}_y", coords[1]),
        )

    if "from" in line:
        var, _, coords, _, other = line.split()
        coords = tuple(map(int, coords.split(",")))
        return (
            From(f"{var}_x", coords[0], f"{other}_x"),
            From(f"{var}_y", coords[1], f"{other}_y"),
        )
    var, _, _, a, _, b = line.split()
    return (
        Btw(f"{var}_x", f"{a}_x", f"{b}_x"),
        Btw(f"{var}_y", f"{a}_y", f"{b}_y"),
    )


def part_1(input: Input):
    eqs = chain(*(parse_eqs(line) for line in input))
    eq_map = {eq.var: eq for eq in eqs}

    def resolve(var: str) -> int:
        eq = eq_map[var]
        if isinstance(eq, At):
            return eq.eval()
        if isinstance(eq, From):
            return eq.eval(resolve(eq.other))
        if isinstance(eq, Btw):
            return eq.eval(resolve(eq.a), resolve(eq.b))
        raise ValueError(f"failed to resolve {var}")

    return f"{resolve('SHOVEL_x')},{resolve('SHOVEL_y')}"


def get_connected(eqs: list[Eq], var: str) -> set[str]:
    adj = defaultdict(set)
    for eq in eqs:
        if isinstance(eq, From):
            adj[eq.var].add(eq.other)
            adj[eq.other].add(eq.var)
        if isinstance(eq, Btw):
            adj[eq.var].add(eq.a)
            adj[eq.var].add(eq.b)
            adj[eq.a].add(eq.var)
            adj[eq.b].add(eq.var)

    connected_vars = {var}
    q = [var]
    visited = {var}
    while q:
        n = q.pop()
        connected_vars |= adj[n]
        for nn in adj[n]:
            if nn in visited:
                continue
            visited.add(nn)
            q.append(nn)
    return connected_vars


BIG = 1_000_000_000
EPS = 1e-10
Num = float
ZERO = 0.0


def is_zero(n: Num):
    return abs(n) < EPS


@dataclass
class Tableau:
    data: list[list[Num]]
    n_rows: int = field(init=False)
    n_cols: int = field(init=False)
    vars: dict[str, int] = field(init=False)

    def __post_init__(self):
        self.n_rows = len(self.data)
        self.n_cols = len(self.data[0])

    @staticmethod
    def from_equations(eqs: list[Eq], vars: list[str]):
        var_dict = {v: i for i, v in enumerate(vars)}
        data = [[0.0] * (len(vars) + 1) for _ in range(len(eqs))]
        for eqi, eq in enumerate(eqs):
            if isinstance(eq, At):
                data[eqi][var_dict[eq.var]] = 1
                data[eqi][-1] = eq.k
            elif isinstance(eq, From):
                data[eqi][var_dict[eq.var]] = 1
                data[eqi][var_dict[eq.other]] = -1
                data[eqi][-1] = eq.k
            elif isinstance(eq, Btw):
                data[eqi][var_dict[eq.var]] = 2
                data[eqi][var_dict[eq.a]] = -1
                data[eqi][var_dict[eq.b]] = -1
                data[eqi][-1] = 0
        t = Tableau(data)
        t.vars = var_dict
        return t

    def eliminate(self, c: int, pivot_r: int, active_rows):
        pivot_row = self.data[pivot_r]
        divisor = pivot_row[c]

        for r in active_rows:
            if r == pivot_r:
                continue
            row = self.data[r]
            if is_zero(row[c]):
                row[c] = 0.0
                continue

            factor = row[c] / divisor
            for j in range(len(row)):
                row[j] -= factor * pivot_row[j]

            row[c] = 0.0

    def solve(self, target: str):
        active_rows = set(range(len(self.data)))
        target_c = self.vars[target]

        for c in self.vars.values():
            if c == target_c:
                continue

            if not active_rows:
                return None

            pivot = max(active_rows, key=lambda r: abs(self.data[r][c]))
            if is_zero(self.data[pivot][c]):
                continue
            self.eliminate(c, pivot, active_rows)
            active_rows.remove(pivot)
        c = self.vars[target]
        for r in active_rows:
            row = self.data[r]
            if not is_zero(row[c]):
                return row[-1] / row[c]
        return None


def part_2(input: Input):
    equations = list(chain(*(parse_eqs(line) for line in input)))
    connected_x = get_connected(equations, "X_x")
    connected_y = get_connected(equations, "X_y")

    def build_tableau(connected: set[str]):
        return Tableau.from_equations(
            [eq for eq in equations if eq.var in connected],
            list(connected),
        )

    tab = build_tableau(connected_x)
    x = tab.solve("X_x")
    tab = build_tableau(connected_y)
    y = tab.solve("X_y")
    assert x
    assert y
    return f"{int(x)},{int(y)}"


def _test():
    def assert_eq(a, b):
        assert a == b, f"{a} != {b}"

    assert_eq(part_1(CONTROL_1), "10185,13797")
    # assert_eq(part_2(CONTROL_1), -1)


def run(fn, year=2026, day=7, part=0):
    start = time.perf_counter_ns()
    res = fn()
    elapsed_ns = time.perf_counter_ns() - start
    print(f"{year}\t{day}\t{part}\t{res}\t{elapsed_ns}")
    return res


if __name__ == "__main__":
    with open("2026-07.input") as f:
        input_file = [line.rstrip("\n") for line in f]
    _test()
    run(lambda: part_1(input_file), part=1)
    run(lambda: part_2(input_file), part=2)
