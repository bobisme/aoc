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
        self.n_rows = 0
        self.n_cols = 0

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

    def gauss_jordan(self):
        n_rows, n_cols = self.n_rows, self.n_cols - 1
        r = 0

        for c in range(n_cols):
            if r == n_rows:
                break

            # get best pivot row
            pivot_r = max(range(r, n_rows), key=lambda i: abs(self.data[i][c]))
            if is_zero(self.data[pivot_r][c]):
                continue

            # pivot
            self.data[r], self.data[pivot_r] = self.data[pivot_r], self.data[r]

            # normalize pivot row
            pivot = self.data[r][c]
            self.data[r] = [x / pivot for x in self.data[r]]

            # eliminate this column in other rows
            for i in range(n_rows):
                if i == r:
                    continue
                factor = self.data[i][c]
                for ci, (x, y) in enumerate(zip(self.data[i], self.data[r])):
                    self.data[i][ci] = x - factor * y

            r += 1

    def eliminate(self, var: str, pivot_r: int):
        c = self.vars[var]
        pivot_row = self.data[pivot_r]
        divisor = pivot_row[c]

        for i, row in enumerate(self.data):
            if i == pivot_r or is_zero(row[c]):
                continue
            factor = row[c] / divisor
            for j in range(len(row)):
                row[j] -= factor * pivot_row[j]

    def solve(self, target: str):
        active_vars = set(self.vars) - {target}
        active_rows = set(range(len(self.data)))

        while active_vars:
            var = active_vars.pop()
            c = self.vars[var]
            pivot = next((r for r in active_rows if not is_zero(self.data[r][c])), None)
            if pivot is None:
                continue
            self.eliminate(var, pivot)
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

    eq_map = defaultdict(list)
    for eq in equations:
        eq_map[eq.var].append(eq)

    def resolve(var: str) -> int:
        eqs = eq_map[var]
        for eq in eqs:
            if isinstance(eq, At):
                return eq.eval()
            if isinstance(eq, From):
                try:
                    return eq.eval(resolve(eq.other))
                except ValueError:
                    continue
            if isinstance(eq, Btw):
                try:
                    return eq.eval(resolve(eq.a), resolve(eq.b))
                except ValueError:
                    continue
        raise ValueError(f"failed to resolve {var}")

    def simplify(eq_map, connected):
        resolved = {}
        simplified = True
        while simplified:
            simplified = False
            for var in connected:
                if var in resolved:
                    continue
                try:
                    val = resolve(var)
                    simplified = True
                    resolved[var] = val
                    eq_map[var] = [At(var, val)]
                    # print(f"{var} = {val}")
                except ValueError:
                    pass

    def build_tableau(connected: set[str], target: str):
        filtered_eqs: list[Eq] = []
        for eq in equations:
            if eq.var in connected:
                filtered_eqs.append(eq)
            if isinstance(eq, From) and eq.other in connected:
                filtered_eqs.append(eq)
            if isinstance(eq, Btw) and (eq.a in connected or eq.b in connected):
                filtered_eqs.append(eq)

        vars = set()
        for eq in filtered_eqs:
            vars.add(eq.var)
            if isinstance(eq, From):
                vars.add(eq.other)
            elif isinstance(eq, Btw):
                vars.add(eq.a)
                vars.add(eq.b)

        vars = list(vars)
        i = vars.index(target)
        vars[i], vars[-1] = vars[-1], vars[i]

        return Tableau.from_equations(filtered_eqs, vars)

    # print(f"{len(equations)=}")
    # print(len(connected_x), connected_x)
    # simplify(eq_map, connected_x)
    # simplify(eq_map, connected_y)
    tab = build_tableau(connected_x, "X_x")
    x = tab.solve("X_x")
    tab = build_tableau(connected_y, "X_y")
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
