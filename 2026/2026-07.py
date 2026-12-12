#!/usr/bin/env python

from abc import abstractmethod
import time
from dataclasses import dataclass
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
    eqs = list(chain(*(parse_eqs(line) for line in input)))
    eq_map = {eq.var: eq for eq in eqs}
    print(eq_map)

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


def part_2(input: Input):
    return 0


def _test():
    def assert_eq(a, b):
        assert a == b, f"{a} != {b}"

    assert_eq(part_1(CONTROL_1), "10185,13797")
    # assert_eq(part_2(CONTROL_1), 0)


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
