#!/usr/bin/env python

import random
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from functools import reduce
from itertools import combinations, islice
from pprint import pp
from typing import Literal, LiteralString, Self

from z3 import ArithRef, Bool, Int, Or, Real, Solver, sat, unsat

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


def get_coords(input: Input):
    insts: dict[str, list[str]] = defaultdict(list)
    for line in input:
        thing, _ = line.split(" ", 1)
        insts[thing].append(line)

    depends: dict[str, set[str]] = defaultdict(set)
    rev_dep: dict[str, set[str]] = defaultdict(set)

    for line in input:
        if "is at" in line:
            thing, _ = line.split(" is at ")
            depends[thing] |= set()
        if "from" in line:
            thing, rest = line.split(" is ")
            _, other = rest.split(" from ")
            depends[thing] |= {other}
            rev_dep[other].add(thing)
        elif "is between" in line:
            thing, rest = line.split(" is between ")
            other_1, other_2 = rest.split(" and ")
            depends[thing] |= {other_1, other_2}
            rev_dep[other_1].add(thing)
            rev_dep[other_2].add(thing)

    sorted = []
    no_incoming = {k for k, v in depends.items() if len(v) == 0}

    while len(no_incoming) > 0:
        n = no_incoming.pop()
        sorted.append(n)
        for m, v in depends.items():
            if n not in v:
                continue
            v.remove(n)
            if len(depends.get(m, {})) == 0:
                no_incoming.add(m)

    coord_map: dict[str, tuple[int, int]] = {}
    for key in sorted:
        for line in insts[key]:
            if "is at" in line:
                thing, coords = line.split(" is at ")
                coords = tuple(map(int, coords.split(",", 1)))
                assert len(coords) == 2
                coord_map[thing] = coords
            elif "from" in line:
                thing, rest = line.split(" is ")
                rel_coords, other = rest.split(" from ")
                rel_coords = tuple(map(int, rel_coords.split(",", 1)))
                if other not in coord_map:
                    continue
                other_x, other_y = coord_map[other]
                coord_map[thing] = (rel_coords[0] + other_x, rel_coords[1] + other_y)
            elif "is between" in line:
                thing, rest = line.split(" is between ")
                other_1, other_2 = rest.split(" and ")
                if not (other_1 in coord_map and other_2 in coord_map):
                    continue
                other_1_c = coord_map[other_1]
                other_2_c = coord_map[other_2]
                coords_x = (other_1_c[0] - other_2_c[0]) // 2 + other_2_c[0]
                coords_y = (other_1_c[1] - other_2_c[1]) // 2 + other_2_c[1]
                coord_map[thing] = (coords_x, coords_y)
    return coord_map


def part_1(input: Input):
    coord_map = get_coords(input)
    return ",".join(map(str, coord_map["SHOVEL"]))


@dataclass(slots=True, frozen=True)
class Pos:
    x: int
    y: int

    def __repr__(self) -> str:
        return f"{self.x},{self.y}"


@dataclass(frozen=True)
class Inst:
    thing: str
    type: Literal["at", "rel", "btw"]
    coords: Pos | None = None
    other_1: str | None = None
    other_2: str | None = None

    @staticmethod
    def parse(line: str) -> "Inst":
        if "is at" in line:
            thing, coords = line.split(" is at ")
            coords = tuple(map(int, coords.split(",", 1)))
            return Inst(thing, "at", Pos(*coords))
        elif "from" in line:
            thing, rest = line.split(" is ")
            rel_coords, other = rest.split(" from ")
            rel_coords = tuple(map(int, rel_coords.split(",", 1)))
            return Inst(thing, "rel", coords=Pos(*rel_coords), other_1=other)
        elif "is between" in line:
            thing, rest = line.split(" is between ")
            other_1, other_2 = sorted(rest.split(" and "))
            return Inst(thing, "btw", other_1=other_1, other_2=other_2)
        raise ValueError("unparseable")

    def __repr__(self) -> str:
        match self.type:
            case "at":
                return f"{self.thing} is at {self.coords}"
            case "rel":
                return f"{self.thing} is {self.coords} from {self.other_1}"
            case "btw":
                return f"{self.thing} is between {self.other_1} and {self.other_2}"


def part_2(input: Input):
    instruction_list = []
    instructions: dict[str, list[Inst]] = defaultdict(list)
    for line in input:
        inst = Inst.parse(line)
        instructions[inst.thing].append(inst)
        if inst.other_1:
            instructions[inst.other_1].append(inst)
        if inst.other_2:
            instructions[inst.other_2].append(inst)
        instruction_list.append(inst)
    coord_map = {}
    for key, insts in instructions.items():
        for inst in insts:
            if inst.type == "at":
                assert inst.coords
                if key in coord_map:
                    assert coord_map[key] == (inst.coords.x, inst.coords.y)
                    continue
                coord_map[key] = (inst.coords.x, inst.coords.y)
    pp(coord_map)
    print(f"{len(coord_map)=}")

    depends: dict[str, set[str]] = defaultdict(set)
    rev_dep: dict[str, set[str]] = defaultdict(set)

    all_instructions = reduce(
        lambda acc, b: acc | set(instructions[b]), instructions.keys(), set()
    )
    for inst in all_instructions:
        if inst.type == "rel":
            assert inst.other_1
            depends[inst.thing].add(inst.other_1)
            rev_dep[inst.other_1].add(inst.thing)
        elif inst.type == "btw":
            assert inst.other_1
            assert inst.other_2
            depends[inst.thing].add(inst.other_1)
            rev_dep[inst.other_1].add(inst.thing)
            depends[inst.thing].add(inst.other_2)
            rev_dep[inst.other_2].add(inst.thing)

    def search(v) -> list[str]:
        discovered = set()

        def inner(v) -> list[str]:
            if v == "X":
                return [v]
            discovered.add(v)
            connected = rev_dep[v] | depends[v]
            # print(f"{connected=}")
            for w in connected:
                if w not in discovered:
                    res = inner(w)
                    if res:
                        return [v] + res
            return []

        return inner(v)

    def search2(v) -> list[str]:
        discovered = set()

        def inner(v) -> list[str]:
            # print("searching", v)
            if v in coord_map:
                return [v]
            discovered.add(v)
            connected = rev_dep[v] | depends[v]
            for w in connected:
                if w not in discovered:
                    res = inner(w)
                    if res:
                        return [v] + res
            return []

        return inner(v)

    def find_aliases(instructions: dict[str, list[Inst]]) -> dict[str, set[str]]:
        aliases: dict[str, set[str]] = defaultdict(set)

        def all_aliases(x: str) -> set[str]:
            out = aliases[x].copy()
            s = list(aliases[x])
            while len(s):
                n = s.pop()
                for a in aliases[n]:
                    if a in out:
                        continue
                    out.add(a)
                    s.append(a)
            return out

        def make_alias(a: str, b: str):
            aliases[a].add(b)
            aliases[b].add(a)
            a_aliases = all_aliases(a)
            b_aliases = all_aliases(b)
            for aa in a_aliases:
                aliases[aa] |= b_aliases
            for ba in b_aliases:
                aliases[ba] |= a_aliases

        def eq(a: str, b: str) -> bool:
            if a == b:
                return True
            if a in aliases:
                return b in all_aliases(a)
            return False

        old_len = -1
        while sum(len(x) for x in aliases.values()) - old_len > 0:
            old_len = sum(len(x) for x in aliases.values())
            for inst in all_instructions:
                if inst.type != "btw":
                    continue
                assert inst.other_1
                assert inst.other_2
                if eq(inst.thing, inst.other_1):
                    make_alias(inst.thing, inst.other_2)
                elif eq(inst.thing, inst.other_2) or eq(inst.other_1, inst.other_2):
                    make_alias(inst.thing, inst.other_1)

            for a, b in combinations(all_instructions, 2):
                if a.type != b.type:
                    continue
                if a.type == "rel":
                    assert a.other_1
                    assert b.other_1
                    assert a.coords
                    assert b.coords
                    if eq(a.other_1, b.other_1) and a.coords == b.coords:
                        make_alias(a.thing, b.thing)
                    if eq(a.thing, b.other_1) and a.coords == Pos(
                        -b.coords.x, -b.coords.y
                    ):
                        make_alias(a.other_1, b.thing)
                    if eq(a.other_1, b.thing) and a.coords == Pos(
                        -b.coords.x, -b.coords.y
                    ):
                        make_alias(a.thing, b.other_1)
                    if eq(a.thing, b.thing) and a.coords == b.coords:
                        make_alias(a.other_1, b.other_1)
                if a.type == "btw":
                    assert a.other_1
                    assert a.other_2
                    assert b.other_1
                    assert b.other_2
                    if eq(a.thing, b.thing):
                        assert a.other_1
                        assert b.other_1
                        assert a.other_2
                        assert b.other_2

                        if eq(a.other_1, b.other_1):
                            make_alias(a.other_2, b.other_2)
                        elif eq(a.other_1, b.other_2):
                            make_alias(a.other_2, b.other_1)
                        elif eq(a.other_2, b.other_2):
                            make_alias(a.other_1, b.other_1)
                        elif eq(a.other_2, b.other_1):
                            make_alias(a.other_1, b.other_2)
                    elif (eq(a.other_1, b.other_1) and eq(a.other_2, b.other_2)) or (
                        eq(a.other_1, b.other_2) and eq(a.other_2, b.other_1)
                    ):
                        make_alias(a.thing, b.thing)

        # expand aliases
        # for a, right in aliases.items():
        #     q = list(right)
        #     visited = set()
        #     while len(q) > 0:
        #         n = q.pop()
        #         right.add(n)
        #         for nn in aliases[n]:
        #             if nn in visited:
        #                 continue
        #             visited.add(nn)
        #             q.append(nn)

        # keys = list(aliases.keys())
        # for a in keys:
        #     right = aliases[a]
        #     right.remove(a)
        #     if len(right) == 0:
        #         del aliases[a]

        return aliases

    aliases = find_aliases(instructions)

    # propagate coords
    q = list(coord_map.keys())
    while len(q):
        key = q.pop()
        for a in aliases[key]:
            if a not in coord_map:
                coord_map[a] = coord_map[key]
                q.append(a)
        for inst in instructions[key]:
            if inst.type == "rel":
                if inst.thing != key:
                    assert inst.other_1
                    coord = coord_map[inst.other_1]
                    assert inst.coords
                    if inst.thing in coord_map:
                        continue
                    coord_map[inst.thing] = (
                        coord[0] + inst.coords.x,
                        coord[1] + inst.coords.y,
                    )
                    q.append(inst.thing)
                else:
                    coord = coord_map[key]
                    assert inst.other_1
                    assert inst.coords
                    if inst.other_1 in coord_map:
                        continue
                    coord_map[inst.other_1] = (
                        coord[0] - inst.coords.x,
                        coord[1] - inst.coords.y,
                    )
                    q.append(inst.other_1)
            elif inst.type == "btw":
                a, b = inst.other_1, inst.other_2
                assert a
                assert b
                # if a is known and b is not, calc b
                if a in coord_map and b in coord_map and inst.thing not in coord_map:
                    ac, bc = coord_map[a], coord_map[b]
                    vec = ((bc[0] - ac[0]) // 2, (bc[1] - ac[1]) // 2)
                    thing_c = (ac[0] + vec[0], ac[1] + vec[1])
                    coord_map[inst.thing] = thing_c
                    q.append(inst.thing)
                if a in coord_map and inst.thing in coord_map and b not in coord_map:
                    ac, cc = coord_map[a], coord_map[inst.thing]
                    vec = ((cc[0] - ac[0]) * 2, (cc[1] - ac[1]) * 2)
                    bc = (ac[0] + vec[0], ac[1] + vec[1])
                    coord_map[b] = bc
                    q.append(b)
                if b in coord_map and inst.thing in coord_map and a not in coord_map:
                    bc, cc = coord_map[b], coord_map[inst.thing]
                    vec = ((bc[0] - cc[0]) * 2, (bc[1] - cc[1]) * 2)
                    ac = (bc[0] - vec[0], bc[1] - vec[1])
                    coord_map[a] = ac
                    q.append(a)

    print(f"{len(coord_map)=}")

    path = search2("X")
    for n in reversed(path):
        print(*(i for i in instructions[n] if i.thing == n), sep="; ")

    def search3(v, aliases: dict[str, set[str]]) -> list[str]:
        discovered = set()

        def inner(v) -> list[str]:
            # print("searching", v)
            if v in coord_map:
                return [v]
            discovered.add(v)
            connected = rev_dep[v] | depends[v]
            connected |= aliases[v]
            # for alias in aliases[v]:
            #     connected |= rev_dep[alias] | depends[alias]
            for w in connected:
                if w not in discovered:
                    res = inner(w)
                    if res:
                        return [v] + res
            return []

        return inner(v)

    @dataclass(slots=True)
    class Item3:
        n: str
        prev: Self | None = None

    def bfs3(start, aliases: dict[str, set[str]]) -> list[str]:
        q: deque[Item3] = deque([Item3(start)])
        discovered = {start}
        while len(q):
            v = q.popleft()
            # print("searching", v)
            if v.n in coord_map:
                out = [v.n]
                prev = v.prev
                while prev is not None:
                    out.append(prev.n)
                    prev = prev.prev
                return list(reversed(out))
            discovered.add(v.n)
            connected = rev_dep[v.n] | depends[v.n]
            # for alias in aliases[v.n]:
            #     connected |= rev_dep[alias] | depends[alias]
            for w in connected:
                if w not in discovered:
                    q.append(Item3(w, prev=v))
            for a in aliases[v.n]:
                if a not in discovered:
                    q.append(Item3(a, prev=v))
        raise ValueError("search failed")

    path3 = bfs3("X", aliases)
    for n in reversed(path3):
        print(n, ":", *(i for i in instructions[n]), sep="; ")

    ints: dict[str, ArithRef] = {}

    def make_ints(key: str) -> tuple[ArithRef, ArithRef]:
        x = key + "_x"
        y = key + "_y"
        if x in ints:
            xint = ints[x]
        else:
            ints[x] = Int(x)
            xint = ints[x]
        if y in ints:
            yint = ints[y]
        else:
            ints[y] = Int(y)
            yint = ints[y]
        return (xint, yint)

    eqs = []
    for inst in instruction_list:
        if inst.thing not in ints:
            ints[inst.thing + "_x"] = Int(inst.thing + "_x")
    for inst in instruction_list:
        match inst.type:
            case "at":
                assert inst.coords
                x, y = make_ints(inst.thing)
                eqs.append(x == inst.coords.x)
                eqs.append(y == inst.coords.y)
            case "rel":
                assert inst.coords
                assert inst.other_1
                thing_x, thing_y = make_ints(inst.thing)
                other_x, other_y = make_ints(inst.other_1)
                eqs.append(thing_x == other_x + inst.coords.x)
                eqs.append(thing_y == other_y + inst.coords.y)
            case "btw":
                assert inst.other_1
                assert inst.other_2
                thing_x, thing_y = make_ints(inst.thing)
                other_1_x, other_1_y = make_ints(inst.other_1)
                other_2_x, other_2_y = make_ints(inst.other_2)
                eqs.append(2 * thing_x == (other_2_x + other_1_x))
                eqs.append(2 * thing_y == (other_2_y + other_1_y))
    # print(ints)
    # print(eqs)
    solver = Solver()
    solver.add(*eqs)
    assert solver.check() == sat

    # model = solver.model()
    # x, y = ints["X_x"], ints["X_y"]
    # xv, yv = model.eval(x), model.eval(y)
    #
    # print("Solution:", xv, yv)
    #
    # solver.push()
    # solver.add(Or(x != xv, y != yv))
    #
    # if solver.check() == sat:
    #     model = solver.model()
    #     print("Alternative:", model.eval(x), model.eval(y))
    # else:
    #     print("Unique solution")
    #
    # solver.pop()

    if solver.check() == sat:
        model = solver.model()
        x = model.eval(ints["X_x"]).as_long()
        y = model.eval(ints["X_y"]).as_long()
        print(f"{x},{y}")
    else:
        raise ValueError("no solution")
    for i, eq in enumerate(eqs):
        solver.assert_and_track(eq, Bool(f"eq_{i}"))
    #
    # result = solver.check()
    # print(result)
    #
    # if result == unsat:
    #     for ref in solver.unsat_core():
    #         i = int(str(ref).removeprefix("eq_"))
    #         print(eqs[i])
    x, y = ints["X_x"], ints["X_y"]
    for _ in range(10):
        random.shuffle(eqs)
        solver = Solver()
        solver.add(*eqs)
        assert solver.check() == sat
        model = solver.model()
        print(model.eval(x), model.eval(y))

    return "0,0"


def part_2_z3(input: Input):
    def pos(name: str):
        return Real(f"{name}_x"), Real(f"{name}_y")

    solver = Solver()

    for line in input:
        inst = Inst.parse(line)
        x, y = pos(inst.thing)

        match inst.type:
            case "at":
                assert inst.coords
                solver.add(
                    x == inst.coords.x,
                    y == inst.coords.y,
                )
            case "rel":
                assert inst.other_1
                assert inst.coords
                ax, ay = pos(inst.other_1)
                solver.add(x == ax + inst.coords.x, y == ay + inst.coords.y)
            case "btw":
                assert inst.other_1
                assert inst.other_2
                ax, ay = pos(inst.other_1)
                bx, by = pos(inst.other_2)
                solver.add(x == (ax + bx) / 2, y == (ay + by) / 2)
    assert solver.check() == sat
    x, y = pos("X")
    model = solver.model()
    xval, yval = model.eval(x), model.eval(y)

    solver.add(Or(x != xval, y != yval))
    assert solver.check() == unsat, "Not uniquely determined"
    return f"{xval},{yval}"


Num = float
Cell = tuple[int, int]  # row, col
ZERO = 0.0
EPSILON = 1e-9


def is_zero(n: Num) -> bool:
    return abs(n) < EPSILON


@dataclass
class Tableau:
    data: list[list[Num]]

    def __post_init__(self):
        self.n_rows = len(self.data)
        self.n_cols = len(self.data[0])

    def __repr__(self) -> str:
        out = ""
        out += "\n".join("\t".join(str(x) for x in row) for row in self.data)
        return out

    def __getitem__(self, row_col: tuple[int, int]) -> Num:
        row, col = row_col
        return self.data[row][col]

    def __setitem__(self, row_col: tuple[int, int], val: Num):
        row, col = row_col
        self.data[row][col] = val

    @staticmethod
    def zeroes(n_rows: int, n_cols: int) -> "Tableau":
        return Tableau([[ZERO for _ in range(n_cols)] for _ in range(n_rows)])

    @staticmethod
    def from_machine(instructions: list[Inst]) -> "Tableau":
        data: list[list[Num]] = []
        return Tableau(data)

    def col(self, i: int) -> tuple[Num, ...]:
        return tuple(row[i] for row in self.data)

    def swap_rows(self, r1: int, r2: int):
        self.data[r1], self.data[r2] = self.data[r2], self.data[r1]

    def g_eliminate(self):
        "Gaussian elimination."
        pivot_row = 0
        pivot_col = 0

        for pivot_col in range(self.n_cols):
            if pivot_row >= self.n_rows:
                break
            # find row with largest abs val in the pivot column
            max_row_i = max(
                islice(enumerate(self.col(pivot_col)), pivot_row, self.n_rows),
                key=lambda x: abs(x[1]),
            )[0]

            if is_zero(self[max_row_i, pivot_col]):
                # if it's zero, the whole column is zeroed; go to the next col
                continue
            if pivot_row != max_row_i:
                # swap rows so row with max abs col is the pivot row
                self.swap_rows(pivot_row, max_row_i)
            p_row = self.data[pivot_row]
            div = p_row[pivot_col]
            for row_i in range(pivot_row + 1, self.n_rows):
                row = self.data[row_i]
                # for every row below the pivot...
                # calculate a fraction multiple to apply to other rows
                frac = row[pivot_col] / div
                # the rest of the lower part of the col will become 0
                row[pivot_col] = ZERO
                # subtract the fraction from the rest of the current row
                for col_i in range(pivot_col + 1, self.n_cols):
                    row[col_i] -= p_row[col_i] * frac
            pivot_row += 1

    def gj_eliminate(self):
        "Gauss-Jordan elimination."
        pivot_row = 0
        for pivot_col in range(self.n_cols - 1):
            if pivot_row >= self.n_rows:
                continue
            p_row = self.data[pivot_row]
            if is_zero(p_row[pivot_col]):
                continue
            # for col_i in range(self.n_cols - 1, pivot_col, -1):
            for col_i in reversed(range(pivot_col, self.n_cols)):
                p_row[col_i] /= p_row[pivot_col]
            for row_i in range(pivot_row):
                row = self.data[row_i]
                for col_i in reversed(range(pivot_col, self.n_cols)):
                    row[col_i] -= row[pivot_col] * p_row[col_i]
            pivot_row += 1

    def eliminate(self):
        self.g_eliminate()
        self.gj_eliminate()


def part_2_gauss(input: Input):
    for line in input:
        inst = Inst.parse(line)


def _test():
    def assert_eq(a, b):
        assert a == b, f"{a} != {b}"

    assert_eq(part_1(CONTROL_1), "10185,13797")
    # assert_eq(part_2_z3(CONTROL_1), 0)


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
    run(lambda: part_2_z3(input_file), part=2)
