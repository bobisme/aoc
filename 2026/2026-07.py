#!/usr/bin/env python

import time
from collections import defaultdict
from typing import LiteralString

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


def part_1(input: Input):
    insts: dict[str, str] = {}
    for line in input:
        thing, _ = line.split(" ", 1)
        insts[thing] = line

    depends: dict[str, set[str]] = defaultdict(set)
    rev_dep: dict[str, set[str]] = defaultdict(set)

    for line in input:
        if "is at" in line:
            thing, _ = line.split(" is at ")
            depends[thing] = set()
        if "from" in line:
            thing, rest = line.split(" is ")
            _, other = rest.split(" from ")
            depends[thing] = {other}
            rev_dep[other].add(thing)
        elif "is between" in line:
            thing, rest = line.split(" is between ")
            other_1, other_2 = rest.split(" and ")
            depends[thing] = {other_1, other_2}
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
            print(m, v)
            if len(depends.get(m, {})) == 0:
                no_incoming.add(m)
    print(sorted)

    coord_map: dict[str, tuple[int, int]] = {}
    for key in sorted:
        line = insts[key]
        if "is at" in line:
            thing, coords = line.split(" is at ")
            coords = tuple(map(int, coords.split(",", 1)))
            assert len(coords) == 2
            coord_map[thing] = coords
        elif "from" in line:
            thing, rest = line.split(" is ")
            rel_coords, other = rest.split(" from ")
            rel_coords = tuple(map(int, rel_coords.split(",", 1)))
            other_x, other_y = coord_map[other]
            coord_map[thing] = (rel_coords[0] + other_x, rel_coords[1] + other_y)
        elif "is between" in line:
            thing, rest = line.split(" is between ")
            other_1, other_2 = rest.split(" and ")
            other_1_c = coord_map[other_1]
            other_2_c = coord_map[other_2]
            coords_x = (other_1_c[0] - other_2_c[0]) // 2 + other_2_c[0]
            coords_y = (other_1_c[1] - other_2_c[1]) // 2 + other_2_c[1]
            coord_map[thing] = (coords_x, coords_y)
    return ",".join(map(str, coord_map["SHOVEL"]))


def part_2(input: Input):
    for line in input:
        print(line)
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
    # run(lambda: part_2(input_file), part=2)
