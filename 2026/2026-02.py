#!/usr/bin/env python

import time
from collections import Counter
from typing import LiteralString

Input = list[str] | list[LiteralString]

CONTROL_1: Input = ["obbvb"]
CONTROL_2: Input = ["roygbv"]
CONTROL_3: Input = ["vbgyor"]
CONTROL_4: Input = ["vvvvvv"]
CONTROL_5: Input = ["rybryb"]
CONTROL_6: Input = ["groovyyoyo"]
CONTROL_7: Input = ["roygbvroygbvroygbv"]

D = {
    "r": 0,
    "o": 1,
    "y": 2,
    "g": 3,
    "b": 4,
    "v": 5,
}


def part_1(input: Input):
    program = input[0]
    p = tuple(map(D.__getitem__, program))
    curr = 0
    for inst in p:
        mod = curr % 6
        if inst > mod:
            curr += inst - mod
        else:
            curr += inst - mod + 6
    return curr


def part_2(input: Input):
    def dist(a: int, b: int) -> int:
        if b > a:
            return b - a
        return 6 + (b - a)

    counts = Counter(input[0])
    out = 0
    pos = 0
    if counts["r"] > 0:
        out += counts["r"] * 6
    if counts["v"] > 0:
        out += 5 + (counts["v"] - 1) * 6
        pos = 5
    if counts["b"] > 0:
        out += dist(pos, 4) + (counts["b"] - 1) * 6
        pos = 4
    if counts["g"] > 0:
        out += dist(pos, 3) + (counts["g"] - 1) * 6
        pos = 3
    if counts["y"] > 0:
        out += dist(pos, 2) + (counts["y"] - 1) * 6
        pos = 2
    if counts["o"] > 0:
        out += dist(pos, 1) + (counts["o"] - 1) * 6
        pos = 1
    return out


def _test():
    def assert_eq(a, b):
        assert a == b, f"{a} != {b}"

    assert_eq(part_1(CONTROL_1), 16)
    assert_eq(part_1(CONTROL_2), 11)
    assert_eq(part_1(CONTROL_3), 30)
    assert_eq(part_1(CONTROL_4), 35)
    assert_eq(part_2(CONTROL_5), 32)
    assert_eq(part_2(CONTROL_6), 55)
    assert_eq(part_2(CONTROL_7), 103)


def run(fn, year=2026, day=2, part=0):
    start = time.perf_counter_ns()
    res = fn()
    elapsed_ns = time.perf_counter_ns() - start
    print(f"{year}\t{day}\t{part}\t{res}\t{elapsed_ns}")
    return res


if __name__ == "__main__":
    with open("2026-02.input") as f:
        input_file = [line.rstrip("\n") for line in f]
    _test()
    run(lambda: part_1(input_file), part=1)
    run(lambda: part_2(input_file), part=2)
