#!/usr/bin/env python

import heapq
import time
from typing import LiteralString

Input = list[str] | list[LiteralString]

CONTROL_1: Input = ["obbvb"]
CONTROL_2: Input = ["roygbv"]
CONTROL_3: Input = ["vbgyor"]
CONTROL_4: Input = ["vvvvvv"]
CONTROL_5: Input = ["rybryb"]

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

    out = 0
    program = input[0]
    p = list(map(D.__getitem__, program))
    curr = 0
    for _ in range(len(p)):
        i, d = max(((i, dist(curr, x)) for i, x in enumerate(p)), key=lambda x: x[1])
        curr = p[i]
        p = p[:i] + p[i + 1 :]
        out += d
    return out


def _test():
    def assert_eq(a, b):
        assert a == b, f"{a} != {b}"

    assert_eq(part_1(CONTROL_1), 16)
    assert_eq(part_1(CONTROL_2), 11)
    assert_eq(part_1(CONTROL_3), 30)
    assert_eq(part_1(CONTROL_4), 35)
    assert_eq(part_2(CONTROL_5), 32)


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
