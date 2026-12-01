#!/usr/bin/env python

import operator
import time
from collections import Counter
from functools import reduce
from typing import LiteralString

Input = list[str] | list[LiteralString]

CONTROL_1: Input = """\
57
57
55
57
76
78
57
45
43
78
43
76
43
78
57
45
57
76
43
43
76
""".splitlines()


def part_1(input: Input):
    counts = Counter(input)
    items = (
        int(x[0]) for x in sorted(counts.items(), key=lambda x: x[1], reverse=True)
    )
    return reduce(operator.mul, (next(items), next(items), next(items)), 1)


def part_2(input: Input):
    counts = Counter(input)
    items = (int(x[0]) for x in sorted(counts.items(), key=lambda x: x[1]))
    return reduce(operator.mul, (next(items), next(items), next(items)), 1)


def _test():
    def assert_eq(a, b):
        assert a == b, f"{a} != {b}"

    assert_eq(part_1(CONTROL_1), 186276)


def run(fn, year=2026, day=1, part=0):
    start = time.perf_counter_ns()
    res = fn()
    elapsed_ns = time.perf_counter_ns() - start
    print(f"{year}\t{day}\t{part}\t{res}\t{elapsed_ns}")
    return res


if __name__ == "__main__":
    with open("2026-01.input") as f:
        input_file = [line.rstrip("\n") for line in f]
    _test()
    run(lambda: part_1(input_file), part=1)
    run(lambda: part_2(input_file), part=2)
