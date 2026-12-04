#!/usr/bin/env python

import math
import time
from collections import deque
from typing import LiteralString

Input = list[str] | list[LiteralString]

CONTROL_1: Input = """\
rgbrgbrgbr
?rv
o??v???y
??bg?v??
??b?????
???
""".splitlines()


def matches(a: str, b: str) -> bool:
    if len(a) != len(b):
        return False
    for ac, bc in zip(a, b):
        if ac != "?" and bc != "?" and ac != bc:
            return False
    return True


def min_instructions(barcode: str) -> int:
    q = deque()
    if barcode[0] == "?":
        for c in "roygbv":
            q.append(c)
    else:
        q.append(barcode[0])
    while len(q) > 0:
        sub = q.popleft()
        if len(sub) == len(barcode):
            return len(barcode)
        times = math.ceil(len(barcode) / len(sub))
        compare = (sub * times)[: len(barcode)]
        print(f"{barcode=} {sub=} {compare=}")
        if matches(barcode, compare):
            return len(sub)
        if barcode[len(sub)] == "?":
            for c in "roygbv":
                q.append(sub + c)
        else:
            q.append(sub + barcode[len(sub)])
    return -1


def part_1(input: Input):
    return sum(min_instructions(line) for line in input)


def part_2(input: Input):
    for line in input:
        print(line)
    return 0


def _test():
    def assert_eq(a, b):
        assert a == b, f"{a} != {b}"

    assert_eq(min_instructions("rgbrgbrgbr"), 3)
    assert_eq(min_instructions("?rv"), 2)
    assert_eq(part_1(CONTROL_1), 16)
    # assert_eq(part_2(CONTROL_1), 0)


def run(fn, year=2026, day=4, part=0):
    start = time.perf_counter_ns()
    res = fn()
    elapsed_ns = time.perf_counter_ns() - start
    print(f"{year}\t{day}\t{part}\t{res}\t{elapsed_ns}")
    return res


if __name__ == "__main__":
    with open("2026-04.input") as f:
        input_file = [line.rstrip("\n") for line in f]
    _test()
    run(lambda: part_1(input_file), part=1)
    # run(lambda: part_2(input_file), part=2)
