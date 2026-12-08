#!/usr/bin/env python

import time
from typing import LiteralString

Input = list[str] | list[LiteralString]

CONTROL_1: Input = """\
Seed: abcde
Password start: 60
Password length: 8
""".splitlines()


def part_1(input: Input):
    seed = input[0].split(": ")[1]
    start = int(input[1].split(": ")[1])
    length = int(input[2].split(": ")[1])
    out = seed
    n = 1
    while len(out) < start + length:
        out += "".join(reversed(out[n - 1 : n - 1 + n]))
        n += 1
    # return out
    return out[start - 1 : start - 1 + length]


def part_2(input: Input):
    for line in input:
        print(line)
    return 0


def _test():
    def assert_eq(a, b):
        assert a == b, f"{a} != {b}"

    assert_eq(part_1(CONTROL_1), "dceacbed")
    # assert_eq(part_2(CONTROL_1), 0)


def run(fn, year=2026, day=8, part=0):
    start = time.perf_counter_ns()
    res = fn()
    elapsed_ns = time.perf_counter_ns() - start
    print(f"{year}\t{day}\t{part}\t{res}\t{elapsed_ns}")
    return res


if __name__ == "__main__":
    with open("2026-08.input") as f:
        input_file = [line.rstrip("\n") for line in f]
    _test()
    run(lambda: part_1(input_file), part=1)
    run(lambda: part_2(input_file), part=2)
