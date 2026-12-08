#!/usr/bin/env python

import math
import time
from dataclasses import dataclass
from typing import LiteralString

Input = list[str] | list[LiteralString]

CONTROL_1: Input = """\
Seed: abcde
Password start: 60
Password length: 8
""".splitlines()

BIG_NUM = 100_000_000_000_000


def part_1(input: Input):
    seed = input[0].split(": ")[1]
    start = int(input[1].split(": ")[1])
    length = int(input[2].split(": ")[1])
    out = seed
    n = 1
    while len(out) < start + length:
        out += "".join(reversed(out[n - 1 : n - 1 + n]))
        n += 1
    return out[start - 1 : start - 1 + length]


@dataclass(slots=True, frozen=True)
class Step:
    n: int
    seed_len: int = 5

    def len(self) -> int:
        return self.seed_len + (self.n * (self.n + 1)) // 2

    @property
    def start(self) -> int:
        return self.n * 2 - 1

    @property
    def end(self) -> int:
        return self.n

    @staticmethod
    def from_pos(seed: str, p: int) -> "Step":
        k = p - len(seed)
        n = (math.isqrt(8 * k - 7) + 1) // 2
        return Step(n, seed_len=len(seed))


def get_char(seed: str, pos: int) -> str:
    while pos > len(seed):
        step = Step.from_pos(seed, pos)
        diff = step.len() - pos
        pos = step.end + diff
    return seed[pos - 1]


def part_2(input: Input):
    seed = input[0].split(": ")[1]
    start = int(input[1].split(": ")[1]) + BIG_NUM
    length = int(input[2].split(": ")[1])
    return "".join(get_char(seed, pos) for pos in range(start, start + length))


def _test():
    def assert_eq(a, b):
        assert a == b, f"{a} != {b}"

    assert_eq(part_1(CONTROL_1), "dceacbed")
    assert_eq(Step.from_pos("abcde", 6).n, 1)
    assert_eq(Step.from_pos("abcde", 7).n, 2)
    assert_eq(Step.from_pos("abcde", 8).n, 2)
    assert_eq(Step.from_pos("abcde", 9).n, 3)
    assert_eq(part_2(CONTROL_1), "edebcaac")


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
