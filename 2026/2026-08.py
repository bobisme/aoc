#!/usr/bin/env python

import bisect
import time
from collections.abc import Generator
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


def get_steps() -> Generator[int]:
    pass_len = 5
    source_len = -1
    n = 1
    pass_lens = []
    source_lens = []

    while pass_len < BIG_NUM + 60:
        pass_len += n
        source_len += 2
        n += 1
        pass_lens.append(pass_len)
        source_lens.append(source_len)

    next_len_idx = bisect.bisect_right(pass_lens, source_lens[-1])
    next_len = pass_lens[next_len_idx]
    yield pass_lens[-1]
    yield next_len
    while next_len > 6:
        next_len_idx = bisect.bisect_right(pass_lens, source_lens[next_len_idx])
        next_len = pass_lens[next_len_idx]
        yield next_len
    print(f"{len(pass_lens)=}")


list(get_steps())

STEPS = [100000012392321, 28286486, 15056, 356, 60, 20, 11, 6]


def find(seed: str, start: int, length: int) -> Generator[str]:
    n = 1
    yield_count = 0
    while yield_count < start + length:
        out += "".join(reversed(out[n - 1 : n - 1 + n]))
        n += 1
    return out[start - 1 : start - 1 + length]


def part_2(input: Input):
    pass
    # seed = input[0].split(": ")[1]
    # start = int(input[1].split(": ")[1]) + BIG_NUM
    # length = int(input[2].split(": ")[1])
    # return find(seed, 12, 4)


def _test():
    def assert_eq(a, b):
        assert a == b, f"{a} != {b}"

    assert_eq(part_1(CONTROL_1), "dceacbed")
    # assert_eq(part_2(CONTROL_1), "edebcaac")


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
