#!/usr/bin/env python

import time
from collections import deque
from hashlib import md5
from typing import LiteralString

Input = list[str] | list[LiteralString]

CONTROL_1: Input = """\
abc
""".splitlines()


def find_triple(h: str) -> str | None:
    for i in range(len(h) - 2):
        if h[i] == h[i + 1] == h[i + 2]:
            return h[i]


def has_quint(h: str, search: str) -> bool:
    for i in range(len(h) - 4):
        if h[i] == search and h[i] == h[i + 1] == h[i + 2] == h[i + 3] == h[i + 4]:
            return True
    return False


def part_1(input: Input):
    out = -1
    salt = input[0].encode()

    gen_digests = (
        (i, md5(salt + str(i).encode()).hexdigest()) for i in range(1_000_000_000)
    )
    ring = deque(next(gen_digests) for _ in range(1001))
    found_count = 0
    while found_count < 64:
        curr_i, curr = ring.popleft()
        if (triple := find_triple(curr)) is not None:
            for _, other in ring:
                if has_quint(other, triple):
                    out = curr_i
                    found_count += 1
                    break
        ring.append(next(gen_digests))
    return out


def part_2(input: Input):
    out = -1
    salt = input[0]

    def get_hash(s: str) -> str:
        h = md5(s.encode()).hexdigest()
        for _ in range(2016):
            h = md5(h.encode()).hexdigest()
        return h

    gen_digests = ((i, get_hash(salt + str(i))) for i in range(1_000_000_000))
    ring = deque(next(gen_digests) for _ in range(1001))
    found_count = 0
    while found_count < 64:
        curr_i, curr = ring.popleft()
        if (triple := find_triple(curr)) is not None:
            for _, other in ring:
                if has_quint(other, triple):
                    out = curr_i
                    found_count += 1
                    break
        ring.append(next(gen_digests))
    return out


def _test():
    def assert_eq(a, b):
        assert a == b, f"{a} != {b}"

    assert_eq(part_1(CONTROL_1), 22728)
    # assert_eq(part_2(CONTROL_1), 0)


def run(fn, year=2016, day=14, part=0):
    start = time.perf_counter_ns()
    res = fn()
    elapsed_ns = time.perf_counter_ns() - start
    print(f"{year}\t{day}\t{part}\t{res}\t{elapsed_ns}")
    return res


if __name__ == "__main__":
    with open("2016-14.input") as f:
        input_file = [line.rstrip("\n") for line in f]
    _test()
    run(lambda: part_1(input_file), part=1)
    run(lambda: part_2(input_file), part=2)
