#!/usr/bin/env python

import time
from dataclasses import dataclass
from typing import LiteralString

Input = list[str] | list[LiteralString]

CONTROL_1: Input = """\
#.#.#
.....
#.#.#
.....
#.#.#
""".splitlines()
CONTROL_2: Input = """\
#..#..#
.......
.......
#..#..#
.......
.......
#..#..#
""".splitlines()


def part_1(input: Input):
    count = 0
    grid = input
    for size in range(1, len(input)):
        for i in range(len(input) - size):
            for j in range(len(input[0]) - size):
                if grid[i][j] != "#":
                    continue
                if grid[i + size][j] != "#":
                    continue
                if grid[i + size][j + size] != "#":
                    continue
                if grid[i][j + size] != "#":
                    continue
                count += 1
    return count


@dataclass(slots=True)
class Pos:
    i: int
    j: int


# @dataclass
# class Square:
#     size: int
#     points: tuple[Pos, Pos, Pos, Pos]
#
#     @staticmethod
#     def from_origin(origin: Pos, size: int) -> 'Square':
#         Square(size=size, points=(origin, ))


def part_2(input: Input):
    count = 0
    grid = input
    trees = tuple(
        (i, j)
        for j in range(len(grid[0]))
        for i in range(len(grid))
        if grid[i][j] == "#"
    )
    for ti in range(len(trees)):

    return count


def _test():
    def assert_eq(a, b):
        assert a == b, f"{a} != {b}"

    assert_eq(part_1(CONTROL_1), 5)
    assert_eq(part_2(CONTROL_2), 6)


def run(fn, year=2026, day=3, part=0):
    start = time.perf_counter_ns()
    res = fn()
    elapsed_ns = time.perf_counter_ns() - start
    print(f"{year}\t{day}\t{part}\t{res}\t{elapsed_ns}")
    return res


if __name__ == "__main__":
    with open("2026-03.input") as f:
        input_file = [line.rstrip("\n") for line in f]
    _test()
    run(lambda: part_1(input_file), part=1)
    # run(lambda: part_2(input_file), part=2)
