#!/usr/bin/env python

import time
from itertools import combinations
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
CONTROL_3: Input = """\
..#....
....#..
.#....#
...#...
#....#.
..#....
....#..
""".splitlines()
CONTROL_4: Input = """\
#.###
.##.#
##.##
.#.#.
.##.#
""".splitlines()
CONTROL_5: Input = """\
#######
#######
#######
#######
#######
#######
#######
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


def part_2_old(input: Input):
    def rot(vec: tuple[int, int]) -> tuple[int, int]:
        return (vec[1], -vec[0])

    count = 0
    grid = input
    trees = tuple(
        (i, j)
        for j in range(len(grid[0]))
        for i in range(len(grid))
        if grid[i][j] == "#"
    )
    seen = set()
    for ti in range(len(trees)):
        tree_a = trees[ti]
        for tj in range(ti + 1, len(trees)):
            tree_b = trees[tj]
            i_off = tree_b[0] - tree_a[0]
            j_off = tree_b[1] - tree_a[1]
            rot_1 = rot((i_off, j_off))
            tree_c = (tree_b[0] + rot_1[0], tree_b[1] + rot_1[1])
            if (
                tree_c[0] < 0
                or tree_c[0] >= len(grid)
                or tree_c[1] < 0
                or tree_c[1] >= len(grid[0])
                or grid[tree_c[0]][tree_c[1]] != "#"
            ):
                continue
            rot_2 = rot(rot_1)
            tree_d = (tree_c[0] + rot_2[0], tree_c[1] + rot_2[1])
            if (
                tree_d[0] < 0
                or tree_d[0] >= len(grid)
                or tree_d[1] < 0
                or tree_d[1] >= len(grid[0])
                or grid[tree_d[0]][tree_d[1]] != "#"
            ):
                continue
            ordered = tuple(sorted((tree_a, tree_b, tree_c, tree_d)))
            if ordered in seen:
                continue
            seen.add(ordered)
            count += 1
    return count


def part_2(grid: Input):
    count = 0
    trees = {
        (i, j)
        for j in range(len(grid[0]))
        for i in range(len(grid))
        if grid[i][j] == "#"
    }

    for (r1, c1), (r2, c2) in combinations(sorted(trees), 2):
        # only evaluate if we're less that 90 deg so we don't get dupes
        if r2 < r1 or c2 <= c1:
            continue
        dr = r2 - r1
        dc = c2 - c1
        # rot
        r3, c3 = (r2 + dc, c2 + -dr)
        # rot
        if (r3, c3) in trees and (r3 + -dr, c3 + -dc) in trees:
            count += 1
    return count


def _test():
    def assert_eq(a, b):
        assert a == b, f"{a} != {b}"

    assert_eq(part_1(CONTROL_1), 5)
    assert_eq(part_2(CONTROL_2), 6)
    assert_eq(part_2(CONTROL_3), 6)
    assert_eq(part_2(CONTROL_4), 5)
    assert_eq(part_2(CONTROL_5), 196)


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
    run(lambda: part_2(input_file), part=2)
