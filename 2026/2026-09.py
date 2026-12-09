#!/usr/bin/env python

from collections.abc import Sequence
import time
from typing import LiteralString

Input = list[str] | list[LiteralString]

CONTROL_1: Input = """\
...#..
......
F...F.
L..7..
......
...#..
""".splitlines()
CONTROL_2: Input = """\
..........
.|.F..|...
..|....-..
...L.F-..J
L...#...-.
.....-...|
..7#L..|..
|.........
..||..-.-.
..........
""".splitlines()

TIMES = {
    "|": 2,
    "-": 3,
    "F": 5,
    "7": 7,
    "L": 11,
    "J": 13,
}


def print_time(grid: list[list[str]]) -> int:
    def factor(row: int, col: int) -> int:
        return 1 + row + 1000 * col

    out = 0
    for r, row in enumerate(grid):
        for c, val in enumerate(row):
            t = TIMES.get(val, 0)
            out += t * factor(r, c)

    return out


def print_grid(grid: list[list[str]]):
    for row in grid:
        print(*row, sep="")
    print()


def part_1(input: Input):
    grid: list[list[str]] = [list(line) for line in input]
    w, h = len(grid[0]), len(grid)

    def open_dirs(r: int, c: int) -> list[str]:
        out = []
        if r - 1 >= 0 and grid[r - 1][c] in (".", "F", "7", "|"):
            out.append("U")
        if r + 1 < h and grid[r + 1][c] in (".", "J", "L", "|"):
            out.append("D")
        if c - 1 >= 0 and grid[r][c - 1] in (".", "F", "L", "-"):
            out.append("L")
        if c + 1 < w and grid[r][c + 1] in (".", "7", "J", "-"):
            out.append("R")
        return out

    def has_connection(r: int, c: int) -> bool:
        if not (0 <= r < h) or not (0 <= c < w):
            return False
        return grid[r][c] in ("-", "|", "F", "7", "L", "J")

    # place corners
    if grid[0][0] == ".":
        grid[0][0] = "F"
    if grid[0][w - 1] == ".":
        grid[0][w - 1] = "7"
    if grid[h - 1][w - 1] == ".":
        grid[h - 1][w - 1] = "J"
    if grid[h - 1][0] == ".":
        grid[h - 1][0] = "L"

    changed = True
    # for _ in range(1):
    round = 0
    while changed:
        changed = False
        round += 1
        print("round", round)
        for r in range(h):
            for c in range(w):
                if grid[r][c] != ".":
                    continue
                dirs = open_dirs(r, c)
                if (r, c) == (0, 1):
                    print(f"{r=},{c=} {dirs=}")
                    print(has_connection(r, c - 1))
                    print(has_connection(r + 1, c))
                options = []
                if len(dirs) >= 3:
                    if (
                        "L" in dirs
                        and "R" in dirs
                        and has_connection(r, c - 1)
                        and has_connection(r, c + 1)
                    ):
                        options.append("-")
                    if (
                        "U" in dirs
                        and "D" in dirs
                        and has_connection(r - 1, c)
                        and has_connection(r + 1, c)
                    ):
                        options.append("|")
                    if (
                        "U" in dirs
                        and "R" in dirs
                        and has_connection(r - 1, c)
                        and has_connection(r, c + 1)
                    ):
                        options.append("L")
                    if (
                        "U" in dirs
                        and "L" in dirs
                        and has_connection(r - 1, c)
                        and has_connection(r, c - 1)
                    ):
                        options.append("J")
                    if (
                        "D" in dirs
                        and "R" in dirs
                        and has_connection(r + 1, c)
                        and has_connection(r, c + 1)
                    ):
                        options.append("F")
                    if (
                        "D" in dirs
                        and "L" in dirs
                        and has_connection(r + 1, c)
                        and has_connection(r, c - 1)
                    ):
                        options.append("7")
                else:
                    if "U" in dirs and "D" in dirs:
                        options.append("|")
                    if "L" in dirs and "R" in dirs:
                        options.append("-")
                    if "D" in dirs and "L" in dirs:
                        options.append("7")
                    if "D" in dirs and "R" in dirs:
                        options.append("F")
                    if "U" in dirs and "L" in dirs:
                        options.append("J")
                    if "U" in dirs and "R" in dirs:
                        options.append("L")
                # print(options)
                if len(options) == 1:
                    grid[r][c] = options[0]
                    changed = True

    print_grid(grid)
    return print_time(grid)


def part_2(input: Input):
    # for line in input:
    #     print(line)
    return 0


def _test():
    def assert_eq(a, b):
        assert a == b, f"{a} != {b}"

    assert_eq(print_time([list("F-7"), list("|#|"), list("L-J")]), 50104)
    assert_eq(part_1(CONTROL_1), 290521)
    assert_eq(part_1(CONTROL_2), 1853455)
    # assert_eq(part_2(CONTROL_1), 0)


def run(fn, year=2026, day=9, part=0):
    start = time.perf_counter_ns()
    res = fn()
    elapsed_ns = time.perf_counter_ns() - start
    print(f"{year}\t{day}\t{part}\t{res}\t{elapsed_ns}")
    return res


if __name__ == "__main__":
    with open("2026-09.input") as f:
        input_file = [line.rstrip("\n") for line in f]
    _test()
    run(lambda: part_1(input_file), part=1)
    run(lambda: part_2(input_file), part=2)
