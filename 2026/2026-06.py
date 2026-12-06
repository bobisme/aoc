#!/usr/bin/env python

import math
import time
from collections import defaultdict
from dataclasses import dataclass
from functools import reduce
from typing import LiteralString

Input = list[str] | list[LiteralString]

CONTROL_1: Input = """\
7-8
6-9,8
1-4,6
5-7,6,2
9-2,4
3-1
8-3
""".splitlines()


def place_first_row(
    adj_list: dict[int, set[int]],
    grid: list[list[int]],
    corner: int,
):
    edges = {x for x in adj_list if len(adj_list[x]) <= 3}
    placed = set()
    width = len(grid)
    n = corner
    placed.add(n)
    row = 0
    grid[row][0] = n
    # place row
    for col in range(1, width):
        adj = adj_list[n]
        for a in adj:
            if a in placed:
                continue
            if a in edges:
                grid[row][col] = a
                n = a
                placed.add(a)
                break


def place_row(adj_list: dict[int, set[int]], grid: list[list[int]], row: int):
    placed = set()
    for r in grid[:row]:
        placed |= set(r)
    next_adj = adj_list.copy()
    for n in grid[row - 1]:
        assert n in next_adj, f"{n=} {next_adj=}"
        del next_adj[n]
        for key in next_adj:
            next_adj[key] -= {n}

    for i, n in enumerate(grid[row - 1]):
        unplaced = adj_list[n] - placed
        grid[row][i] = next(iter(unplaced))

    return next_adj


@dataclass
class AdjList:
    d: dict[int, set[int]]

    @staticmethod
    def parse(input: Input) -> "AdjList":
        d = defaultdict(set)
        for line in input:
            a, rest = line.split("-", 1)
            n = int(a)
            for x in map(int, rest.split(",")):
                d[n].add(x)
                d[x].add(n)
        return AdjList(d)

    def corners(self) -> tuple[int, ...]:
        return tuple(k for k in self.d if len(self.d[k]) == 2)

    def edges(self) -> tuple[int, ...]:
        return tuple(k for k in self.d if len(self.d[k]) == 3)

    def width(self) -> int:
        return int(len(self.d.keys()) ** 0.5)

    def grid(self) -> list[list[int]]:
        width = self.width()
        grid = [[-1] * width for _ in range(width)]

        corner = self.corners()[0]
        width = self.width()
        grid = [[-1] * width for _ in range(width)]
        place_first_row(self.d, grid, corner)
        next_adj = self.d
        for row in range(1, width):
            next_adj = place_row(next_adj, grid, row)

        return grid

    def print(self):
        grid = self.grid()
        for row in grid:
            print(" ".join(str(c).rjust(4) for c in row))


def part_1(input: Input):
    adj = AdjList.parse(input)
    deleted = set(adj.corners()) | set(adj.edges())
    not_deleted = {x for x in adj.d if x not in deleted}
    new_edge = set()
    for x in not_deleted:
        adj_to_x = adj.d[x]
        for a in adj_to_x:
            if a in deleted:
                new_edge.add(x)
    while len(adj.d) - len(deleted) > 1:
        deleted |= new_edge
        not_deleted = {x for x in adj.d if x not in deleted}
        new_edge = set()
        for x in not_deleted:
            adj_to_x = adj.d[x]
            for a in adj_to_x:
                if a in deleted:
                    new_edge.add(x)
    return next(iter(new_edge))


def part_2(input: Input):
    adj = AdjList.parse(input)
    # adj.print()
    grid = adj.grid()
    if len(grid) == 3:
        coords = (
            (20, 11),
            (22, 10),
            (20, 12),
        )
    else:
        coords = (
            (30, 47),
            (59, 29),
            (35, 56),
        )
    one = next(
        (row, col)
        for row in range(len(grid))
        for col in range(len(grid[0]))
        if grid[row][col] == 1
    )
    two = next(
        (row, col)
        for row in range(len(grid))
        for col in range(len(grid[0]))
        if grid[row][col] == 2
    )
    three = next(
        (row, col)
        for row in range(len(grid))
        for col in range(len(grid[0]))
        if grid[row][col] == 3
    )
    target = next(
        (row, col)
        for row in range(len(grid))
        for col in range(len(grid[0]))
        if grid[row][col] == (7 if adj.width() == 3 else 2026)
    )
    aps = [one, two, three]
    distances = [abs(target[0] - ap[0]) + abs(target[1] - ap[1]) for ap in aps]

    def circum(
        ap: tuple[int, int], coord: tuple[int, int], dist: int
    ) -> set[tuple[int, int]]:
        out = set()
        for i in range(dist + 1):
            out.add((coord[0] + dist - i, coord[1] + i))
            out.add((coord[0] - dist + i, coord[1] + i))
            out.add((coord[0] + dist - i, coord[1] - i))
            out.add((coord[0] - dist + i, coord[1] - i))
        return out

    circums = [circum(aps[i], coords[i], distances[i]) for i in range(3)]
    intersection = reduce(lambda a, b: a & b, circums)
    print_grid = [["." for c in range(100)] for _ in range(100)]

    for i, (r, c) in enumerate(coords):
        print_grid[r][c] = str(i + 1)

    for circ in circums:
        for r, c in circ:
            print_grid[r][c] = "X"

    for r, c in intersection:
        print_grid[r][c] = "#"

    # for row in print_grid:
    #     print(" ".join(row))

    min_i_row = min(r for (r, c) in intersection)
    max_i_row = max(r for (r, c) in intersection)
    min_i_col = min(c for (r, c) in intersection)
    max_i_col = max(c for (r, c) in intersection)
    mid_row = (max_i_row - min_i_row) / 2 + min_i_row
    mid_col = (max_i_col - min_i_col) / 2 + min_i_col

    return f"{math.ceil(mid_col)},{math.ceil(mid_row)}"


def _test():
    def assert_eq(a, b):
        assert a == b, f"{a} != {b}"

    assert_eq(part_1(CONTROL_1), 6)
    assert_eq(part_2(CONTROL_1), "12,22")


def run(fn, year=2026, day=6, part=0):
    start = time.perf_counter_ns()
    res = fn()
    elapsed_ns = time.perf_counter_ns() - start
    print(f"{year}\t{day}\t{part}\t{res}\t{elapsed_ns}")
    return res


if __name__ == "__main__":
    with open("2026-06.input") as f:
        input_file = [line.rstrip("\n") for line in f]
    _test()
    run(lambda: part_1(input_file), part=1)
    run(lambda: part_2(input_file), part=2)
