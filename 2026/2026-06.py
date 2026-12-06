#!/usr/bin/env python

import time
from collections import defaultdict
from dataclasses import dataclass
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


def place_perimeter(
    adj_list: dict[int, set[int]],
    grid: list[list[int]],
    width: int,
    placed: set[int],
    corners: set[int],
    edges: set[int],
):
    grid_width = len(grid[0])
    min_ = (grid_width - width) // 2
    max_ = grid_width - min_ - 1
    print(f"{max_} {min_}")
    corners = corners.copy()
    n = corners.pop()
    placed.add(n)
    row = min_
    grid[row][min_] = n
    # place row
    for col in range(1, max_ + 1):
        adj = adj_list[n]
        for a in adj:
            if a in placed:
                continue
            if a in edges:
                grid[row][col] = a
                n = a
                placed.add(a)
                break
    # place col
    adj = adj_list[n]
    col = max_
    corners -= placed
    if not corners:
        return
    n = corners.pop()
    placed.add(n)
    grid[row][col] = n
    for row in range(1, max_ + 1):
        adj = adj_list[n]
        for a in adj:
            if a in placed:
                continue
            if a in edges:
                grid[row][col] = a
                n = a
                placed.add(a)
                break
    # place row
    adj = adj_list[n]
    row = max_
    corners -= placed
    if not corners:
        return
    n = corners.pop()
    placed.add(n)
    grid[row][col] = n
    for col in range(max_ - 1, min_, -1):
        adj = adj_list[n]
        for a in adj:
            if a in placed:
                continue
            if a in edges:
                grid[row][col] = a
                n = a
                placed.add(a)
                break
    # place col
    adj = adj_list[n]
    col = min_
    corners -= placed
    if not corners:
        return
    n = corners.pop()
    placed.add(n)
    grid[row][col] = n
    for row in range(max_ - 1, min_, -1):
        adj = adj_list[n]
        for a in adj:
            if a in placed:
                continue
            if a in edges:
                grid[row][col] = a
                n = a
                placed.add(a)
                break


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
        # if width == 3:
        #     row_off, col_off = 20, 10
        #     grid[0][1] = 1
        #     grid[2][0] = 2
        #     grid[0][2] = 3
        # else:
        #     row_off, col_off = 30, 29
        #     grid[0][18] = 1
        #     grid[29][0] = 2
        #     grid[5][27] = 3
        placed = set()
        corners = set(self.corners())
        edges = set(self.edges())

        def placed_count(n: int):
            return sum(1 for x in self.d[n] if x in placed)

        place_perimeter(self.d, grid, width, placed, corners, edges)
        for _ in range(width // 2):
            corners = {x for x in self.d if x not in placed and placed_count(x) > 1}
            edges = {x for x in self.d if x not in placed and placed_count(x) == 1}
            width -= 2
            place_perimeter(self.d, grid, width, placed, corners, edges)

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
    adj.print()
    # for line in input:
    #     print(line)
    return 0


def _test():
    def assert_eq(a, b):
        assert a == b, f"{a} != {b}"

    assert_eq(part_1(CONTROL_1), 6)
    assert_eq(part_2(CONTROL_1), 6)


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
