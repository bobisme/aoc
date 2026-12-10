#!/usr/bin/env python

import heapq
import time
from collections import deque
from dataclasses import dataclass
from functools import cache
from typing import LiteralString

Input = list[str] | list[LiteralString]

CONTROL_1: Input = """\
###################
#@#...#@....#@....#
#.#.#.#.###.#.#####
#...#.#.#.#.#.#...#
#.#####.#.#.#.#.#.#
#....S#...#S#...#S#
###################

#########################
#@..#.#@....#@..#.#@....#
#.###.#.#####.#.#.#####.#
#.....#.#...#.#.#.#.#...#
#####.#.#.###.###.#.#.###
#....S#....S#....S#....S#
#########################

#########################
#@..#...#@....#.#@......#
#.#.#.#.#.#####.#.#.#####
#.#...#.#.#.....#.#.....#
#.#######.#.###.#.#####.#
#...#...#.#...#.#.#...#.#
#.#.#.###.###.#.#.###.#.#
#.#....S#.....#S#...#..S#
#########################
""".splitlines()

Pos = tuple[int, int]  # row, col


def up(rc: Pos) -> Pos:
    return (rc[0] - 1, rc[1])


def down(rc: Pos) -> Pos:
    return (rc[0] + 1, rc[1])


def left(rc: Pos) -> Pos:
    return (rc[0], rc[1] - 1)


def right(rc: Pos) -> Pos:
    return (rc[0], rc[1] + 1)


DIRS = {up, down, left, right}

OPPOSITE = {
    up: down,
    down: up,
    left: right,
    right: left,
}


@dataclass
class Grid:
    robots: list[Pos]
    shelters: list[Pos]
    g: list[list[str]]

    @staticmethod
    def from_lines(lines: list[str]) -> "Grid":
        robots = []
        shelters = []
        for r in range(len(lines)):
            for c in range(len(lines[0])):
                if lines[r][c] == "@":
                    robots.append((r, c))
                if lines[r][c] == "S":
                    shelters.append((r, c))
        G = Grid(robots, shelters, [list(line) for line in lines])
        for bot in robots:
            G.g[bot[0]][bot[1]] = "."
        for shelter in shelters:
            G.g[shelter[0]][shelter[1]] = "."
        return G

    def copy(self) -> "Grid":
        return Grid(self.robots, self.shelters, self.g)

    def __repr__(self) -> str:
        lines = self.g.copy()
        for bot in self.robots:
            lines[bot[0]][bot[1]] = "@"
        for shelter in self.shelters:
            lines[shelter[0]][shelter[1]] = "S"
        return "\n".join("".join(line) for line in lines)

    def __getitem__(self, key: Pos) -> str:
        return self.g[key[0]][key[1]]

    def in_bounds(self, pos: Pos) -> bool:
        return 0 <= pos[0] < len(self.g) and 0 <= pos[1] < len(self.g[0])

    def is_on_path(self, pos: Pos) -> bool:
        return self[pos] == "."

    def find_shelter(self, robot_idx: int) -> int:  # move count
        pos = self.robots[robot_idx]
        q = deque([(pos, 0)])  # pos, steps
        visited = {pos}
        while len(q):
            pos, steps = q.popleft()
            if pos == self.shelters[robot_idx]:
                return steps
            for d in DIRS:
                nxt = d(pos)
                if nxt not in visited and self.is_on_path(nxt):
                    q.append((nxt, steps + 1))
                    visited.add(nxt)
        return -1

    def all_sheltered(self) -> bool:
        return all(robot == self.shelters[i] for i, robot in enumerate(self.robots))

    def find_all_shelters(self) -> int:
        "A*"

        @cache
        def distance(pos, i):
            q = deque([(pos, 0)])  # pos, steps
            visited = {pos}
            while len(q):
                pos, steps = q.popleft()
                if pos == self.shelters[i]:
                    return steps
                for d in DIRS:
                    nxt = d(pos)
                    if nxt not in visited and self.is_on_path(nxt):
                        q.append((nxt, steps + 1))
                        visited.add(nxt)
            return -1

        def heuristic(positions):
            return max(distance(p, i) for i, p in enumerate(positions))

        start = tuple(self.robots)
        shelters = tuple(self.shelters)
        open_set = [(heuristic(start), 0, start)]  # f_score, g_score==steps, pos
        g_score = {start: 0}

        while open_set:
            _, steps, curr_pos = heapq.heappop(open_set)
            if steps != g_score[curr_pos]:
                continue  # stale queue entry
            if curr_pos == shelters:
                return steps
            for d in DIRS:
                nxt = tuple(d(p) if self.is_on_path(d(p)) else p for p in curr_pos)
                tentative_g_score = steps + 1
                if tentative_g_score < g_score.get(nxt, 100000000000000):
                    g_score[nxt] = tentative_g_score
                    f_score = tentative_g_score + heuristic(nxt)
                    heapq.heappush(open_set, (f_score, tentative_g_score, nxt))
        return -1


def parse(input: Input):
    grids = []
    grid = []
    i = 0
    while i < len(input):
        line = input[i]
        if line == "":
            grids.append(grid)
            grid = []
        else:
            grid.append(line)
        i += 1
    grids.append(grid)
    return [Grid.from_lines(lines) for lines in grids]


def part_1(input: Input):
    grids = parse(input)
    out = 1
    for grid in grids:
        grid_sum = 0
        for i in range(len(grid.robots)):
            grid_sum += grid.find_shelter(i)
        out *= grid_sum
    return out


def part_2(input: Input):
    grids = parse(input)
    out = 1
    for i, grid in enumerate(grids):
        out *= grid.find_all_shelters()
    return out


def _test():
    def assert_eq(a, b):
        assert a == b, f"{a} != {b}"

    assert_eq(part_1(CONTROL_1), 48384)
    assert_eq(part_2(CONTROL_1), 21 * 16 * 34)


def run(fn, year=2026, day=10, part=0):
    start = time.perf_counter_ns()
    res = fn()
    elapsed_ns = time.perf_counter_ns() - start
    print(f"{year}\t{day}\t{part}\t{res}\t{elapsed_ns}")
    return res


if __name__ == "__main__":
    with open("2026-10.input") as f:
        input_file = [line.rstrip("\n") for line in f]
    _test()
    run(lambda: part_1(input_file), part=1)
    run(lambda: part_2(input_file), part=2)
