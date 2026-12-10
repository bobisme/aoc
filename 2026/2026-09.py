#!/usr/bin/env python

import sys
import time
from collections.abc import Generator
from dataclasses import dataclass, field
from typing import LiteralString

sys.setrecursionlimit(100_000)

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

UNICODE_TRANS = str.maketrans("-|JF7L.#", "─│┘┌┐└·█")
TIMES = {
    "|": 2,
    "-": 3,
    "F": 5,
    "7": 7,
    "L": 11,
    "J": 13,
}


def up(rc: tuple[int, int]) -> tuple[int, int]:
    return (rc[0] - 1, rc[1])


def down(rc: tuple[int, int]) -> tuple[int, int]:
    return (rc[0] + 1, rc[1])


def left(rc: tuple[int, int]) -> tuple[int, int]:
    return (rc[0], rc[1] - 1)


def right(rc: tuple[int, int]) -> tuple[int, int]:
    return (rc[0], rc[1] + 1)


DIRS = {up, down, left, right}

OPPOSITE = {
    up: down,
    down: up,
    left: right,
    right: left,
}

# Which two directions each shape connects
OUT_DIRS = {
    "L": (up, right),
    "|": (up, down),
    "J": (up, left),
    "F": (right, down),
    "-": (right, left),
    "7": (down, left),
}
OPENINGS = {
    up: "|LJ",
    down: "|F7",
    left: "-J7",
    right: "-LF",
}

Pos = tuple[int, int]  # row, col


@dataclass
class Grid:
    g: list[list[str]]

    width: int = field(init=False)
    height: int = field(init=False)
    history: list[Pos] = field(default_factory=list)

    def __post_init__(self):
        self.width = len(self.g[0])
        self.height = len(self.g)

    def __getitem__(self, key: tuple[int, int]) -> str:
        return self.g[key[0]][key[1]]

    def __setitem__(self, key: tuple[int, int], val):
        self.history.append(key)
        self.g[key[0]][key[1]] = val

    def open_dirs(self, r: int, c: int) -> list[str]:
        w, h = len(self.g[0]), len(self.g)
        out = []
        if r - 1 >= 0 and self.g[r - 1][c] in (".", "F", "7", "|"):
            out.append("U")
        if r + 1 < h and self.g[r + 1][c] in (".", "J", "L", "|"):
            out.append("D")
        if c - 1 >= 0 and self.g[r][c - 1] in (".", "F", "L", "-"):
            out.append("L")
        if c + 1 < w and self.g[r][c + 1] in (".", "7", "J", "-"):
            out.append("R")
        return out

    def has_connection(self, rc, from_) -> bool:
        r, c = rc
        if not (0 <= r < len(self.g)) or not (0 <= c < len(self.g[0])):
            return False
        return self.g[r][c] in OPENINGS.get(from_, "")

    def is_broken(self, r: int, c: int) -> bool:
        if not (0 <= r < len(self.g)) or not (0 <= c < len(self.g[0])):
            return False
        return self.g[r][c] == "."

    def options(self, pos: tuple[int, int]) -> list[str]:
        return list(self.shapes_at(pos))

    def shapes_at(self, pos):
        required = {d for d in DIRS if self.has_connection(d(pos), OPPOSITE[d])}
        if len(required) > 2:
            return

        allowed = required | {d for d in DIRS if self.is_broken(*d(pos))}

        for shape, dirs in OUT_DIRS.items():
            if required.issubset(dirs) and allowed.issuperset(dirs):
                yield shape

    def print(self):
        for row in self.g:
            print(*row, sep="")
        print()

    def printu(self):
        for row in self.g:
            print(*(x.translate(UNICODE_TRANS) for x in row), sep="")
        print()

    def copy(self):
        return Grid([row.copy() for row in self.g])

    def time(self) -> int:
        def factor(row: int, col: int) -> int:
            return 1 + row + 1000 * col

        out = 0
        for r, row in enumerate(self.g):
            for c, val in enumerate(row):
                t = TIMES.get(val, 0)
                out += t * factor(r, c)

        return out

    def all_positions(self) -> Generator[Pos]:
        for r in range(len(self.g)):
            for c in range(len(self.g[0])):
                yield (r, c)

    def in_bounds(self, pos: Pos) -> bool:
        return 0 <= pos[0] < len(self.g) and 0 <= pos[1] < len(self.g[0])

    def has_loop(self) -> bool:
        visited = {}

        def get_trace(start: Pos) -> set[Pos]:
            trace = {start}
            dirs = OUT_DIRS[self[start]]

            def inner(pos: Pos) -> list[Pos]:
                if not self.in_bounds(pos):
                    return []
                if self[pos] == ".":
                    return []
                trace.add(pos)
                for d in OUT_DIRS[self[start]]:
                    if d(pos) in trace:
                        continue
                    out = inner(d(pos))
                    if out:
                        return [pos] + out
                return []

            path = inner(dirs[0](pos)) + [pos] + inner(dirs[1](pos))
            if len(trace) != len(set(path)):
                raise ValueError("loop")
            return trace

        for pos in self.all_positions():
            if pos in visited:
                continue
            if self[pos] in (".", "#"):
                continue
            try:
                trace = get_trace(pos)
            except ValueError:
                return True
            visited |= trace
        return False

    def place_easy(self):
        w, h = len(self.g[0]), len(self.g)

        # place corners
        if self.g[0][0] == ".":
            self.g[0][0] = "F"
        if self.g[0][w - 1] == ".":
            self.g[0][w - 1] = "7"
        if self.g[h - 1][w - 1] == ".":
            self.g[h - 1][w - 1] = "J"
        if self.g[h - 1][0] == ".":
            self.g[h - 1][0] = "L"

        changed = True
        round = 0
        while changed:
            changed = False
            round += 1
            for r in range(h):
                for c in range(w):
                    if self.g[r][c] != ".":
                        continue
                    options = self.options((r, c))
                    if len(options) == 1:
                        self.g[r][c] = options[0]
                        changed = True


class DisjointSet:
    def __init__(self, w: int, h: int):
        self.w, self.h = w, h
        self.parent: list[int] = list(range(h * w))
        self.size: list[int] = [1] * (w * h)
        self.history: list[tuple[int, int, int]] = []

    @staticmethod
    def from_grid(grid: Grid) -> "DisjointSet":
        ds = DisjointSet(grid.width, grid.height)
        for pos in grid.all_positions():
            if grid[pos] in (".", "#"):
                continue
            for d in (d for d in OUT_DIRS[grid[pos]] if d in (right, down)):
                nxt = d(pos)
                if not grid.in_bounds(nxt):
                    continue
                if grid[nxt] not in OPENINGS[OPPOSITE[d]]:
                    continue
                is_new_connection = ds.union(pos, nxt)
                if not is_new_connection:
                    raise ValueError("loop")
        return ds

    def index(self, pos: Pos) -> int:
        return pos[0] * self.w + pos[1]

    def pos(self, index: int) -> Pos:
        return divmod(index, self.w)

    def _find(self, i: int) -> int:
        while i != self.parent[i]:
            i = self.parent[i]
        return i

    def find(self, pos: Pos) -> Pos:
        return self.pos(self._find(self.index(pos)))

    def union(self, a: Pos, b: Pos) -> bool:
        ai = self._find(self.index(a))
        bi = self._find(self.index(b))

        if ai == bi:
            return False

        if self.size[ai] < self.size[bi]:
            ai, bi = bi, ai

        self.history.append((ai, bi, self.size[ai]))

        self.parent[bi] = ai
        self.size[ai] += self.size[bi]
        return True

    def connected(self, a: Pos, b: Pos):
        return self._find(self.index(a)) == self._find(self.index(b))

    def snapshot(self) -> int:
        return len(self.history)

    def rollback(self, snapshot: int):
        while len(self.history) > snapshot:
            ai, bi, size = self.history.pop()
            self.parent[bi] = bi
            self.size[ai] = size


def part_1(input: Input):
    grid = Grid([list(line) for line in input])
    grid.place_easy()
    return grid.time()


def finish_trace(grid: Grid):
    w, h = len(grid.g[0]), len(grid.g)
    wall_count = sum(1 for r in range(h) for c in range(w) if grid.g[r][c] == "#")
    target = w * h - wall_count
    start = (0, 0)
    seen: set[tuple[int, int]] = {start}
    path: list[tuple[int, int]] = [start]
    t = time.monotonic()

    disjoint_set = DisjointSet.from_grid(grid)

    def connect_neighbors(pos):
        for d in OUT_DIRS[grid[pos]]:
            nxt = d(pos)

            if not (0 <= nxt[0] < h and 0 <= nxt[1] < w):
                continue

            if grid[nxt] not in OPENINGS[OPPOSITE[d]]:
                continue

            if not disjoint_set.union(pos, nxt):
                root = disjoint_set._find(disjoint_set.index(pos))
                if disjoint_set.size[root] != target:
                    return False

        return True

    def dfs(pos):
        nonlocal t
        if time.monotonic() - t > 0.1:
            t = time.monotonic()
            grid.printu()

        if len(path) == target:
            return True

        for d in OUT_DIRS[grid[pos]]:
            nxt = d(pos)
            if not grid.in_bounds(nxt):
                continue
            if nxt in seen or grid[nxt] == "#":
                continue
            seen.add(nxt)
            path.append(nxt)

            if grid[nxt] in OPENINGS[OPPOSITE[d]]:
                if dfs(nxt):
                    return True
            elif grid[nxt] == ".":
                for shape in grid.shapes_at(nxt):
                    if shape not in OPENINGS[OPPOSITE[d]]:
                        continue

                    snapshot = disjoint_set.snapshot()
                    grid[nxt] = shape
                    if connect_neighbors(nxt) and dfs(nxt):
                        return True
                    disjoint_set.rollback(snapshot)
                    grid[nxt] = "."

            seen.remove(nxt)
            path.pop()
        return False

    if not dfs(start):
        raise ValueError("FAILED SEARCH")


def part_2(input: Input):
    grid = Grid([list(line) for line in input])
    grid.printu()
    grid.place_easy()
    grid.printu()
    path = finish_trace(grid)
    print(f"{path=}")
    print(f"{list(grid.shapes_at((1,1)))=}")
    grid.printu()
    return grid.time()


def _test():
    def assert_eq(a, b):
        assert a == b, f"{a} != {b}"

    assert_eq(Grid([list("F-7"), list("|#|"), list("L-J")]).time(), 50104)
    assert_eq(part_1(CONTROL_1), 290521)
    assert_eq(part_1(CONTROL_2), 1853455)
    assert_eq(part_2(CONTROL_1), 662985)
    assert_eq(part_2(CONTROL_2), 2663193)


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
