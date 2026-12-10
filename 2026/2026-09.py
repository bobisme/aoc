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


@dataclass
class Grid:
    g: list[list[str]]

    width: int = field(init=False)
    height: int = field(init=False)
    history: list[Pos] = field(default_factory=list)
    connections: "DisjointSet" = field(init=False)
    full_trace_len: int = field(init=False)

    def __post_init__(self):
        self.width = len(self.g[0])
        self.height = len(self.g)
        self.connections = DisjointSet.from_grid(self)
        self.full_trace_len = self.width * self.height - sum(
            1 for pos in self.all_positions() if self[pos] == "#"
        )

    def __getitem__(self, key: Pos) -> str:
        return self.g[key[0]][key[1]]

    def __setitem__(self, key: Pos, val):
        self.history.append(key)
        self.g[key[0]][key[1]] = val
        self.connect_neighbors(key)

    def clear(self, pos: Pos):
        self.g[pos[0]][pos[1]] = "."

    def connect_neighbors(self, pos):
        for d in OUT_DIRS[self[pos]]:
            nxt = d(pos)

            if not self.in_bounds(nxt):
                continue

            if self[nxt] not in OPENINGS[OPPOSITE[d]]:
                continue

            if not self.connections.union(pos, nxt):
                root = self.connections._find(self.connections.index(pos))
                if self.connections.size[root] != self.full_trace_len:
                    raise ValueError("loop")

    def snapshot(self):
        return len(self.history), self.connections.snapshot()

    def rollback(self, snapshot: tuple[int, int]):
        gsnap, csnap = snapshot
        self.connections.rollback(csnap)
        while len(self.history) > gsnap:
            pos = self.history.pop()
            self.clear(pos)

    def has_connection(self, rc, from_) -> bool:
        r, c = rc
        if not (0 <= r < len(self.g)) or not (0 <= c < len(self.g[0])):
            return False
        return self.g[r][c] in OPENINGS.get(from_, "")

    def is_broken(self, r: int, c: int) -> bool:
        if not (0 <= r < len(self.g)) or not (0 <= c < len(self.g[0])):
            return False
        return self.g[r][c] == "."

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

    def all_broken(self) -> Generator[Pos]:
        return (pos for pos in self.all_positions() if self[pos] == ".")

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

    def propagate(self, seeds: list[Pos] | None = None):
        if seeds is None:
            seeds = list(self.all_positions())
        work: set[Pos] = {
            pos for pos in seeds if self.in_bounds(pos) and self[pos] == "."
        }
        while work:
            pos = work.pop()
            if self[pos] != ".":
                continue
            options = list(self.shapes_at(pos))
            if not options:
                raise ValueError("no options")
            if len(options) == 1:
                self[pos] = options[0]
                for d in DIRS:
                    nxt = d(pos)
                    if self.in_bounds(nxt) and self[nxt] == ".":
                        work.add(nxt)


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
                ds.union(pos, nxt)
                # is_new_connection = ds.union(pos, nxt)
                # if not is_new_connection:
                #     raise ValueError("loop")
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
    grid.propagate()
    return grid.time()


def finish_trace(grid: Grid):
    def dfs(pos):
        broken = list(grid.all_broken())
        if len(broken) == 0:
            return True

        all_options = {p: list(grid.shapes_at(p)) for p in broken}
        broken.sort(key=lambda p: len(all_options[p]))

        pos = broken[0]
        for shape in all_options[pos]:
            snapshot = grid.snapshot()
            try:
                grid[pos] = shape
                grid.propagate(seeds=[d(pos) for d in DIRS])
                if dfs(pos):
                    return True
            except ValueError:  # loop
                pass
            grid.rollback(snapshot)

    if not dfs((0, 0)):
        raise ValueError("FAILED SEARCH")


def part_2(input: Input):
    grid = Grid([list(line) for line in input])
    grid.printu()
    grid.propagate()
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
