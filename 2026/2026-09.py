#!/usr/bin/env python

import sys
import time
from dataclasses import dataclass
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


ACCEPTS = {
    up: ("|", "F", "7"),
    right: ("-", "J", "7"),
    down: ("|", "L", "J"),
    left: ("-", "L", "F"),
}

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

    def __getitem__(self, key: tuple[int, int]) -> str:
        return self.g[key[0]][key[1]]

    def __setitem__(self, key: tuple[int, int], val):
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
        r, c = pos
        options = []
        dirs = self.open_dirs(r, c)
        if len(dirs) >= 3:
            if (
                "L" in dirs
                and "R" in dirs
                and self.has_connection((r, c - 1), right)
                and self.has_connection((r, c + 1), left)
            ):
                options.append("-")
            if (
                "U" in dirs
                and "D" in dirs
                and self.has_connection((r - 1, c), down)
                and self.has_connection((r + 1, c), up)
            ):
                options.append("|")
            if (
                "U" in dirs
                and "R" in dirs
                and self.has_connection((r - 1, c), down)
                and self.has_connection((r, c + 1), left)
            ):
                options.append("L")
            if (
                "U" in dirs
                and "L" in dirs
                and self.has_connection((r - 1, c), down)
                and self.has_connection((r, c - 1), right)
            ):
                options.append("J")
            if (
                "D" in dirs
                and "R" in dirs
                and self.has_connection((r + 1, c), up)
                and self.has_connection((r, c + 1), left)
            ):
                options.append("F")
            if (
                "D" in dirs
                and "L" in dirs
                and self.has_connection((r + 1, c), up)
                and self.has_connection((r, c - 1), right)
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
        return options

    def shapes_at(self, pos):
        connected = {d: self.has_connection(d(pos), OPPOSITE[d]) for d in DIRS}
        broken = {d: self.is_broken(*d(pos)) for d in DIRS}

        # Pass 1: both ends confirmed -> unambiguous, stop at the first match
        for shape, (a, b) in OUT_DIRS.items():
            if connected[a] and connected[b]:
                yield shape
                return

        # Pass 2: one end confirmed, the other end points at a broken neighbor
        for shape, (a, b) in OUT_DIRS.items():
            if (connected[a] and broken[b]) or (broken[a] and connected[b]):
                yield shape

    def print(self):
        for row in self.g:
            print(*row, sep="")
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
        # for _ in range(1):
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

    def dfs(pos):
        if len(path) == target:
            return True

        for d in OUT_DIRS[grid[pos]]:
            nxt = d(pos)
            if not (0 <= nxt[0] < h and 0 <= nxt[1] < w):
                continue
            if nxt in seen or grid[nxt] == "#":
                continue
            seen.add(nxt)
            path.append(nxt)
            if grid[nxt] != ".":
                if dfs(nxt):
                    return True
            else:
                for shape in grid.shapes_at(nxt):
                    grid[nxt] = shape
                    if dfs(nxt):
                        return True
                grid[nxt] = "."
            seen.remove(nxt)
            path.pop()
        return False

    if not dfs(start):
        raise ValueError("FAILED SEARCH")


def part_2(input: Input):
    grid = Grid([list(line) for line in input])
    grid.place_easy()
    path = finish_trace(grid)
    print(f"{path=}")
    print(f"{list(grid.shapes_at((1,1)))=}")
    grid.print()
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
