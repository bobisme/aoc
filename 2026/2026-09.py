#!/usr/bin/env python

from collections import deque
from collections.abc import Generator, Sequence
from dataclasses import dataclass
import time
from typing import LiteralString, Optional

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

# Which two directions each shape connects
SHAPES = {
    "L": (up, right),
    "|": (up, down),
    "J": (up, left),
    "F": (right, down),
    "-": (right, left),
    "7": (down, left),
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

    def has_connection(self, r: int, c: int) -> bool:
        if not (0 <= r < len(self.g)) or not (0 <= c < len(self.g[0])):
            return False
        return self.g[r][c] in ("-", "|", "F", "7", "L", "J")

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
                and self.has_connection(r, c - 1)
                and self.has_connection(r, c + 1)
            ):
                options.append("-")
            if (
                "U" in dirs
                and "D" in dirs
                and self.has_connection(r - 1, c)
                and self.has_connection(r + 1, c)
            ):
                options.append("|")
            if (
                "U" in dirs
                and "R" in dirs
                and self.has_connection(r - 1, c)
                and self.has_connection(r, c + 1)
            ):
                options.append("L")
            if (
                "U" in dirs
                and "L" in dirs
                and self.has_connection(r - 1, c)
                and self.has_connection(r, c - 1)
            ):
                options.append("J")
            if (
                "D" in dirs
                and "R" in dirs
                and self.has_connection(r + 1, c)
                and self.has_connection(r, c + 1)
            ):
                options.append("F")
            if (
                "D" in dirs
                and "L" in dirs
                and self.has_connection(r + 1, c)
                and self.has_connection(r, c - 1)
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
        connected = {d: self.has_connection(*d(pos)) for d in DIRS}
        broken = {d: self.is_broken(*d(pos)) for d in DIRS}

        # Pass 1: both ends confirmed -> unambiguous, stop at the first match
        for shape, (a, b) in SHAPES.items():
            if connected[a] and connected[b]:
                yield shape
                return

        # Pass 2: one end confirmed, the other end points at a broken neighbor
        for shape, (a, b) in SHAPES.items():
            if (connected[a] and broken[b]) or (broken[a] and connected[b]):
                yield shape

    def print(self):
        for row in self.g:
            print(*row, sep="")
        print()

    def copy(self):
        return Grid([row.copy() for row in self.g])


def place_easy(grid: list[list[str]]):
    w, h = len(grid[0]), len(grid)

    G = Grid(grid)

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
        for r in range(h):
            for c in range(w):
                if grid[r][c] != ".":
                    continue
                options = G.options((r, c))
                if len(options) == 1:
                    grid[r][c] = options[0]
                    changed = True


def part_1(input: Input):
    grid: list[list[str]] = [list(line) for line in input]
    place_easy(grid)
    return print_time(grid)


def finish_trace(grid: Grid):
    w, h = len(grid.g[0]), len(grid.g)
    size = w * h

    @dataclass(slots=True, frozen=True)
    class Item:
        pos: tuple[int, int]  # row, col
        trace: str
        prev: Optional["Item"] = None
        from_dir: str | None = None
        placed: int = 0

    visited = {
        (r, c)
        for r in range(len(grid.g))
        for c in range(len(grid.g[0]))
        if grid.g[r][c] == "#"
    }
    q = deque([Item((0, 0), "F", placed=len(visited))])
    print(q)
    while len(q):
        n = q.popleft()
        val = grid[n.pos]
        r, c = n.pos
        # if val in "-|F7JL"
        neighbors = (
            ((r - 1, c), "U"),
            ((r + 1, c), "D"),
            ((r, c - 1), "L"),
            ((r, c + 1), "R"),
        )
        for nn, dir in neighbors:
            nr, nc = nn
            if not (0 <= nr < h) or not (0 <= nc < w):
                continue
            if nn in visited:
                continue
            if grid[nn] == "#":
                continue
            visited.add(nn)
            if val != ".":
                q.append(Item(nn, grid[nn], prev=n, placed=n.placed + 1))
            else:
                q.append(Item(nn, grid[nn], prev=n, placed=n.placed + 1))
        if n.placed == size:
            path = []
            x = n
            while x is not None:
                path.append(x.trace)
                x = x.prev
            return list(reversed(path))
    return []


def part_2(input: Input):
    grid = Grid([list(line) for line in input])
    place_easy(grid.g)
    path = finish_trace(grid)
    print(f"{path=}")
    print(f"{list(grid.shapes_at((1,1)))=}")
    grid.print()
    return print_time(grid.g)


def _test():
    def assert_eq(a, b):
        assert a == b, f"{a} != {b}"

    assert_eq(print_time([list("F-7"), list("|#|"), list("L-J")]), 50104)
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
