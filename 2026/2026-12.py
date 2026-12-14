#!/usr/bin/env python

from functools import cache
import heapq
import re
import time
from collections import deque
from collections.abc import Callable, Generator
from dataclasses import dataclass, field
from typing import LiteralString, Self

type Input = list[str] | list[LiteralString]

CONTROL_1: Input = """\
Room "T":

92tt9
2929t
TTt2T
ttt29
99t9t

##.##
##..#
..#..
#...#
##.##


Room "t":

t9tt9
9t2tt
t9t9t
tt22t
9tt29

##.##
##..#
..#..
#..##
##.##


Room "9":

92229
ttt9t
t2ttt
t9t29
9tt9t

##.##
###.#
..#..
#.###
##.##


Room "2":

92299
222t2
222t2
9t222
29229

##.##
#..##
..#..
##..#
##.##
""".splitlines()

type Grid = list[list[str]]


@dataclass
class Room:
    name: str
    template: Grid
    plan: Grid


def parse(input: Input) -> list[Room]:
    rooms = []

    found = ""
    template = []
    plan = []
    i = 0
    while i < len(input):
        found = re.findall(r'Room "(\w)":', input[i])[0]
        i += 2
        template = []
        for line in input[i:]:
            if line == "":
                i += 1
                break
            template.append(list(line))
            i += 1
        plan = []
        for line in input[i:]:
            if line == "":
                i += 2
                rooms.append(Room(found, template, plan))
                plan = []
                template = []
                break
            plan.append(list(line))
            i += 1
    rooms.append(Room(found, template, plan))
    return rooms


def print_grid(grid):
    for row in grid:
        print(*row, sep="")


def print_grids(grids):
    print_grid(flatten_grids(grids))


def flatten_grids(grids) -> Grid:
    grid_w, grid_h = len(grids[0][0][0]), len(grids[0][0])
    w, h = len(grids[0]) * grid_w, len(grids) * grid_h
    out = [[]] * h
    for r in range(h):
        row = [""] * w
        for c in range(w):
            gc = c // grid_w
            gr = r // grid_h
            grid_c_idx = c % grid_w
            grid_r_idx = r % grid_h
            row[c] = grids[gr][gc][grid_r_idx][grid_c_idx]
        out[r] = row
    return out


type Pos = tuple[int, int]  # row, col

type Dir = Callable[[Pos], Pos]


def up(rc: Pos) -> Pos:
    return (rc[0] - 1, rc[1])


def down(rc: Pos) -> Pos:
    return (rc[0] + 1, rc[1])


def left(rc: Pos) -> Pos:
    return (rc[0], rc[1] - 1)


def right(rc: Pos) -> Pos:
    return (rc[0], rc[1] + 1)


DIRS: tuple[Dir, Dir, Dir, Dir] = (up, down, left, right)

DIR_MAP = {
    "U": up,
    "D": down,
    "L": left,
    "R": right,
}

OPPOSITE = {
    "U": "D",
    "D": "U",
    "L": "R",
    "R": "L",
}


@dataclass(slots=True, frozen=True)
class Port:
    side: str
    offset: int

    def __lt__(self, other: Self, /) -> bool:
        return (self.side, self.offset) < (other.side, other.offset)


@dataclass
class Graph:
    _connections: dict[Port, dict[Port, int]] = field(default_factory=dict)

    def add_edge(self, a: Port, b: Port, dist: int):
        # self._distances[(a, b)] = dist
        if a not in self._connections:
            self._connections[a] = {b: dist}
        else:
            self._connections[a][b] = dist
        if b not in self._connections:
            self._connections[b] = {a: dist}
        else:
            self._connections[b][a] = dist

    def connections(self, a: Port) -> Generator[tuple[Port, int]]:
        if a not in self._connections:
            return
        yield from self._connections[a].items()

    def degree(self, v: Port) -> int:
        if v not in self._connections:
            return 0
        return len(self._connections[v])


def part_1(input: Input):
    room_list = parse(input)
    room_width = len(room_list[0].plan[0])
    full_expansion_width = room_width**10

    rooms = {r.name: r for r in room_list}

    def mundane(template: Grid):
        return [[rooms[cell].plan for cell in row] for row in template]

    def recursive(template: Grid):
        return [[rooms[cell].template for cell in row] for row in template]

    widths = tuple(room_width**i for i in range(9, 0, -1))

    def at(room: Room, pos: Pos, recursions=8) -> str:
        r, c = pos

        for width in widths:
            room = rooms[room.template[r // width][c // width]]
            r %= width
            c %= width
        return room.plan[r][c]

    T = rooms["T"]

    def start_positions() -> Generator[Pos]:
        c = 0
        for r in range(room_width // 2, full_expansion_width, room_width):
            yield ((r, c))

    def is_end(pos: Pos):
        r, c = pos
        if c != full_expansion_width - 1:
            return False
        return (r - (room_width // 2)) % room_width == 0

    entrances: dict[Pos, str] = {
        (0, room_width // 2): "U",
        (room_width - 1, room_width // 2): "D",
        (room_width // 2, 0): "L",
        (room_width // 2, room_width - 1): "R",
    }

    def plan_to_graph(plan: Grid) -> Graph:
        def flood(start: Pos) -> list[tuple[str, str, int]]:
            q = deque([(start, 0)])  # pos, steps
            visited = {start}
            out = []
            while q:
                pos, steps = q.popleft()
                if pos != start and pos in entrances:
                    out.append((entrances[start], entrances[pos], steps))
                r, c = pos
                for nn in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                    nr, nc = nn
                    if not (0 <= nr < room_width and 0 <= nc < room_width):
                        continue
                    if nn in visited:
                        continue
                    visited.add(nn)
                    if plan[nr][nc] == "#":
                        continue
                    q.append((nn, steps + 1))

            return out

        graph = Graph()
        for entrance in entrances:
            distances = flood(entrance)
            for a, b, dist in distances:
                graph.add_edge(Port(a, 0), Port(b, 0), dist)
        return graph

    plan_graphs = {r.name: plan_to_graph(r.plan) for r in room_list}

    def is_exit(pos: Pos, dir: str) -> bool:
        return (
            (pos[0] == 0 and dir == "U")
            or (pos[0] == room_width - 1 and dir == "D")
            or (pos[1] == 0 and dir == "L")
            or (pos[1] == room_width - 1 and dir == "R")
        )

    @dataclass(slots=True, frozen=True)
    class State:
        room: Pos
        port: Port

        def __lt__(self, other: Self, /):
            return (self.room, self.port) < (other.room, other.port)

    @dataclass(slots=True, frozen=True)
    class Item:
        dist: int
        state: State

        def __lt__(self, other: Self, /):
            return self.dist < other.dist

    def in_bounds(pos: Pos):
        r, c = pos
        return 0 <= r < room_width and 0 <= c < room_width

    def template_graph(
        template: Grid, deeper_graphs: dict[str, Graph], child_port_count: int
    ):
        @cache
        def neighbors(state: State):
            r, c = state.room
            graph = deeper_graphs[template[r][c]]

            for port, dist in graph.connections(state.port):
                yield State(state.room, port), dist

            side = state.port.side
            room = DIR_MAP[side](state.room)

            if in_bounds(room):
                nr, nc = room
                port = Port(OPPOSITE[side], state.port.offset)
                if port in deeper_graphs[template[nr][nc]]._connections:
                    yield State(room, port), 1

        def parent_port(state: State) -> Port:
            r, c = state.room
            side = state.port.side
            i = c if side in "UD" else r
            return Port(side, i * child_port_count + state.port.offset)

        def flood(start: State) -> Generator[tuple[State, int]]:
            q: list[Item] = [Item(0, start)]  # state, dist
            distances = {start: 0}
            while q:
                item = heapq.heappop(q)
                dist = item.dist
                state = item.state
                if dist != distances[state]:
                    continue
                if state != start and is_exit(state.room, state.port.side):
                    yield state, dist
                for nxt, added_dist in neighbors(state):
                    next_dist = dist + added_dist
                    if next_dist < distances.get(nxt, float("Inf")):
                        distances[nxt] = next_dist
                        heapq.heappush(q, Item(next_dist, nxt))

        def boundary_states():
            for r in range(room_width):
                for c in range(room_width):
                    graph = deeper_graphs[template[r][c]]
                    for port in graph._connections:
                        if is_exit((r, c), port.side):
                            yield State((r, c), port)

        graph = Graph()
        for start in boundary_states():
            a = parent_port(start)
            for end, dist in flood(start):
                b = parent_port(end)
                graph.add_edge(a, b, dist)
        return graph

    next_level = plan_graphs
    for i in range(8):
        # print("LEVEL", i)
        next_level = {
            room.name: template_graph(room.template, next_level, room_width**i)
            for room in room_list
        }
        # pp(next_level)
    # print("SEARCH")
    T_graph = template_graph(T.template, next_level, room_width**8)
    # pp(T_graph)
    # BE LAZY AND ASSUME ONE PATH
    a = next(iter(T_graph._connections.values()))
    b = next(iter(a.values()))
    return b


def _test():
    def assert_eq(a, b):
        assert a == b, f"{a} != {b}"

    assert_eq(part_1(CONTROL_1), 19472200)


def run(fn, year=2026, day=12, part=0):
    start = time.perf_counter_ns()
    res = fn()
    elapsed_ns = time.perf_counter_ns() - start
    print(f"{year}\t{day}\t{part}\t{res}\t{elapsed_ns}")
    return res


if __name__ == "__main__":
    with open("2026-12.input") as f:
        input_file = [line.rstrip("\n") for line in f]
    _test()
    run(lambda: part_1(input_file), part=1)
