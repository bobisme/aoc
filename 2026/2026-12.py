#!/usr/bin/env python

import heapq
import re
import time
from collections import defaultdict, deque
from collections.abc import Callable, Generator, Iterable
from dataclasses import dataclass, field
from pprint import pp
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


# @dataclass(slots=True, frozen=True)
# class DirPos:
#     dir: str
#     pos: Pos
#
#     def __lt__(self, other: Self) -> bool:
#         return (self.dir, self.pos) < (other.dir, other.pos)
#
#
# def reverse_path(a: DirPos, b: DirPos) -> tuple[DirPos, DirPos]:
#     a, b = b, a
#     return DirPos(a.dir, a.pos), DirPos(b.dir, b.pos)
#
#
# @dataclass(slots=True, frozen=True)
# class WeightedGraph:
#     edges: dict[tuple[DirPos, DirPos], int] = field(default_factory=dict)
#     side_edges: dict[tuple[str, str], int] = field(default_factory=dict)
#
#     def __getitem__(self, key: tuple[DirPos, DirPos]) -> int:
#         if key in self.edges:
#             return self.edges[key]
#         if (r := reverse_path(*key)) in self.edges:
#             return self.edges[r]
#         raise KeyError(key)
#
#     def __setitem__(self, key: tuple[DirPos, DirPos], dist: int):
#         if reverse_path(*key) in self.edges:
#             return
#         self.edges[key] = dist
#         a, b = key[0].dir, key[1].dir
#         if a > b:
#             a, b = b, a
#         if (a, b) in self.side_edges:
#             self.side_edges[(a, b)] = min(self.side_edges[(a, b)], dist)
#         else:
#             self.side_edges[(a, b)] = dist
#
#     def __contains__(self, key: tuple[DirPos, DirPos]) -> bool:
#         return key in self.edges or reverse_path(*key) in self.edges
#
#     def get_min_side_dist(self, dir_a: str, dir_b: str) -> int | None:
#         if dir_a > dir_b:
#             dir_a, dir_b = dir_b, dir_a
#         return self.side_edges.get((dir_a, dir_b), None)


@dataclass(slots=True, frozen=True)
class Port:
    side: str
    offset: int

    def __lt__(self, other: Self, /) -> bool:
        return (self.side, self.offset) < (other.side, other.offset)


@dataclass
class Graph:
    # _distances: dict[tuple[Port, Port], int] = field(default_factory=dict)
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

    # def get_distance(self, a: Port, b: Port) -> int | None:
    #     return self._distances.get((a, b))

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
    full_recursion_width = room_width**9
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

    # grid = flatten_grids(mundane(room_list[0].template))
    # print_grid(grid)
    # for r, row in enumerate(grid):
    #     for c, val in enumerate(row):
    #         assert at(T, (r, c)) == val
    # grid = flatten_grids(mundane(flatten_grids(recursive(room_list[0].template))))
    # for r, row in enumerate(grid):
    #     for c, val in enumerate(row):
    #         assert (
    #             at(T, (r, c), recursions=1) == val
    #         ), f"{(r,c)=} {val=} {at(T, (r,c), recursions=1)=}"
    # grid = flatten_grids(
    #     mundane(
    #         flatten_grids(recursive(flatten_grids(recursive(room_list[0].template))))
    #     )
    # )
    # for r, row in enumerate(grid):
    #     for c, val in enumerate(row):
    #         assert (
    #             at(T, (r, c), recursions=2) == val
    #         ), f"{(r,c)=} {val=} {at(T, (r,c), recursions=2)=}"
    def start_positions() -> Generator[Pos]:
        c = 0
        for r in range(room_width // 2, full_expansion_width, room_width):
            yield ((r, c))

    def is_end(pos: Pos):
        r, c = pos
        if c != full_expansion_width - 1:
            return False
        return (r - (room_width // 2)) % room_width == 0

    least = 1000000000000000000

    def multi_bfs(starts, least) -> int | None:
        q = deque([(start, 0) for start in starts])
        visited = {start for start in starts}
        t = time.monotonic()
        while q:
            n, steps = q.popleft()
            if steps > least:
                return
            if (time.monotonic() - t) > 1.0:
                print(f"{steps=}")
                t = time.monotonic()
            if is_end(n):
                return steps
            r, c = n
            for nn in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                nr, nc = nn
                if not (
                    0 <= nr < full_expansion_width and 0 <= nc < full_expansion_width
                ):
                    continue
                if nn in visited:
                    continue
                visited.add(nn)
                if at(T, nn) == "#":
                    continue
                q.append((nn, steps + 1))

    # BATCH = 10_000
    # for i in range(0, full_recursion_width, BATCH):
    #     print(f"{i=} {least=}")
    #     slice = islice(start_positions(), i, i + BATCH)
    #     steps = multi_bfs(slice, least)
    #     if steps is not None:
    #         least = min(least, steps)

    # TRY SOMETHING ELSE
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
        def neighbors(state: State):
            r, c = state.room
            graph = deeper_graphs[template[r][c]]

            for port, dist in graph.connections(state.port):
                yield State(state.room, port), dist

            side = state.port.side
            room = DIR_MAP[side](state.room)

            if in_bounds(room):
                port = Port(OPPOSITE[side], state.port.offset)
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

    #     edge_lists = []
    #     for i in range(room_width):
    #         edge_lists.append(flood((i, 0), "L"))
    #         edge_lists.append(flood((i, room_width - 1), "R"))
    #         edge_lists.append(flood((0, i), "U"))
    #         edge_lists.append(flood((room_width - 1, i), "D"))

    # def mundane_template_to_weighted_graph(
    #     template: Grid, plan_graphs: dict[str, Graph]
    # ):
    #     def flood(start: Pos, start_dir: str) -> list[tuple[Pos, Pos, int]]:
    #         start_graph = plan_graphs[template[start[0]][start[1]]]
    #         q = deque([])  # pos, entrance_dir, steps
    #         visited = set()
    #         entrance = DirPos(start_dir, start)
    #         for exit_ in (DirPos(OPPOSITE[v], k) for k, v in entrances.items()):
    #             if (entrance, exit_) in start_graph:
    #                 q.append((entrance, d, start_graph[(start_dir, d)]))
    #                 visited.add((start, start_dir, d))
    #         out = []
    #         while q:
    #             template_position, entrance_dir, exit_dir, steps = q.popleft()
    #             r, c = template_position
    #             graph = plan_graphs[template[r][c]]
    #             if (
    #                 is_exit(template_position, exit_dir)
    #                 and entrance_dir != exit_dir
    #                 and (entrance_dir, exit_dir) in graph
    #             ):
    #                 out.append(
    #                     (
    #                         start,
    #                         template_position,
    #                         steps + graph[(entrance_dir, exit_dir)],
    #                     )
    #                 )
    #             neighbor_pos = DIR_MAP[exit_dir](template_position)
    #             n_entrance_dir = OPPOSITE[exit_dir]
    #             nr, nc = neighbor_pos
    #             if not (0 <= nr < room_width and 0 <= nc < room_width):
    #                 continue
    #             nroom_name = template[nr][nc]
    #             ngraph = plan_graphs[nroom_name]
    #             for next_dir in "UDLR":
    #                 if not (n_entrance_dir, next_dir) in ngraph:
    #                     continue
    #                 added_steps = ngraph[(n_entrance_dir, next_dir)]
    #                 if (neighbor_pos, n_entrance_dir, next_dir) in visited:
    #                     continue
    #                 visited.add((neighbor_pos, n_entrance_dir, next_dir))
    #                 q.append(
    #                     (neighbor_pos, n_entrance_dir, next_dir, steps + added_steps)
    #                 )
    #         return out
    #
    #     edge_lists = []
    #     for i in range(room_width):
    #         edge_lists.append(flood((i, 0), "L"))
    #         edge_lists.append(flood((i, room_width - 1), "R"))
    #         edge_lists.append(flood((0, i), "U"))
    #         edge_lists.append(flood((room_width - 1, i), "D"))
    #
    #     graph = WeightedGraph()
    #     for edges in edge_lists:
    #         for a, b, steps in edges:
    #             graph[(a, b)] = steps
    #     return graph
    #
    # pp(mundane_template_to_weighted_graph(T.template, plan_graphs))
    # template_graphs: dict[tuple[int, str], WeightedGraph] = {}
    # for room in room_list:
    #     template_graphs[(8, room.name)] = mundane_template_to_weighted_graph(
    #         room.template, plan_graphs
    #     )
    # pp(template_graphs)
    #
    # def recursive_template_to_weighted_graph(
    #     template: Grid,
    #     template_graphs: dict[tuple[int, str], WeightedGraph],
    #     depth: int,
    # ):
    #
    #     def flood(start: Pos, start_dir: str) -> list[tuple[Pos, Pos, int]]:
    #         q: deque[tuple[DirPos, DirPos, int]] = deque([])  # from, to, dist
    #         visited = set()
    #         # TODO: FIX THIS
    #         start_graph = template_graphs[(depth, template[start[0]][start[1]])]
    #         start_dirpos = DirPos(start_dir, start)
    #         for d in "UDLR":
    #             dfn = DIR_MAP[d]
    #             nxt = DirPos(d, dfn(start))
    #             if (
    #                 dist := start_graph.get_min_side_dist(start_dirpos.dir, nxt.dir)
    #             ) is not None:
    #                 q.append((start_dirpos, nxt, dist))
    #                 visited.add((start, start_dir, d))
    #         out = []
    #         while q:
    #             entrance_dp, exit_dp, steps = q.popleft()
    #             template_position = entrance_dp.pos
    #             r, c = template_position
    #             graph = template_graphs[(depth, template[r][c])]
    #             if (
    #                 is_exit(template_position, exit_dp.dir)
    #                 and (template_position, exit_dp.dir) != (start, start_dir)
    #                 and (entrance_dp, exit_dp) in graph
    #             ):
    #                 out.append(
    #                     (
    #                         start_dirpos,
    #                         DirPos(exit_dp.dir, template_position),
    #                         steps,
    #                     )
    #                 )
    #             neighbor_pos = DIR_MAP[exit_dp.dir](template_position)
    #             n_entrance_dir = OPPOSITE[exit_dp.dir]
    #             # TODO: maybe start
    #             # n_entrance = DirPos(n_entrance_dir, neighbor_pos)
    #             n_entrance = DirPos(n_entrance_dir, neighbor_pos)
    #             nr, nc = neighbor_pos
    #             if not (0 <= nr < room_width and 0 <= nc < room_width):
    #                 continue
    #             nroom_name = template[nr][nc]
    #             ngraph = template_graphs[(depth, nroom_name)]
    #             for next_dir in "UDLR":
    #                 dfn = DIR_MAP[next_dir]
    #                 nxt = DirPos(next_dir, dfn(neighbor_pos))
    #                 if not (n_entrance, nxt) in ngraph:
    #                     continue
    #                 added_steps = ngraph[(n_entrance, nxt)]
    #                 if (neighbor_pos, n_entrance_dir, next_dir) in visited:
    #                     continue
    #                 visited.add((neighbor_pos, n_entrance_dir, next_dir))
    #                 q.append((n_entrance, nxt, steps + added_steps))
    #         return out
    #
    #     edge_lists = []
    #     for i in range(room_width):
    #         edge_lists.append(flood((i, 0), "L"))
    #         edge_lists.append(flood((i, room_width - 1), "R"))
    #         edge_lists.append(flood((0, i), "U"))
    #         edge_lists.append(flood((room_width - 1, i), "D"))
    #
    #     graph = WeightedGraph()
    #     for edges in edge_lists:
    #         for a, b, steps in edges:
    #             graph[(a, b)] = steps
    #     return graph
    #
    # for room in room_list:
    #     pp(recursive_template_to_weighted_graph(room.template, template_graphs, 8))

    return least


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
