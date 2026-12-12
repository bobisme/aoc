#!/usr/bin/env python

import re
import time
from dataclasses import dataclass
from typing import LiteralString

Input = list[str] | list[LiteralString]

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


@dataclass
class Room:
    name: str
    template: list[str]
    plan: list[str]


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
            template.append(line)
            i += 1
        plan = []
        for line in input[i:]:
            if line == "":
                i += 2
                rooms.append(Room(found, template, plan))
                plan = []
                template = []
                break
            plan.append(line)
            i += 1
    rooms.append(Room(found, template, plan))
    return rooms


def print_grid(grid):
    for row in grid:
        print(*row, sep="")


def print_grids(grids):
    print_grid(flatten_grids(grids))


def flatten_grids(grids):
    grid_w, grid_h = len(grids[0][0][0]), len(grids[0][0])
    w, h = len(grids[0]) * grid_w, len(grids) * grid_h
    for r in range(h):
        row = []
        for c in range(w):
            gc = c // grid_w
            gr = r // grid_h
            grid_c_idx = c % grid_w
            grid_r_idx = r % grid_h
            row.append(grids[gr][gc][grid_r_idx][grid_c_idx])
        yield row


def part_1(input: Input):
    room_list = parse(input)
    rooms = {r.name: r for r in room_list}
    for room in room_list:
        print(room)

    def mundane(template: list[str]):
        return [[rooms[cell].plan for cell in row] for row in template]

    def recursive(template: list[str]):
        return [[rooms[cell].template for cell in row] for row in template]

    print_grids(mundane(room_list[0].template))
    print_grids(recursive(room_list[0].template))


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
