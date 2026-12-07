#!/usr/bin/env python

import time
from functools import reduce
from collections import defaultdict, deque
from pprint import pp
from dataclasses import dataclass
from itertools import combinations
from typing import Literal, LiteralString, Self

Input = list[str] | list[LiteralString]

CONTROL_1: Input = """\
A is at 10606,13707
B is +17,-161 from A
C is -91,+60 from D
E is at 10379,13888
G is +0,-0 from H
SHOVEL is between F and C
F is at 9960,13817
D is between E and B
""".splitlines()


def get_coords(input: Input):
    insts: dict[str, str] = {}
    for line in input:
        thing, _ = line.split(" ", 1)
        insts[thing] = line

    depends: dict[str, set[str]] = defaultdict(set)
    rev_dep: dict[str, set[str]] = defaultdict(set)

    for line in input:
        if "is at" in line:
            thing, _ = line.split(" is at ")
            depends[thing] = set()
        if "from" in line:
            thing, rest = line.split(" is ")
            _, other = rest.split(" from ")
            depends[thing] = {other}
            rev_dep[other].add(thing)
        elif "is between" in line:
            thing, rest = line.split(" is between ")
            other_1, other_2 = rest.split(" and ")
            depends[thing] = {other_1, other_2}
            rev_dep[other_1].add(thing)
            rev_dep[other_2].add(thing)

    sorted = []
    no_incoming = {k for k, v in depends.items() if len(v) == 0}

    while len(no_incoming) > 0:
        n = no_incoming.pop()
        sorted.append(n)
        for m, v in depends.items():
            if n not in v:
                continue
            v.remove(n)
            if len(depends.get(m, {})) == 0:
                no_incoming.add(m)

    coord_map: dict[str, tuple[int, int]] = {}
    for key in sorted:
        line = insts[key]
        if "is at" in line:
            thing, coords = line.split(" is at ")
            coords = tuple(map(int, coords.split(",", 1)))
            assert len(coords) == 2
            coord_map[thing] = coords
        elif "from" in line:
            thing, rest = line.split(" is ")
            rel_coords, other = rest.split(" from ")
            rel_coords = tuple(map(int, rel_coords.split(",", 1)))
            other_x, other_y = coord_map[other]
            coord_map[thing] = (rel_coords[0] + other_x, rel_coords[1] + other_y)
        elif "is between" in line:
            thing, rest = line.split(" is between ")
            other_1, other_2 = rest.split(" and ")
            other_1_c = coord_map[other_1]
            other_2_c = coord_map[other_2]
            coords_x = (other_1_c[0] - other_2_c[0]) // 2 + other_2_c[0]
            coords_y = (other_1_c[1] - other_2_c[1]) // 2 + other_2_c[1]
            coord_map[thing] = (coords_x, coords_y)
    return coord_map


def part_1(input: Input):
    coord_map = get_coords(input)
    return ",".join(map(str, coord_map["SHOVEL"]))


@dataclass(slots=True)
class Pos:
    x: int
    y: int

    def __repr__(self) -> str:
        return f"{self.x},{self.y}"

    def __hash__(self) -> int:
        return hash((self.x, self.y))

    def __eq__(self, other) -> bool:
        return (self.x, self.y) == (other.x, other.y)


@dataclass(slots=True)
class Line:
    a: Pos
    b: Pos

    def intersects(self, other: "Line") -> bool:
        x1, y1 = self.a.x, self.a.y
        x2, y2 = self.b.x, self.b.y
        x3, y3 = other.a.x, other.a.y
        x4, y4 = other.b.x, other.b.y

        try:
            t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / (
                (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
            )
            u = ((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / (
                (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
            )
        except ZeroDivisionError:
            return False
        return 0 <= t <= 1 and 0 <= u <= 1


# def intersection(a: tuple[ltuple[int, int], b: tuple[int,int]) -> tuple[int, int]:
#     x1, y1 = a


@dataclass
class Inst:
    thing: str
    type: Literal["at", "rel", "btw"]
    coords: Pos | None = None
    other_1: str | None = None
    other_2: str | None = None

    @staticmethod
    def parse(line: str) -> "Inst":
        if "is at" in line:
            thing, coords = line.split(" is at ")
            coords = tuple(map(int, coords.split(",", 1)))
            return Inst(thing, "at", Pos(*coords))
        elif "from" in line:
            thing, rest = line.split(" is ")
            rel_coords, other = rest.split(" from ")
            rel_coords = tuple(map(int, rel_coords.split(",", 1)))
            return Inst(thing, "rel", coords=Pos(*rel_coords), other_1=other)
        elif "is between" in line:
            thing, rest = line.split(" is between ")
            other_1, other_2 = sorted(rest.split(" and "))
            return Inst(thing, "btw", other_1=other_1, other_2=other_2)
        raise ValueError("unparseable")

    def __hash__(self) -> int:
        return hash((self.thing, self.type, self.coords, self.other_1, self.other_2))

    def __eq__(self, other) -> bool:
        assert isinstance(other, Inst)
        return (self.thing, self.type, self.coords, self.other_1, self.other_2) == (
            other.thing,
            other.type,
            other.coords,
            other.other_1,
            other.other_2,
        )

    def __repr__(self) -> str:
        match self.type:
            case "at":
                return f"{self.thing} is at {self.coords}"
            case "rel":
                return f"{self.thing} is {self.coords} from {self.other_1}"
            case "btw":
                return f"{self.thing} is between {self.other_1} and {self.other_2}"


def part_2(input: Input):
    insts: dict[str, list[Inst]] = defaultdict(list)
    for line in input:
        inst = Inst.parse(line)
        insts[inst.thing].append(inst)
        if inst.other_1:
            insts[inst.other_1].append(inst)
        if inst.other_2:
            insts[inst.other_2].append(inst)
    # prune impossible
    keys = list(insts.keys())
    for key in keys:
        if len(insts[key]) <= 1:
            del insts[key]
    coord_map = get_coords(input)
    # __import__("pprint").pprint(coord_map)
    # __import__("pprint").pprint(coord_map)
    coords = list(coord_map.values())
    # with open("fart.txt", "w") as f:
    #     f.writelines(f"{c[0]},{c[1]}" for c in coords)

    depends: dict[str, set[str]] = defaultdict(set)
    rev_dep: dict[str, set[str]] = defaultdict(set)

    all_instructions = reduce(lambda acc, b: acc | set(insts[b]), insts.keys(), set())
    for inst in all_instructions:
        if inst.type == "rel":
            assert inst.other_1
            depends[inst.thing].add(inst.other_1)
            rev_dep[inst.other_1].add(inst.thing)
        elif inst.type == "btw":
            assert inst.other_1
            assert inst.other_2
            depends[inst.thing].add(inst.other_1)
            rev_dep[inst.other_1].add(inst.thing)
            depends[inst.thing].add(inst.other_2)
            rev_dep[inst.other_2].add(inst.thing)

    print(rev_dep["X"])
    print(depends["JH"])
    print(rev_dep["TJ"])  # X is TJ
    print(depends["CGTH"])
    print(rev_dep["MKMQPG"])
    print(depends["CRM"])
    print(depends["GPQPTJ"])
    print(depends["TNQB"])
    print(depends["SRQH"])
    print(depends["NWGQSR"])

    q = ["SHOVEL"]
    while len(q) > 0:
        n = q.pop()
        del coord_map[n]
        deps = depends[n]
        q += list(deps)

    # pp(coord_map)

    lines = [Line(*x) for x in combinations((Pos(*c) for c in coords), 2)]
    print(f"{len(lines)=}")
    # for a, b in combinations(lines, 2):
    #     a, b = Line(*a), Line(*b)
    #     if a.intersects(b):
    #         print(f"{a=} {b=}")
    # for p1, p2, p3, p4 in combinations((Pos(*c) for c in coords), 4):
    #     a, b = Line(p1, p2), Line(p3, p4)
    #     if a.intersects(b):
    #         print(f"{a=} {b=}")
    # min_x = min(x for (x, y) in coord_map.values())
    # max_x = max(x for (x, y) in coord_map.values())
    # min_y = min(y for (x, y) in coord_map.values())
    # max_y = max(y for (x, y) in coord_map.values())
    # print(f"{min_x=} {max_x=} {min_y=} {max_y=}")
    # for x, y in coord_map.values():
    #     print((x - min_x, y - min_y))

    def search(v) -> list[str]:
        discovered = set()

        def inner(v) -> list[str]:
            if v == "X":
                return [v]
            discovered.add(v)
            connected = rev_dep[v] | depends[v]
            # print(f"{connected=}")
            for w in connected:
                if w not in discovered:
                    res = inner(w)
                    if res:
                        return [v] + res
            return []

        return inner(v)

    print(depends["JH"])
    print("XXX", search("NWB"))

    def search2(v) -> list[str]:
        discovered = set()

        def inner(v) -> list[str]:
            # print("searching", v)
            if v in coord_map:
                return [v]
            discovered.add(v)
            connected = rev_dep[v] | depends[v]
            for w in connected:
                if w not in discovered:
                    res = inner(w)
                    if res:
                        return [v] + res
            return []

        return inner(v)

    # print(any(search(key) for key in coord_map))
    path = search2("X")
    path = [
        "X",
        "JH",
        "CRM",
        "GPQPTJ",
        "SRCMTB",
        "FKSGN",
        "QMRFHD",
        "SWCNF",
        "WTPQQ",
        "SVD",
        "MNFFP",
        "QFFG",
        "QJSJ",
        "KCW",
        "RQ",
        "PWDBNT",
        "HBNQB",
        "RVHM",
        "SPNQHK",
        "SKHRF",
        "VTJJ",
        "VDR",
        "KSGVN",
        "VJK",
        "NGT",
        "TWHC",
        "NWB",
    ]
    assert path

    # with open("fart.dot", "w") as f:
    #     f.write("digraph G {\n")
    #     for node in path:
    #         f.writelines(f"{node} -> {x};\n" for x in rev_dep[node])
    #     f.write("}\n")
    #
    print(coord_map["NWB"])
    print(insts["NWB"])

    rel = insts["NWB"][0].coords
    assert rel
    coord_map["TWHC"] = (coord_map["NWB"][0] + rel.x, coord_map["NWB"][1] + rel.y)

    print(insts["NGT"])
    rel = insts["NGT"][1].coords
    assert rel
    coord_map["NGT"] = (coord_map["TWHC"][0] + rel.x, coord_map["TWHC"][1] + rel.y)

    print("VJK ->", insts["VJK"])
    print(insts["KSGVN"])
    print(insts["VDR"])

    print("-----------")
    for n in reversed(path):
        print(insts[n])

    def find_aliases(instructions: dict[str, list[Inst]]) -> dict[str, set[str]]:
        aliases = defaultdict(set)
        for insts in instructions.values():
            for a, b in combinations(insts, 2):
                if a.type != b.type:
                    continue
                if a.type == "rel" and a.other_1 == b.other_1:
                    aliases[a.thing].add(b.thing)
                    aliases[b.thing].add(a.thing)
                if a.type == "btw":
                    if a.other_1 == b.other_1:
                        aliases[a.other_2].add(b.other_2)
                        aliases[b.other_2].add(a.other_2)
                    elif a.other_1 == b.other_2:
                        aliases[a.other_2].add(b.other_1)
                        aliases[b.other_1].add(a.other_2)
                    elif a.other_2 == b.other_2:
                        aliases[a.other_1].add(b.other_1)
                        aliases[b.other_1].add(a.other_1)
                    elif a.other_2 == b.other_1:
                        aliases[a.other_1].add(b.other_2)
                        aliases[b.other_2].add(a.other_1)
        # expand aliases
        for a, right in aliases.items():
            q = list(right)
            visited = set()
            while len(q) > 0:
                n = q.pop()
                right.add(n)
                for nn in aliases[n]:
                    if nn in visited:
                        continue
                    visited.add(nn)
                    q.append(nn)

        keys = list(aliases.keys())
        for a in keys:
            right = aliases[a]
            right.remove(a)
            if len(right) == 0:
                del aliases[a]

        return aliases

    # propagate coords
    q = [k for k in coord_map]
    while len(q):
        key = q.pop()
        betweens = []
        for inst in insts[key]:
            if inst.thing != key:
                continue
            if inst.type == "rel":
                coord = coord_map[key]
                assert inst.other_1
                assert inst.coords
                coord_map[inst.other_1] = (
                    coord[0] - inst.coords.x,
                    coord[1] - inst.coords.y,
                )
                q.append(inst.other_1)
            elif inst.type == "btw":
                a, b = inst.other_1, inst.other_2
                assert a
                assert b
                # if a is known and b is not, calc b
                if a in coord_map and b not in coord_map:
                    # a -> b = 2*(a->k)
                    ac, kc = coord_map[a], coord_map[key]
                    vec = (2 * (kc[0] - ac[0]), 2 * (kc[1] - ac[1]))
                    bc = (ac[0] + vec[0], ac[1] + vec[1])
                    coord_map[b] = bc
                    q.append(b)
                elif b in coord_map and a not in coord_map:
                    # a -> b = 2*(a->k)
                    bc, kc = coord_map[b], coord_map[key]
                    vec = (2 * (kc[0] - bc[0]), 2 * (kc[1] - bc[1]))
                    ac = (bc[0] + vec[0], bc[1] + vec[1])
                    coord_map[a] = ac
                    q.append(a)
                # if b is known and b is not, calc a
                betweens.append(inst)
            if len(betweens) == 2:
                print(key, "has 2 betweens", betweens)

    aliases = find_aliases(insts)
    pp(aliases)
    for a, right in aliases.items():
        if a in coord_map:
            ac = coord_map[a]
            for b in right:
                coord_map[b] = ac

    print(f"{len(coord_map)=}")
    path = search2("X")
    print("path", "->".join(path))
    for n in reversed(path):
        print(*(i for i in insts[n] if i.thing == n), sep="; ")

    print(aliases["X"])
    print(aliases["TJ"])
    print(aliases["JDCSKK"])
    print(aliases["CP"])
    print(aliases["J"])
    print(search2("CP"))
    print(aliases[""])

    def search3(v, aliases: dict[str, set[str]]) -> list[str]:
        discovered = set()

        def inner(v) -> list[str]:
            # print("searching", v)
            if v in coord_map:
                return [v]
            discovered.add(v)
            connected = rev_dep[v] | depends[v]
            for alias in aliases[v]:
                connected |= rev_dep[alias] | depends[alias]
            for w in connected:
                if w not in discovered:
                    res = inner(w)
                    if res:
                        return [v] + res
            return []

        return inner(v)

    @dataclass(slots=True)
    class Item3:
        n: str
        prev: Self | None = None

    def bfs3(start, aliases: dict[str, set[str]]) -> list[str]:
        q: deque[Item3] = deque([Item3(start)])
        discovered = {start}
        while len(q):
            v = q.popleft()
            # print("searching", v)
            if v.n in coord_map:
                out = [v.n]
                prev = v.prev
                while prev is not None:
                    out.append(prev.n)
                    prev = prev.prev
                return list(reversed(out))
            discovered.add(v.n)
            connected = rev_dep[v.n] | depends[v.n]
            for alias in aliases[v.n]:
                connected |= rev_dep[alias] | depends[alias]
            for w in connected:
                if w not in discovered:
                    q.append(Item3(w, prev=v))
        raise ValueError("search failed")

    path3 = bfs3("X", aliases)
    for n in reversed(path3):
        print(*(i for i in insts[n] if i.thing == n), sep="; ")

    print(insts["DTCGGQ"])
    print(aliases["DTCGGQ"])
    print(insts["MPTSRH"])
    print(insts["JDCSKK"])
    print(aliases["JDCSKK"])
    print(insts["MDVJSB"])

    return "0,0"


def _test():
    def assert_eq(a, b):
        assert a == b, f"{a} != {b}"

    assert_eq(part_1(CONTROL_1), "10185,13797")
    # assert_eq(part_2(CONTROL_1), 0)


def run(fn, year=2026, day=7, part=0):
    start = time.perf_counter_ns()
    res = fn()
    elapsed_ns = time.perf_counter_ns() - start
    print(f"{year}\t{day}\t{part}\t{res}\t{elapsed_ns}")
    return res


if __name__ == "__main__":
    with open("2026-07.input") as f:
        input_file = [line.rstrip("\n") for line in f]
    _test()
    run(lambda: part_1(input_file), part=1)
    run(lambda: part_2(input_file), part=2)
