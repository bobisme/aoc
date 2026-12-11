#!/usr/bin/env python

import time
from dataclasses import dataclass
from itertools import chain
from typing import LiteralString, Optional

Input = list[str] | list[LiteralString]

CONTROL_1: Input = """\
acc = acc + 48 if acc < 460
acc = 1538 - acc
acc = 2109 - acc if acc > 1055
acc = acc + 513
acc = acc + -8 if acc > 1554
acc = 3937 - acc
acc = 4773 - acc if acc > 2385
acc = acc + 1 if acc > 2380
acc = 4765 - acc if acc < 2382
acc = acc + -1 if acc < 2384
acc = 4769 - acc if acc < 2385
acc = acc + -359
""".splitlines()


@dataclass(slots=True, frozen=True)
class Inst:
    txt: tuple[str, str, str]  # (a, op, b)
    cond: tuple[str, int] | None = None  # (op, val)

    @staticmethod
    def from_line(line: str) -> "Inst":
        parts = line.split(" ")
        txt = tuple(parts[:3])
        assert len(txt) == 3
        cond = None
        if len(parts) > 3:
            cond = (parts[-2], int(parts[-1]))
        return Inst(txt, cond)

    def exec(self, acc: int) -> int | None:
        if self.cond is not None:
            if self.cond[0] == "<" and acc >= self.cond[1]:
                return None
            if self.cond[0] == ">" and acc <= self.cond[1]:
                return None
        a, op, b = self.txt
        a = acc if a == "acc" else int(a)
        b = acc if b == "acc" else int(b)
        if op == "+":
            return a + b
        return a - b


@dataclass
class Machine:
    program: list[Inst]
    acc: int = 2026

    @staticmethod
    def from_input(input: Input):
        return Machine([Inst.from_line(line.replace("acc = ", "")) for line in input])

    def run(self):
        for line in self.program:
            self.exec(line)

    def exec(self, inst: Inst):
        if (val := inst.exec(self.acc)) is not None:
            self.acc = val

    def exec_inv(self, line: str):
        parts = line.split(" ")
        a, op, b = parts[:3]
        a = self.acc if a == "acc" else int(a)
        b = self.acc if b == "acc" else int(b)
        if op == "-":
            val = a + b
        else:
            val = a - b
        if len(parts) <= 3:
            self.acc = val
            return
        op2, c = parts[-2:]
        if op2 == "<":
            cmp = self.acc < int(c)
        else:
            cmp = self.acc > int(c)
        if cmp:
            self.acc = val


def part_1(input: Input):
    machine = Machine.from_input(input)
    machine.run()
    return machine.acc


@dataclass(slots=True, frozen=True)
class Interval:
    low: int
    high: int

    def __add__(self, scalar: int) -> "Interval":
        return Interval(self.low + scalar, self.high + scalar)

    def __sub__(self, scalar: int) -> "Interval":
        return Interval(self.low - scalar, self.high - scalar)

    def __neg__(self) -> "Interval":
        return Interval(-self.high, -self.low)

    def __len__(self) -> int:
        return self.high - self.low + 1

    def __lt__(self, other):
        return self.low < other.low

    def __contains__(self, other: int):
        return self.low <= other <= self.high

    def is_valid(self) -> bool:
        return self.low <= self.high

    def split(
        self, less_than: int
    ) -> tuple[Optional["Interval"], Optional["Interval"]]:
        tentative = (
            Interval(self.low, min(self.high, less_than - 1)),
            Interval(max(self.low, less_than), self.high),
        )
        t = tuple(t if t.is_valid() else None for t in tentative)
        assert len(t) == 2
        return t

    def _apply(self, inst: Inst) -> "Interval":
        a, op, b = inst.txt
        a = self if a == "acc" else int(a)
        b = self if b == "acc" else int(b)
        if op == "+":
            if isinstance(a, Interval):
                assert isinstance(b, int)
                return a + b
            else:
                assert isinstance(b, Interval)
                assert isinstance(a, int)
                return b + a
        if isinstance(a, Interval):
            assert isinstance(b, int)
            return a - b
        else:
            assert isinstance(b, Interval)
            assert isinstance(a, int)
            return -b + a

    def apply(self, inst: Inst) -> list["Interval"]:
        if inst.cond is not None:
            if inst.cond[0] == "<":
                a, b = Interval(self.low, inst.cond[1] - 1), Interval(
                    inst.cond[1], self.high
                )
                a = a._apply(inst)
                return [x for x in (a, b) if x.is_valid()]
            if inst.cond[0] == ">":
                a, b = Interval(self.low, inst.cond[1]), Interval(
                    inst.cond[1] + 1, self.high
                )
                b = b._apply(inst)
                return [x for x in (a, b) if x.is_valid()]
        return [self._apply(inst)]

    def _apply_inv(self, inst: Inst) -> "Interval":
        a, op, b = inst.txt
        a = self if a == "acc" else int(a)
        b = self if b == "acc" else int(b)
        if op == "-":
            if isinstance(a, Interval):
                assert isinstance(b, int)
                return a + b
            else:
                assert isinstance(b, Interval)
                assert isinstance(a, int)
                return b + a
        if isinstance(a, Interval):
            assert isinstance(b, int)
            return a - b
        else:
            assert isinstance(b, Interval)
            assert isinstance(a, int)
            return -b + a

    def apply_inverse(self, inst: Inst) -> list["Interval"]:
        if inst.cond is not None:
            raise RuntimeError("there is a condition")
        return [self._apply_inv(inst)]


@dataclass(slots=True)
class ITNode:
    i: Interval
    max: int
    left: Optional["ITNode"] = None
    right: Optional["ITNode"] = None

    def insert(self, interval: Interval):
        if interval.low < self.i.low:
            if self.left is None:
                self.left = ITNode(interval, interval.high)
            else:
                self.left.insert(interval)
        else:
            if self.right is None:
                self.right = ITNode(interval, interval.high)
            else:
                self.right.insert(interval)
        self.max = max(self.max, interval.high)

    def search(self, q: Interval) -> Interval | None:
        if self.i.low <= q.high and q.low <= self.i.high:
            return self.i
        if self.left and self.left.max >= q.low:
            return self.left.search(q)
        if self.right:
            return self.right.search(q)

    def find_all(self, q: Interval) -> list[Interval]:
        if self.max < q.low:
            return []

        out = []
        if self.i.low <= q.high and q.low <= self.i.high:
            out.append(self.i)
        if self.left and self.left.max >= q.low:
            out.extend(self.left.find_all(q))
        if self.right:
            out.extend(self.right.find_all(q))
        return out


def inv_exec(out: int, inst: Inst) -> int:
    "Execute the inverse of the instruction. out -> acc"
    a, op, b = inst.txt
    # inverse:
    # acc + k -> out - k
    # k + acc -> out - k
    # acc - k -> out + k
    # k - acc -> k - out
    if op == "+":
        return out - int(b if a == "acc" else a)
    if a == "acc":
        return out + int(b)
    return int(a) - out


def split(outs: list[int], inst: Inst) -> list[int]:
    if inst.cond is None:
        return [inv_exec(out, inst) for out in outs]
    assert inst.cond is not None
    op, val = inst.cond
    cond = (lambda x: x < val) if op == "<" else (lambda x: x > val)
    res = []
    for out in outs:
        prev = inv_exec(out, inst)
        if cond(prev):
            res.append(prev)
        if not cond(out):
            res.append(out)
    return res


def inv_exec_interval(out: Interval, inst: Inst) -> Interval:
    "Execute the inverse of the instruction. out -> acc"
    a, op, b = inst.txt
    # inverse:
    # acc + k -> out - k
    # k + acc -> out - k
    # acc - k -> out + k
    # k - acc -> k - out
    if op == "+":
        return out - int(b if a == "acc" else a)
    if a == "acc":
        return out + int(b)
    return -out + int(a)


def split_intervals(outs: list[Interval], inst: Inst) -> list[Interval]:
    if inst.cond is None:
        return [inv_exec_interval(out, inst) for out in outs]
    assert inst.cond is not None
    op, val = inst.cond
    res = []
    for out in outs:
        prev = inv_exec_interval(out, inst)
        if op == "<":
            pleft, _ = prev.split(val)
            if pleft:
                res.append(pleft)
            _, oright = out.split(val)
            if oright:
                res.append(oright)
        else:  # >
            _, pright = prev.split(val + 1)
            if pright:
                res.append(pright)
            oleft, _ = out.split(val + 1)
            if oleft:
                res.append(oleft)
    return res


def compress_intervals(vals: list[Interval]) -> list[Interval]:
    if not vals:
        return []

    vals = sorted(vals)
    out = []
    low = vals[0].low
    high = vals[0].high

    for x in vals[1:]:
        if x.low > high + 1:
            out.append(Interval(low, high))
            low = x.low
            high = x.high
        else:
            high = max(high, x.high)

    out.append(Interval(low, high))
    return out


def compress(vals: list[int]) -> list[Interval]:
    if not vals:
        return []

    vals = sorted(vals)
    out = []
    low = high = vals[0]

    for x in vals[1:]:
        if x > high + 1:
            out.append(Interval(low, high))
            low = x
        high = x

    out.append(Interval(low, high))
    return out


def __part_2(input: Input):
    machine = Machine.from_input(input)
    reversed_prog = list(reversed(machine.program))
    __import__("pprint").pprint(reversed_prog)
    outs = [2026]
    for i, inst in enumerate(reversed_prog):
        print("instruction", i, f"{len(outs)=}", f"{len(reversed_prog)=}")
        outs = list(set(split(outs, inst)))
        if i > 70:
            break
    compressed = compress(outs)
    print(compressed)
    # print(Interval(2386))
    return len(set(outs))


def part_2(input: Input):
    machine = Machine.from_input(input)
    reversed_prog = list(reversed(machine.program))
    outs = [Interval(2026, 2026)]
    for i, inst in enumerate(reversed_prog):
        print("instruction", i, f"{len(outs)=}", f"{len(reversed_prog)=}")
        outs = compress_intervals(split_intervals(outs, inst))
    # compressed = compress(outs)
    # print(compressed)
    # print(Interval(2386))
    return sum(len(o) for o in outs)


BIG = 1_000_000_000_000


def _part_2(input: Input):
    machine = Machine.from_input(input)
    intervals: list[Interval] = [Interval(-BIG, BIG)]
    for inst in machine.program:
        intervals = list(set(chain(*(i.apply(inst) for i in intervals))))
        print(intervals)
    # intervals = list(set(intervals))
    tree = ITNode(intervals[0], intervals[0].high)
    for i in intervals[1:]:
        tree.insert(i)
    # print(tree)
    print(tree.find_all(Interval(2026, 2026)))
    return machine.acc


# 2026
# 2385
# 2385, 7155
# 2385, 7155, 2386, 7156


def _test():
    def assert_eq(a, b):
        assert a == b, f"{a} != {b}"

    assert_eq(part_1(CONTROL_1), 3545)
    assert_eq(part_2(CONTROL_1), 40)


def run(fn, year=2026, day=11, part=0):
    start = time.perf_counter_ns()
    res = fn()
    elapsed_ns = time.perf_counter_ns() - start
    print(f"{year}\t{day}\t{part}\t{res}\t{elapsed_ns}")
    return res


if __name__ == "__main__":
    with open("2026-11.input") as f:
        input_file = [line.rstrip("\n") for line in f]
    _test()
    run(lambda: part_1(input_file), part=1)
    run(lambda: part_2(input_file), part=2)
