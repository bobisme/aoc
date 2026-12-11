#!/usr/bin/env python

import re
import time
from dataclasses import dataclass
from typing import LiteralString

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


@dataclass
class Machine:
    program: list[str]
    acc: int = 2026

    def run(self):
        for line in self.program:
            self.exec(line)

    def exec(self, line: str):
        parts = line.split(" ")
        a, op, b = parts[:3]
        a = self.acc if a == "acc" else int(a)
        b = self.acc if b == "acc" else int(b)
        if op == "+":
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
    machine = Machine([line.replace("acc = ", "") for line in input])
    machine.run()
    return machine.acc


def part_2(input: Input):
    # for line in input:
    #     print(line)
    return 0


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
