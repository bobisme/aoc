#!/usr/bin/env python

import time
from collections import deque
from dataclasses import dataclass
from itertools import product
from typing import LiteralString

Input = list[str] | list[LiteralString]

CONTROL_1: Input = """\
[9] [*9] [/2] [1->9] [oct] [bksp]
""".splitlines()


@dataclass
class Button:
    btn: str

    def press(self, val: int) -> int:
        if self.btn == "oct":
            return int(oct(val)[2:])
        elif self.btn == "bksp":
            try:
                return int(str(val)[:-1])
            except ValueError:
                return 0
        elif self.btn.startswith("*"):
            n = int(self.btn[1:])
            return val * n
        elif self.btn.startswith("/"):
            n = int(self.btn[1:])
            return val // n
        elif "->" in self.btn:
            return int(str(val).replace(self.btn[0], self.btn[-1]))
        else:
            return int(str(val) + self.btn)

    def press_limit(self, val: int) -> int:
        next_val = self.press(val)
        if len(str(next_val)) > 4:
            return val
        return next_val


def parse(input: Input) -> list[Button]:
    return [Button(x) for x in input[0].strip("[]").split("] [")]


def part_1(input: Input):
    """
    Elves would like to know every number that they can reach with at most
    three button presses (starting from the screen displaying 0).
    """
    buttons = parse(input)
    nums = set()
    for repeat in range(4):
        for btns in product(buttons, repeat=repeat):
            val = 0
            for b in btns:
                val = b.press(val)
            nums.add(val)
    return sum(nums)


@dataclass(slots=True)
class Item:
    button: Button
    prev: int = 0


def part_2(input: Input):
    buttons = parse(input)
    q = deque([Item(b) for b in buttons])
    nums = {0}
    while len(q) > 0:
        item = q.popleft()
        next_val = item.button.press_limit(item.prev)
        if next_val in nums:
            continue
        nums.add(next_val)
        for b in buttons:
            q.append(Item(b, prev=next_val))
    return sum(nums)


def _test():
    def assert_eq(a, b):
        assert a == b, f"{a} != {b}"

    assert_eq(part_1(CONTROL_1), 4268)
    assert_eq(part_2(CONTROL_1), 35332647)


def run(fn, year=2026, day=5, part=0):
    start = time.perf_counter_ns()
    res = fn()
    elapsed_ns = time.perf_counter_ns() - start
    print(f"{year}\t{day}\t{part}\t{res}\t{elapsed_ns}")
    return res


if __name__ == "__main__":
    with open("2026-05.input") as f:
        input_file = [line.rstrip("\n") for line in f]
    _test()
    run(lambda: part_1(input_file), part=1)
    run(lambda: part_2(input_file), part=2)
