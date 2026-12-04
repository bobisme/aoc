#!/usr/bin/env python

import time
from typing import LiteralString

Input = list[str] | list[LiteralString]

CONTROL_1: Input = """\
rgbrgbrgbr
?rv
o??v???y
??bg?v??
??b?????
???
""".splitlines()
CONTROL_2: Input = """\
rro??
?g
?g???
??r?????
??g?
??
yy?v?o
???v
b?g??
?y??v?or
????r?o
??
?????
?r??v?r
""".splitlines()


def min_instructions(barcode: str) -> int:
    def is_ok(sublen: int) -> bool:
        for i in range(sublen):
            seen = "?"
            for c in barcode[i::sublen]:
                if c == "?":
                    continue
                if seen == "?":
                    seen = c
                elif seen != c:
                    return False
        return True

    for sublen in range(1, len(barcode)):
        if is_ok(sublen):
            return sublen

    return len(barcode)


def part_1(input: Input):
    return sum(min_instructions(line) for line in input)


def part_2(input: Input):
    return min_instructions("".join(input))


def _test():
    def assert_eq(a, b):
        assert a == b, f"{a} != {b}"

    assert_eq(min_instructions("rgbrgbrgbr"), 3)
    assert_eq(min_instructions("?rv"), 2)
    assert_eq(min_instructions("o??v???y"), 5)
    assert_eq(min_instructions("??bg?v??"), 4)
    assert_eq(min_instructions("??b?????"), 1)
    assert_eq(min_instructions("???"), 1)
    assert_eq(part_1(CONTROL_1), 16)
    assert_eq(part_2(CONTROL_2), 16)


def run(fn, year=2026, day=4, part=0):
    start = time.perf_counter_ns()
    res = fn()
    elapsed_ns = time.perf_counter_ns() - start
    print(f"{year}\t{day}\t{part}\t{res}\t{elapsed_ns}")
    return res


if __name__ == "__main__":
    with open("2026-04.input") as f:
        input_file = [line.rstrip("\n") for line in f]
    _test()
    run(lambda: part_1(input_file), part=1)
    run(lambda: part_2(input_file), part=2)
