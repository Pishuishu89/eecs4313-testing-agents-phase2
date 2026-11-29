"""The test templates used by protocols.py.

Nothing here knows a project. A class is recognized by what it offers (its method names, its
constructor parameter names, the outside classes it derives from, a few words of its docstring),
and every test checks ONE promise that Python's own list / set / dict make, or one promise of a
size-limited or time-limited mapping. Small tests matter: the evaluator plants one bug at a time,
so a test that depends on one behavior points at one bug.
"""

from __future__ import annotations

import ast
import re
import textwrap
from pathlib import Path

import wb_core as wb

HEADER = '''\
# Deterministic public-protocol tests against Python's built-in containers.
from {package} import *


class _Clock:
    def __init__(self):
        self.value = 0

    def __call__(self):
        return self.value


def _neg(value):
    return -value


def _size(value):
    return value


def _left(ref, value, key=None):
    key = key or (lambda item: item)
    return sum(1 for item in ref if key(item) < key(value))


def _right(ref, value, key=None):
    key = key or (lambda item: item)
    return sum(1 for item in ref if key(item) <= key(value))


def _outcome(call):
    try:
        return call()
    except (IndexError, KeyError, ValueError) as error:
        return type(error).__name__
'''

SMALL = "[5, 1, 3, 3, 2, 8, 0, 6, 3, 9]"
LARGE = "[(i * 7919) % 1201 for i in range(2500)]"            # repeats; crosses internal blocks
LARGE_DISTINCT = "[(i * 7919) % 5003 for i in range(2500)]"   # no repeats
SMALL_SLICES = ("[(None, None, None), (2, 5, None), (None, None, 2), (None, None, -1), (-3, None, None), "
                "(1, -1, 3), (7, 2, -2), (None, 4, None), (20, None, None), (-100, 3, None)]")
LARGE_SLICES = ("[(None, None, None), (100, 2300, None), (None, None, 7), (None, None, -1), (-900, None, None), "
                "(1500, 300, -3), (999, 1001, None), (1000, 2001, None)]")
SIZES = (("", SMALL, "range(-1, 12)", 1, "2:6", SMALL_SLICES),
         ("large_", LARGE, "range(-1, 1203, 13)", 37, "100:2300", LARGE_SLICES))
MAPPING_BASES = {"dict", "MutableMapping", "Mapping", "OrderedDict", "UserDict"}
SET_BASES = {"set", "frozenset", "MutableSet", "Set"}
KNOWN_PARAMETERS = {"maxsize", "ttl", "ttu", "timer", "key", "iterable", "load", "getsizeof", "choice"}
POLICIES = {"lru": ("least recently used", r"\blru\b"), "mru": ("most recently used", r"\bmru\b"),
            "lfu": ("least frequently used", r"\blfu\b"),
            "fifo": ("first in first out", "first-in first-out", "first-in, first-out", r"\bfifo\b")}


class _Suite:
    def __init__(self, slug: str):
        self.slug, self.tests = slug, {}

    def add(self, suffix: str, *lines: str) -> None:
        name = f"test_protocol_{self.slug}_{suffix}"
        self.tests[name] = f"def {name}():\n" + textwrap.indent("\n".join(lines), "    ") + "\n"


# ----------------------------------------------------------------------------------------------
# Reading the classes
# ----------------------------------------------------------------------------------------------

def _index(workspace: Path, package: str) -> dict[str, dict]:
    """Every top-level class of the package: its own names, its base names, its file."""
    index = {}
    for rel in wb.package_files(workspace, package):
        try:
            tree = ast.parse((workspace / rel).read_text())
        except (OSError, SyntaxError):
            continue
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            names = set()
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    names.add(item.name)
                    if item.name == "__init__":      # self.index = ... also makes a public method
                        for sub in ast.walk(item):
                            if isinstance(sub, ast.Attribute) and isinstance(sub.ctx, ast.Store) \
                                    and isinstance(sub.value, ast.Name) and sub.value.id == "self":
                                names.add(sub.attr)
                elif isinstance(item, ast.Assign):
                    names.update(t.id for t in item.targets if isinstance(t, ast.Name))
            index[node.name] = {"node": node, "file": rel, "names": names,
                                "bases": [ast.unparse(b).split(".")[-1] for b in node.bases]}
    return index


def _resolve(index: dict, name: str) -> tuple[set[str], set[str], ast.FunctionDef | None]:
    """Method names, outside base classes and the __init__ in effect (bases inside the package followed)."""
    methods, outside, init, stack, seen = set(), set(), None, [name], set()
    while stack:
        current = stack.pop(0)
        if current in seen:
            continue
        seen.add(current)
        info = index.get(current)
        if info is None:
            outside.add(current)
            continue
        methods |= info["names"]
        if init is None:
            init = next((n for n in info["node"].body
                         if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
        stack = info["bases"] + stack
    return methods, outside, init


def _constructor(name: str, init: ast.FunctionDef | None, *, size: int = 20, key: bool = False,
                 iterable: str = "", sized: bool = False) -> tuple[list[str], str, set[str]] | None:
    """Setup lines, a constructor call and the parameter names; None if a required parameter is unfamiliar."""
    if init is None:
        return [], f"{name}()", set()
    positional = list(init.args.posonlyargs) + list(init.args.args)
    defaults = [None] * (len(positional) - len(init.args.defaults)) + list(init.args.defaults)
    required = {arg.arg for arg, default in zip(positional, defaults) if arg.arg != "self" and default is None}
    required.update(arg.arg for arg, default in zip(init.args.kwonlyargs, init.args.kw_defaults)
                    if default is None)
    if required - KNOWN_PARAMETERS:
        return None
    params = {arg.arg for arg in positional + list(init.args.kwonlyargs)} - {"self"}
    setup, args = [], []
    if "maxsize" in params:
        args.append(f"maxsize={size}")
    if "ttl" in params:
        args.append("ttl=5")
    if "ttu" in params:
        args.append("ttu=lambda key, value, now: now + 5")
    if "timer" in params:
        setup.append("clock = _Clock()")
        args.append("timer=clock")
    if key and "key" in params:
        args.append("key=_neg")
    elif "key" in required:
        args.append("key=lambda value: value")
    if iterable and "iterable" in params:
        args.append(f"iterable={iterable}")
    elif "iterable" in required:
        args.append("iterable=[]")
    if "load" in required:
        args.append("load=100")
    if sized and "getsizeof" in params:
        args.append("getsizeof=_size")
    return setup, f"{name}({', '.join(args)})", params


# ----------------------------------------------------------------------------------------------
# Containers that keep their items in order (compared with a sorted Python list called `ref`)
# ----------------------------------------------------------------------------------------------

def _ordered(suite: _Suite, tag: str, build: list[str], key: str, methods: set[str], *, probes: str,
             sample: int, cut: str, slices: str, indexable: bool = True) -> None:
    def t(suffix, *lines):
        suite.add(tag + suffix, *build, *lines)

    t("order", "assert list(obj) == ref")
    t("len", "assert len(obj) == len(ref)")
    t("contains", f"assert [value in obj for value in {probes}] == [value in ref for value in {probes}]")
    if "__reversed__" in methods:
        t("reversed", "assert list(reversed(obj)) == ref[::-1]")
    if "count" in methods:
        t("count", f"assert [obj.count(value) for value in {probes}] == [ref.count(value) for value in {probes}]")
    if "bisect_left" in methods:
        t("bisect_left", f"assert [obj.bisect_left(value) for value in {probes}] == "
                         f"[_left(ref, value, {key}) for value in {probes}]")
    if "bisect_right" in methods:
        t("bisect_right", f"assert [obj.bisect_right(value) for value in {probes}] == "
                          f"[_right(ref, value, {key}) for value in {probes}]")
    if "index" in methods:
        t("index", f"assert [obj.index(value) for value in ref[::{sample}]] == "
                   f"[ref.index(value) for value in ref[::{sample}]]")
        t("index_missing", "assert _outcome(lambda: obj.index(-5)) == 'ValueError'")
        t("index_bounds", "size = len(ref)", "value = ref[size // 2]",
          "for start, stop in [(0, size), (size // 2, size), (0, size // 2), (size // 2 + 3, size), "
          "(-3, size), (0, -3), (size // 2, size // 2 + 1)]:",
          "    assert _outcome(lambda: obj.index(value, start, stop)) == "
          "_outcome(lambda: ref.index(value, start, stop))")
    if not indexable:
        return
    if "__getitem__" in methods:
        t("getitem", f"indexes = range(-len(ref), len(ref), {sample})",
          "assert [obj[i] for i in indexes] == [ref[i] for i in indexes]")
        t("getitem_range", "assert _outcome(lambda: obj[len(ref)]) == 'IndexError'",
          "assert _outcome(lambda: obj[-len(ref) - 1]) == 'IndexError'")
        t("slice", f"for start, stop, step in {slices}:",
          "    assert list(obj[start:stop:step]) == ref[start:stop:step]")
    if "__delitem__" in methods:
        t("delitem", "for i in [0, -1, len(ref) // 2, -3, 1]:", "    del obj[i]", "    del ref[i]",
          "    assert list(obj) == ref")
        t("delitem_slice", f"del obj[{cut}]", f"del ref[{cut}]", "assert list(obj) == ref")
        t("delitem_step", "del obj[1:len(ref) - 1:2]", "del ref[1:len(ref) - 1:2]", "assert list(obj) == ref")
        t("delitem_range", "assert _outcome(lambda: obj.__delitem__(len(ref))) == 'IndexError'",
          "assert list(obj) == ref")
    if "pop" in methods:
        t("pop", "assert obj.pop() == ref.pop()", "assert list(obj) == ref")
        t("pop_first", "assert obj.pop(0) == ref.pop(0)", "assert list(obj) == ref")
        t("pop_index", "for i in [2, -2, len(ref) // 2]:", "    assert obj.pop(i) == ref.pop(i)",
          "assert list(obj) == ref")
        t("pop_range", "assert _outcome(lambda: obj.pop(len(ref))) == 'IndexError'", "assert list(obj) == ref")
        t("pop_many", "while len(ref) > 1:", "    i = len(ref) // 3", "    assert obj.pop(i) == ref.pop(i)",
          "assert list(obj) == ref")


def _sequence(suite: _Suite, setup: list[str], new: str, with_data: str | None, methods: set[str],
              key: str) -> None:
    """A sorted sequence that allows repeats: add / discard / bisect, compared with a sorted list."""
    for tag, data, probes, sample, cut, slices in SIZES:
        start = [*setup, f"data = {data}"]
        build = [*start, f"obj = {new}", "for value in data:", "    obj.add(value)",
                 f"ref = sorted(data, key={key})"]
        _ordered(suite, tag, build, key, methods, probes=probes, sample=sample, cut=cut, slices=slices)

        def t(suffix, *lines):
            suite.add(tag + suffix, *build, *lines)

        most, half = "data[:len(data) * 9 // 10]", "data[:len(data) // 2]"
        suite.add(tag + "add_steps", *start, f"obj = {new}", "seen = []", "for value in data:",
                  "    obj.add(value)", "    seen.append(value)",
                  f"    if len(seen) % {1 if not tag else 250} == 0:",
                  f"        assert list(obj) == sorted(seen, key={key})")
        t("discard", f"for value in {most}:", "    obj.discard(value)", "    ref.remove(value)",
          "obj.discard(-5)", "assert list(obj) == ref")
        if "remove" in methods:
            t("remove", f"for value in {most}:", "    obj.remove(value)", "    ref.remove(value)",
              "assert list(obj) == ref")
            t("remove_missing", "assert _outcome(lambda: obj.remove(-5)) == 'ValueError'",
              "assert list(obj) == ref")
            t("add_after_remove", f"for value in {most}:", "    obj.remove(value)",
              f"for value in {half}:", "    obj.add(value)",
              f"assert list(obj) == sorted(data[len(data) * 9 // 10:] + {half}, key={key})")
        if "update" in methods:
            t("update", f"obj.update({half})", f"assert list(obj) == sorted(data + {half}, key={key})")
            suite.add(tag + "update_empty", *start, f"obj = {new}", "obj.update(data)",
                      f"assert list(obj) == sorted(data, key={key})")
        if with_data:
            suite.add(tag + "init_iterable", *start, f"obj = {with_data}",
                      f"assert list(obj) == sorted(data, key={key})")
        if "clear" in methods:
            t("clear", "obj.clear()", "assert list(obj) == []", "assert len(obj) == 0", "obj.add(1)",
              "assert list(obj) == [1]")
        if "copy" in methods:
            t("copy", "other = obj.copy()", "other.add(4)", "assert list(obj) == ref",
              f"assert list(other) == sorted(data + [4], key={key})")
        if tag:
            continue
        if "__add__" in methods:
            t("plus", f"assert list(obj + [7, 4]) == sorted(data + [7, 4], key={key})", "assert list(obj) == ref")
        if "__iadd__" in methods:
            t("plus_in_place", "obj += [7, 4]", f"assert list(obj) == sorted(data + [7, 4], key={key})")
        if "__mul__" in methods:
            t("times", f"assert list(obj * 2) == sorted(data * 2, key={key})", "assert list(obj) == ref")
        if "__imul__" in methods:
            t("times_in_place", "obj *= 2", f"assert list(obj) == sorted(data * 2, key={key})")
        for name, op in (("eq", "=="), ("ne", "!="), ("lt", "<"), ("le", "<="), ("gt", ">"), ("ge", ">=")):
            if f"__{name}__" in methods:
                t(f"compare_{name}",
                  "for values in [data, data[:-1], data + [100], [value + 1 for value in data], []]:",
                  f"    other = {new}", "    for value in values:", "        other.add(value)",
                  f"    assert (obj {op} other) == (list(obj) {op} list(other))")


# ----------------------------------------------------------------------------------------------
# Sets (compared with a Python set called `ref`)
# ----------------------------------------------------------------------------------------------

def _set(suite: _Suite, setup: list[str], new: str, with_data: str | None, methods: set[str],
         outside: set[str], key: str, is_sorted: bool) -> None:
    abc = bool(outside & SET_BASES)
    start = [*setup, f"data = {SMALL}"]
    build = [*start, f"obj = {new}", "for value in data:", "    obj.add(value)", "ref = set(data)"]

    def t(suffix, *lines):
        suite.add(suffix, *build, *lines)

    def same(got: str, expected: str) -> str:
        """Sorted sets must also return their results in order."""
        if is_sorted:
            return f"assert list({got}) == sorted({expected}, key={key})"
        return f"assert set({got}) == {expected}"

    t("members", same("obj", "ref"))
    t("set_len", "assert len(obj) == len(ref)")
    t("set_contains", "assert [value in obj for value in range(-1, 12)] == [value in ref for value in range(-1, 12)]")
    t("add_again", "obj.add(3)", "assert len(obj) == len(ref)", same("obj", "ref"))
    t("set_discard", "for value in [3, 99, 0, 9]:", "    obj.discard(value)", "    ref.discard(value)",
      "    " + same("obj", "ref"))
    if "remove" in methods or abc:
        t("set_remove", "for value in [3, 0, 9]:", "    obj.remove(value)", "    ref.remove(value)",
          "    " + same("obj", "ref"))
        t("set_remove_missing", "assert _outcome(lambda: obj.remove(99)) == 'KeyError'", same("obj", "ref"))
    if "pop" in methods or abc:
        t("set_pop", "value = obj.pop()", "assert value in ref", "ref.discard(value)", same("obj", "ref"))
    if "clear" in methods or abc:
        t("set_clear", "obj.clear()", "assert list(obj) == []", "assert len(obj) == 0", "obj.add(1)",
          "assert list(obj) == [1]")
    if "copy" in methods:
        t("set_copy", "other = obj.copy()", "other.add(4)", same("obj", "ref"), same("other", "ref | {4}"))
    if with_data:
        suite.add("set_init_iterable", *start, f"obj = {with_data}", same("obj", "set(data)"))
    more = "[3, 4, 8, 10, 11]"
    other = [f"other = {new}", f"for value in {more}:", "    other.add(value)"]
    for name, op, method in (("union", "|", "__or__"), ("intersection", "&", "__and__"),
                             ("difference", "-", "__sub__"), ("symmetric_difference", "^", "__xor__")):
        if name in methods:
            t(name, same(f"obj.{name}({more})", f"ref.{name}({more})"), same("obj", "ref"))
        if method in methods or abc:
            t(f"{name}_operator", *other, same(f"obj {op} other", f"ref {op} set({more})"), same("obj", "ref"))
        update = "update" if name == "union" else f"{name}_update"
        if update in methods:
            t(update, f"obj.{update}({more})", f"ref.{update}({more})", same("obj", "ref"))
        if method.replace("__", "__i", 1) in methods or abc:
            t(f"{name}_in_place", *other, f"obj {op}= other", f"ref {op}= set({more})", same("obj", "ref"))
    others = "[[], [3], [10, 11], data, data + [10], data[:4]]"
    for name in ("isdisjoint", "issubset", "issuperset"):
        if name in methods or (abc and name == "isdisjoint"):
            t(name, f"for values in {others}:", f"    assert obj.{name}(values) == ref.{name}(values)")
    for name, op in (("eq", "=="), ("ne", "!="), ("lt", "<"), ("le", "<="), ("gt", ">"), ("ge", ">=")):
        if f"__{name}__" in methods or abc:
            t(f"set_compare_{name}", f"for values in {others}:", f"    other = {new}", "    for value in values:",
              "        other.add(value)", f"    assert (obj {op} other) == (ref {op} set(values))")
    if not is_sorted:
        return
    for tag, data, probes, sample, cut, slices in (SIZES[0], ("large_", LARGE_DISTINCT, "range(-1, 5005, 53)",
                                                              37, "100:2300", LARGE_SLICES)):
        ordered = [*setup, f"data = {data}", f"obj = {new}", "for value in data:", "    obj.add(value)",
                   f"ref = sorted(set(data), key={key})"]
        _ordered(suite, tag, ordered, key, methods, probes=probes, sample=sample, cut=cut, slices=slices)
        suite.add(tag + "discard_most", *ordered, "for value in data[:len(data) * 9 // 10]:",
                  "    obj.discard(value)", "    if value in ref:", "        ref.remove(value)",
                  "assert list(obj) == ref")


# ----------------------------------------------------------------------------------------------
# Mappings (compared with a Python dict called `ref`)
# ----------------------------------------------------------------------------------------------

def _mapping(suite: _Suite, setup: list[str], new: str, methods: set[str], is_sorted: bool, cache: bool) -> None:
    build = [*setup, f"obj = {new}", "ref = {}",
             "for key, value in [(4, 40), (1, 10), (7, 70), (2, 20), (1, 11), (9, 90)]:",
             "    obj[key] = value", "    ref[key] = value"]
    content = "assert {key: obj[key] for key in obj} == ref"

    def t(suffix, *lines):
        suite.add(suffix, *build, *lines)

    t("mapping", content)
    t("mapping_len", "assert len(obj) == len(ref)")
    t("mapping_contains", "assert [key in obj for key in range(11)] == [key in ref for key in range(11)]")
    t("getitem_missing", "assert _outcome(lambda: obj[5]) == 'KeyError'", content)
    t("get", "assert [obj.get(key) for key in range(11)] == [ref.get(key) for key in range(11)]")
    t("get_default", "assert [obj.get(key, -1) for key in range(11)] == [ref.get(key, -1) for key in range(11)]")
    t("mapping_delitem", "for key in [4, 9]:", "    del obj[key]", "    del ref[key]", "    " + content)
    t("delitem_missing", "assert _outcome(lambda: obj.__delitem__(5)) == 'KeyError'", content)
    t("mapping_pop", "assert obj.pop(7) == ref.pop(7)", content)
    t("pop_default", "assert obj.pop(5, -1) == -1", "assert obj.pop(7, -1) == 70", "del ref[7]", content)
    t("pop_missing", "assert _outcome(lambda: obj.pop(5)) == 'KeyError'", content)
    t("setdefault", "assert obj.setdefault(1, 99) == ref.setdefault(1, 99)",
      "assert obj.setdefault(5, 50) == ref.setdefault(5, 50)", content)
    t("mapping_update", "obj.update({1: 12, 5: 50})", "obj.update([(6, 60)])", "ref.update({1: 12, 5: 50, 6: 60})",
      content)
    t("popitem", "while ref:", "    key, value = obj.popitem()", "    assert ref.pop(key) == value",
      "    " + content, "assert _outcome(obj.popitem) == 'KeyError'")
    t("mapping_clear", "obj.clear()", "assert len(obj) == 0", "assert list(obj) == []", "obj[3] = 30",
      "assert {key: obj[key] for key in obj} == {3: 30}")
    t("keys", "assert sorted(obj.keys()) == sorted(ref.keys())")
    t("values", "assert sorted(obj.values()) == sorted(ref.values())")
    t("items", "assert sorted(obj.items()) == sorted(ref.items())")
    t("equals_dict", "assert obj == ref", "assert not (obj != ref)")
    if "copy" in methods:
        t("mapping_copy", "other = obj.copy()", "other[5] = 50", content,
          "assert {key: other[key] for key in other} == {**ref, 5: 50}")
    if cache:
        t("currsize", "del obj[4]", "obj.pop(9)", "obj[1] = 12", "obj[3] = 30",
          "if hasattr(obj, 'currsize'):", "    assert obj.currsize == len(obj) == 4")
    if not is_sorted:
        return
    t("sorted_keys", "assert list(obj.keys()) == sorted(ref)")
    t("sorted_values", "assert list(obj.values()) == [ref[key] for key in sorted(ref)]")
    t("sorted_items", "assert list(obj.items()) == sorted(ref.items())")
    t("sorted_popitem", "assert obj.popitem() == max(ref.items())")
    for tag, data, probes, sample, cut, slices in (SIZES[0], ("large_", LARGE_DISTINCT, "range(-1, 5005, 53)",
                                                              37, "100:2300", LARGE_SLICES)):
        ordered = [*setup, f"data = {data}", f"obj = {new}", "for value in data:", "    obj[value] = value * 2",
                   "ref = sorted(set(data))"]
        _ordered(suite, tag + "keys_", ordered, "None", methods, probes=probes, sample=sample, cut=cut,
                 slices=slices, indexable=False)
        suite.add(tag + "keys_values", *ordered, "assert list(obj.values()) == [key * 2 for key in ref]")
        suite.add(tag + "keys_delete_most", *ordered, "for key in data[:len(data) * 9 // 10]:",
                  "    if key in ref:", "        del obj[key]", "        ref.remove(key)",
                  "assert list(obj) == ref", "assert list(obj.values()) == [key * 2 for key in ref]")


# ----------------------------------------------------------------------------------------------
# Size-limited and time-limited mappings
# ----------------------------------------------------------------------------------------------

def _cache(suite: _Suite, setup: list[str], new: str, sized: str | None, description: str) -> None:
    fill = [*setup, f"obj = {new}", "obj[1] = 10", "obj[2] = 20", "obj[3] = 30"]
    suite.add("capacity", *setup, f"obj = {new}", "for key in range(8):", "    obj[key] = key * 10",
              "    assert len(obj) <= 3", "    if hasattr(obj, 'currsize') and hasattr(obj, 'maxsize'):",
              "        assert obj.currsize <= obj.maxsize",
              "    assert all(obj[present] == present * 10 for present in obj)")
    suite.add("capacity_full", *setup, f"obj = {new}", "for key in range(8):", "    obj[key] = key * 10",
              "assert len(obj) == 3", "assert 7 in obj")
    suite.add("capacity_overwrite", *fill, "obj[2] = 21", "assert sorted(obj) == [1, 2, 3]", "assert obj[2] == 21")
    suite.add("capacity_delete", *fill, "del obj[1]", "obj[4] = 40", "assert sorted(obj) == [2, 3, 4]")
    suite.add("maxsize", *fill, "if hasattr(obj, 'maxsize'):", "    assert obj.maxsize == 3")
    if sized:
        sizes = [*setup, f"obj = {sized}", "obj[1] = 10", "obj[2] = 20", "obj[3] = 30"]
        guard = "if hasattr(obj, 'currsize'):"
        suite.add("sized", *sizes, guard, "    assert obj.currsize == 60")
        suite.add("sized_overwrite", *sizes, "obj[2] = 5", guard, "    assert obj.currsize == 45")
        suite.add("sized_delete", *sizes, "del obj[1]", guard, "    assert obj.currsize == 50")
        suite.add("sized_pop", *sizes, "obj.pop(3)", guard, "    assert obj.currsize == 30")
        suite.add("sized_evict", *sizes, "obj[4] = 40", "obj[5] = 30", guard,
                  "    assert obj.currsize == sum(obj[key] for key in list(obj)) <= 100", "assert 5 in obj")
    found = [policy for policy, patterns in POLICIES.items() if any(re.search(p, description) for p in patterns)]
    policy = found[0] if len(found) == 1 else ""
    if policy == "lru":
        suite.add("lru", *fill, "assert obj[1] == 10", "obj[4] = 40", "assert set(obj) == {1, 3, 4}")
        suite.add("lru_untouched", *fill, "obj[4] = 40", "assert set(obj) == {2, 3, 4}")
        suite.add("lru_setitem", *fill, "obj[1] = 11", "obj[4] = 40", "assert set(obj) == {1, 3, 4}")
        suite.add("lru_get", *fill, "obj.get(1)", "obj[4] = 40", "assert set(obj) == {1, 3, 4}")
        suite.add("lru_popitem", *fill, "obj[1]", "assert obj.popitem() == (2, 20)")
        suite.add("lru_twice", *fill, "obj[1]", "obj[2]", "obj[4] = 40", "obj[5] = 50",
                  "assert set(obj) == {2, 4, 5}")
    elif policy == "mru":
        suite.add("mru", *fill, "obj[1]", "obj[4] = 40", "assert set(obj) == {2, 3, 4}")
        suite.add("mru_popitem", *fill, "obj[1]", "assert obj.popitem() == (1, 10)")
    elif policy == "lfu":
        suite.add("lfu", *fill, "obj[1]", "obj[1]", "obj[2]", "obj[4] = 40", "assert set(obj) == {1, 2, 4}")
        suite.add("lfu_popitem", *fill, "obj[1]", "obj[1]", "obj[2]", "assert obj.popitem() == (3, 30)")
    elif policy == "fifo":
        suite.add("fifo", *fill, "obj[1]", "obj[4] = 40", "assert set(obj) == {2, 3, 4}")
        suite.add("fifo_get", *fill, "obj.get(1)", "obj[4] = 40", "assert set(obj) == {2, 3, 4}")
        suite.add("fifo_popitem", *fill, "obj[1]", "assert obj.popitem() == (1, 10)")


def _timed(suite: _Suite, setup: list[str], new: str, small: str | None, params: set[str],
           methods: set[str]) -> None:
    """Items live 5 clock units. Only the first test depends on what happens exactly at 5."""
    one = [*setup, f"obj = {new}", "obj[1] = 10"]
    two = [*one, "clock.value = 3", "obj[2] = 20"]
    suite.add("expiry_boundary", *one, "clock.value = 4", "assert 1 in obj", "clock.value = 5", "assert 1 not in obj")
    for name, check in (("getitem", "assert obj[1] == 10"), ("get", "assert obj.get(1) == 10"),
                        ("len", "assert len(obj) == 1"), ("iter", "assert list(obj) == [1]")):
        suite.add(f"fresh_{name}", *one, "clock.value = 4", check)
    for name, check in (("contains", "assert 1 not in obj"),
                        ("getitem", "assert _outcome(lambda: obj[1]) == 'KeyError'"),
                        ("get", "assert obj.get(1) is None"), ("len", "assert len(obj) == 0"),
                        ("iter", "assert list(obj) == []"), ("pop", "assert obj.pop(1, None) is None"),
                        ("setdefault", "assert obj.setdefault(1, 99) == 99"),
                        ("delitem", "assert _outcome(lambda: obj.__delitem__(1)) == 'KeyError'"),
                        ("popitem", "assert _outcome(obj.popitem) == 'KeyError'")):
        suite.add(f"expired_{name}", *one, "clock.value = 100", check)
    suite.add("expired_currsize", *one, "clock.value = 100", "if hasattr(obj, 'currsize'):",
              "    assert obj.currsize == 0")
    for name, check in (("getitem", "(_outcome(lambda: obj[1]) == 10) == (1 in obj)"),
                        ("get", "(obj.get(1) == 10) == (1 in obj)"),
                        ("iter", "(1 in list(obj)) == (1 in obj)"),
                        ("len", "len(obj) == (1 if 1 in obj else 0)")):
        suite.add(f"agrees_{name}", *one, "for now in range(9):", "    clock.value = now", f"    assert {check}")
    for name, lines in (("contains", ["assert 1 not in obj", "assert 2 in obj"]),
                        ("getitem", ["assert obj[2] == 20", "assert _outcome(lambda: obj[1]) == 'KeyError'"]),
                        ("iter", ["assert list(obj) == [2]"]), ("len", ["assert len(obj) == 1"])):
        suite.add(f"staggered_{name}", *two, "clock.value = 6", *lines)
    suite.add("staggered_all_gone", *two, "clock.value = 9", "assert len(obj) == 0", "assert list(obj) == []")
    renew = [*one, "clock.value = 3", "obj[1] = 11", "clock.value = 6"]
    suite.add("renew_getitem", *renew, "assert obj[1] == 11")
    suite.add("renew_contains", *renew, "assert 1 in obj")
    suite.add("renew_iter", *renew, "assert list(obj) == [1]", "assert len(obj) == 1")
    suite.add("renew_gone", *renew, "clock.value = 9", "assert 1 not in obj", "assert len(obj) == 0")
    suite.add("rewrite_many", *one, "for value in range(11, 21):", "    obj[1] = value", "clock.value = 4",
              "assert list(obj) == [1]", "assert len(obj) == 1", "assert obj[1] == 20")
    if small:
        suite.add("expired_make_room", *setup, f"obj = {small}", "obj[1] = 10", "obj[2] = 20", "clock.value = 3",
                  "obj[3] = 30", "clock.value = 6", "obj[4] = 40", "assert sorted(obj) == [3, 4]",
                  "assert len(obj) == 2")
    if "ttl" in params:
        suite.add("ttl", *one, "if hasattr(obj, 'ttl'):", "    assert obj.ttl == 5")
    if "expire" not in methods:
        return
    suite.add("expire_argument", *one, "clock.value = 100", "assert list(obj.expire(0)) == []",
              "expired = dict(obj.expire())", "assert expired == {1: 10}")
    suite.add("expire_fresh", *one, "clock.value = 4", "assert list(obj.expire()) == []", "assert 1 in obj")
    suite.add("expire_staggered", *two, "clock.value = 6", "assert sorted(obj.expire()) == [(1, 10)]",
              "assert list(obj) == [2]")
    suite.add("expire_time", *two, "assert sorted(obj.expire(6)) == [(1, 10)]", "assert 2 in obj")
    suite.add("expire_after_delete", *two, "del obj[1]", "clock.value = 100",
              "assert sorted(obj.expire()) == [(2, 20)]")
    suite.add("expire_after_rewrite", *one, "for value in range(11, 21):", "    obj[1] = value",
              "clock.value = 100", "assert sorted(obj.expire()) == [(1, 20)]", "assert len(obj) == 0")


# ----------------------------------------------------------------------------------------------
# All tests for a package
# ----------------------------------------------------------------------------------------------

def all_tests(workspace: Path, package: str) -> dict[str, str]:
    """Test name -> source, for every public class whose kind we recognize."""
    index = _index(workspace, package)
    tests: dict[str, str] = {}
    for name, info in index.items():
        if name.startswith("_"):
            continue
        methods, outside, init = _resolve(index, name)
        plain = _constructor(name, init)
        if plain is None:
            continue
        setup, new, params = plain
        description = wb.class_header(workspace, info["file"], name + ".__init__").lower()
        is_sorted = "sorted" in name.lower() or "sorted order" in description
        setlike = {"add", "discard", "__contains__", "__iter__"} <= methods and bool(
            {"isdisjoint", "union", "__and__"} & methods)
        sequence = {"add", "discard", "__iter__", "__getitem__", "count", "bisect_left"} <= methods and not setlike
        mapping = {"__setitem__", "__iter__"} <= methods and not sequence and not setlike and (
            "__getitem__" in methods or bool(outside & MAPPING_BASES))
        slug = re.sub(r"\W+", "_", name).lower()
        variants = [("", "None")] if sequence or setlike else []     # plain order, then a custom sort key
        if variants and "key" in params:
            variants.append(("_keyed", "_neg"))
        for suffix, key in variants:
            suite = _Suite(slug + suffix)
            made = _constructor(name, init, key=bool(suffix))
            filled = _constructor(name, init, key=bool(suffix), iterable="data") if "iterable" in params else None
            if sequence:
                _sequence(suite, made[0], made[1], filled and filled[1], methods, key)
            else:
                _set(suite, made[0], made[1], filled and filled[1], methods, outside, key, is_sorted)
            tests.update(suite.tests)
        suite = _Suite(slug)
        cache = "maxsize" in params
        if mapping:
            _mapping(suite, setup, new, methods, is_sorted and not cache, cache)
        if mapping and cache:
            small = _constructor(name, init, size=3)
            sized = _constructor(name, init, size=100, sized=True) if "getsizeof" in params else None
            _cache(suite, small[0], small[1], sized and sized[1], description)
        if mapping and "timer" in params and ("ttl" in params or "ttu" in params):
            room = _constructor(name, init, size=3) if cache else None
            _timed(suite, setup, new, room and room[1], params, methods)
        tests.update(suite.tests)
    return tests


def render(package: str, functions: list[str], comments: dict[str, str] | None = None) -> str:
    parts = [HEADER.format(package=package).rstrip()]
    for function in functions:
        name = re.search(r"def (\w+)\(", function).group(1)
        if comments and name in comments:
            parts.append(comments[name] + "\n" + function.rstrip())
        else:
            parts.append(function.rstrip())
    return "\n\n\n".join(parts) + "\n"
