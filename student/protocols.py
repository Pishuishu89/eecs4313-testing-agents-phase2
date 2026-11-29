"""Deterministic protocol tests against trusted Python containers.

This phase does not know project names. It recognizes capabilities from public class methods and
constructor parameters, then compares sequence, set, mapping, cache and timed-container behavior
with list/dict/set/bisect or a controlled clock. Public memoizing decorators are checked the same
way. Only a failing test explained by one small change that preserves the existing suite is written.
"""

from __future__ import annotations

import ast
import re
import textwrap
import time
from pathlib import Path

import wb_core as wb
from llm import Log
from surface import public_classes, public_functions


def _method_names(info: dict) -> set[str]:
    return {method.split("(", 1)[0] for method in info["methods"]}


def _constructor(workspace: Path, info: dict, *, size: int = 20, timed: bool = False,
                 key: str | None = None) -> tuple[str, set[str]] | None:
    """A conservative constructor assembled from familiar public parameter names."""
    try:
        tree = ast.parse((workspace / info["file"]).read_text())
    except (OSError, SyntaxError):
        return None
    node = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == info["name"]), None)
    if node is None:
        return None
    init = next((n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
    if init is None:
        return f"{info['name']}()", set()
    positional = list(init.args.posonlyargs) + list(init.args.args)
    names = [arg.arg for arg in positional + list(init.args.kwonlyargs) if arg.arg != "self"]
    defaults = [None] * (len(positional) - len(init.args.defaults)) + list(init.args.defaults)
    required = {arg.arg for arg, default in zip(positional, defaults) if arg.arg != "self" and default is None}
    required.update(arg.arg for arg, default in zip(init.args.kwonlyargs, init.args.kw_defaults)
                    if default is None)
    known = {"maxsize", "ttl", "ttu", "timer", "key", "iterable", "load", "getsizeof", "choice"}
    if required - known:
        return None
    args = []
    params = set(names)
    if "maxsize" in params:
        args.append(f"maxsize={size}")
    if "ttl" in params:
        args.append("ttl=5")
    if "ttu" in params:
        args.append("ttu=lambda key, value, now: now + 5")
    if timed and "timer" in params:
        args.append("timer=clock")
    if key is not None and "key" in params:
        args.append(f"key={key}")
    elif "key" in required:
        args.append("key=lambda value: value")
    if "iterable" in required:
        args.append("iterable=[]")
    if "load" in required:
        args.append("load=100")
    return f"{info['name']}({', '.join(args)})", params


def _test(name: str, lines: list[str]) -> str:
    return f"def {name}():\n" + textwrap.indent("\n".join(lines), "    ") + "\n"


def _sequence_tests(info: dict, ctor: str, methods: set[str], *, tag: str = "",
                    key_expr: str | None = None) -> dict[str, str]:
    slug = re.sub(r"\W+", "_", info["name"]).lower() + tag
    sort_key = key_expr or "None"
    insert = (
        f"    ref = sorted(ref + [value], key={sort_key})" if key_expr
        else "    bisect.insort(ref, value)"
    )
    # Values chosen so a non-identity key still has duplicates and mixed membership probes.
    sample = "[5, 1, 3, 3, 2, 8, 0, -1, -3, 4]" if key_expr else "[5, 1, 3, 3, 2, 8, 0]"
    probes = "list(range(-5, 12))" if key_expr else "list(range(10))"
    tests = {
        f"test_protocol_{slug}_sequence": _test(f"test_protocol_{slug}_sequence", [
            f"obj = {ctor}", "ref = []",
            f"for value in {sample}:",
            "    obj.add(value)", insert, "    assert list(obj) == ref",
            "obj.discard(3)", "ref.remove(3)", "assert list(obj) == ref",
            "obj.discard(99)", "assert list(obj) == ref",
        ]),
    }
    if "__contains__" in methods:
        tests[f"test_protocol_{slug}_contains"] = _test(f"test_protocol_{slug}_contains", [
            f"obj = {ctor}", "ref = []",
            f"for value in {sample}:",
            "    obj.add(value)", insert,
            f"assert all((value in obj) == (value in ref) for value in {probes})",
            "assert all((value in obj) == (value in ref) for value in ref)",
        ])
    if "remove" in methods:
        tests[f"test_protocol_{slug}_remove"] = _test(f"test_protocol_{slug}_remove", [
            f"obj = {ctor}", "ref = []",
            f"for value in {sample}:",
            "    obj.add(value)", insert,
            "obj.remove(3)", "ref.remove(3)", "assert list(obj) == ref",
            "try:",
            "    obj.remove(99)",
            "    raised = False",
            "except ValueError:",
            "    raised = True",
            "assert raised",
            "assert list(obj) == ref",
        ])
    if "discard" in methods and key_expr is not None:
        # Insert the key-twin first so lookup must walk (idx += 1) past it.
        tests[f"test_protocol_{slug}_discard"] = _test(f"test_protocol_{slug}_discard", [
            f"obj = {ctor}",
            "obj.add(-1)", "obj.add(1)",
            "obj.discard(1)",
            "assert list(obj) == [-1]",
            "assert -1 in obj",
            "assert 1 not in obj",
        ])
        tests[f"test_protocol_{slug}_discard_twin"] = _test(f"test_protocol_{slug}_discard_twin", [
            f"obj = {ctor}",
            "obj.add(2)", "obj.add(-2)",
            "obj.discard(-2)",
            "assert list(obj) == [2]",
            "assert 2 in obj",
        ])
    if "remove" in methods and key_expr is not None:
        tests[f"test_protocol_{slug}_remove_twin"] = _test(f"test_protocol_{slug}_remove_twin", [
            f"obj = {ctor}",
            "obj.add(-1)", "obj.add(1)",
            "obj.remove(1)",
            "assert list(obj) == [-1]",
            "assert -1 in obj",
            "try:",
            "    obj.remove(1)",
            "    raised = False",
            "except ValueError:",
            "    raised = True",
            "assert raised",
        ])
    if "index" in methods and key_expr is not None:
        tests[f"test_protocol_{slug}_index_dup"] = _test(f"test_protocol_{slug}_index_dup", [
            f"obj = {ctor}", "ref = []",
            "for value in [1, -1, 2, -2, 1, 3, -1]:",
            "    obj.add(value)", f"    ref = sorted(ref + [value], key={sort_key})",
            "assert list(obj) == ref",
            "assert obj.index(1) == ref.index(1)",
            "assert obj.index(-1) == ref.index(-1)",
            "assert obj.index(1, 1) == ref.index(1, 1)",
            "assert obj.index(-1, 1) == ref.index(-1, 1)",
        ])
    if {"count", "bisect_left", "bisect_right"} <= methods and key_expr is None:
        tests[f"test_protocol_{slug}_queries"] = _test(f"test_protocol_{slug}_queries", [
            f"obj = {ctor}", "ref = []",
            "for value in [4, 1, 7, 1, 5, 1, 9, 2]:",
            "    obj.add(value)", "    bisect.insort(ref, value)",
            "for value in [0, 1, 3, 9, 10]:",
            "    assert obj.count(value) == ref.count(value)",
            "    assert obj.bisect_left(value) == bisect.bisect_left(ref, value)",
            "    assert obj.bisect_right(value) == bisect.bisect_right(ref, value)",
        ])
    if {"count", "bisect_left", "bisect_right"} <= methods and key_expr is not None:
        tests[f"test_protocol_{slug}_queries"] = _test(f"test_protocol_{slug}_queries", [
            f"obj = {ctor}", "ref = []",
            "for value in [4, 1, 7, 1, 5, 1, 9, 2, -1, -4]:",
            "    obj.add(value)", f"    ref = sorted(ref + [value], key={sort_key})",
            "for value in [0, 1, 3, 9, 10, -1, -4]:",
            "    assert obj.count(value) == ref.count(value)",
            f"    assert obj.bisect_left(value) == sum(1 for item in ref if ({key_expr})(item) < ({key_expr})(value))",
            f"    assert obj.bisect_right(value) == sum(1 for item in ref if ({key_expr})(item) <= ({key_expr})(value))",
        ])
    if "index" in methods:
        refill = insert
        tests[f"test_protocol_{slug}_index"] = _test(f"test_protocol_{slug}_index", [
            f"obj = {ctor}", "ref = []",
            "for value in [4, 1, 7, 1, 5, 1, 9, 2]:",
            "    obj.add(value)", refill,
            "assert list(obj) == ref",
            "assert obj.index(1) == ref.index(1)",
            "assert obj.index(7) == ref.index(7)",
            "assert obj.index(1, 1) == ref.index(1, 1)",
            "assert obj.index(1, 2) == ref.index(1, 2)",
            "assert obj.index(1, -7, -1) == ref.index(1, -7, -1)",
            "assert obj.index(5, -6, -1) == ref.index(5, -6, -1)",
        ])
        # Split negative-bound checks so one mutant can explain each failure.
        tests[f"test_protocol_{slug}_index_neg_start"] = _test(f"test_protocol_{slug}_index_neg_start", [
            f"obj = {ctor}", "ref = []",
            "for value in [4, 1, 7, 1, 5, 1, 9, 2]:",
            "    obj.add(value)", refill,
            "assert obj.index(1, -6) == ref.index(1, -6)",
            "assert obj.index(7, -3) == ref.index(7, -3)",
            "assert obj.index(5, -4) == ref.index(5, -4)",
        ])
        tests[f"test_protocol_{slug}_index_neg_stop"] = _test(f"test_protocol_{slug}_index_neg_stop", [
            f"obj = {ctor}", "ref = []",
            "for value in [4, 1, 7, 1, 5, 1, 9, 2]:",
            "    obj.add(value)", refill,
            "assert obj.index(1, 0, -1) == ref.index(1, 0, -1)",
            "assert obj.index(4, 0, -2) == ref.index(4, 0, -2)",
            "assert obj.index(2, 1, -1) == ref.index(2, 1, -1)",
        ])
    # Value-based irange matches list filtering only when order is by the values themselves.
    if "irange" in methods and key_expr is None:
        tests[f"test_protocol_{slug}_irange"] = _test(f"test_protocol_{slug}_irange", [
            f"obj = {ctor}", "ref = []",
            f"for value in {sample}:",
            "    obj.add(value)", insert,
            "assert list(obj.irange(2, 5)) == [item for item in ref if 2 <= item <= 5]",
            "assert list(obj.irange(2, 5, inclusive=(False, False))) == "
            "[item for item in ref if 2 < item < 5]",
            "assert list(obj.irange()) == list(ref)",
        ])
    if "irange_key" in methods and key_expr is not None:
        tests[f"test_protocol_{slug}_irange_key"] = _test(f"test_protocol_{slug}_irange_key", [
            f"obj = {ctor}", "ref = []",
            "for value in [11, 12, 13, 14, 15, 10, 16, -12, -14]:",
            "    obj.add(value)", f"    ref = sorted(ref + [value], key={sort_key})",
            f"key = {key_expr}",
            "lo, hi = key(14), key(12)",
            "minimum, maximum = (lo, hi) if lo <= hi else (hi, lo)",
            "got = list(obj.irange_key(minimum, maximum))",
            "expected = [item for item in ref if minimum <= key(item) <= maximum]",
            "assert got == expected",
            "got = list(obj.irange_key(minimum, maximum, inclusive=(False, False)))",
            "expected = [item for item in ref if minimum < key(item) < maximum]",
            "assert got == expected",
            # Exclusive upper bound past every key: still agree with the filtered reference.
            "past = max(key(item) for item in ref) + 5",
            "got = list(obj.irange_key(minimum, past, inclusive=(True, False)))",
            "expected = [item for item in ref if minimum <= key(item) < past]",
            "assert got == expected",
        ])
    if "__delitem__" in methods and key_expr is None:
        tests[f"test_protocol_{slug}_delete"] = _test(f"test_protocol_{slug}_delete", [
            f"obj = {ctor}", "ref = []",
            "for value in [8, 1, 6, 2, 7, 3, 5, 4]:",
            "    obj.add(value)", "    bisect.insort(ref, value)",
            "del obj[2:6]", "del ref[2:6]", "assert list(obj) == ref",
            "del obj[-1]", "del ref[-1]", "assert list(obj) == ref",
        ])
    return tests


def _set_tests(info: dict, ctor: str, methods: set[str]) -> dict[str, str]:
    slug = re.sub(r"\W+", "_", info["name"]).lower()
    tests = {
        f"test_protocol_{slug}_set": _test(f"test_protocol_{slug}_set", [
            f"obj = {ctor}", "ref = set()",
            "for value in [5, 1, 3, 3, 2, 8, 0]:",
            "    obj.add(value)", "    ref.add(value)", "    assert set(obj) == ref",
            "for value in [3, 99, 0]:",
            "    obj.discard(value)", "    ref.discard(value)", "    assert set(obj) == ref",
            "assert all((value in obj) == (value in ref) for value in range(10))",
        ]),
    }
    if "count" in methods:
        tests[f"test_protocol_{slug}_count"] = _test(f"test_protocol_{slug}_count", [
            f"obj = {ctor}",
            "for value in [5, 1, 3, 2, 8, 0, 1]:",
            "    obj.add(value)",
            "assert obj.count(1) == 1",
            "assert obj.count(3) == 1",
            "assert obj.count(99) == 0",
            "assert all(obj.count(value) == (1 if value in obj else 0) for value in range(10))",
        ])
    return tests


def _mapping_tests(info: dict, ctor: str, cache: bool) -> dict[str, str]:
    slug = re.sub(r"\W+", "_", info["name"]).lower()
    name = f"test_protocol_{slug}_mapping"
    lines = [
        f"obj = {ctor}", "ref = {}",
        "for key, value in [(4, 40), (1, 10), (7, 70), (2, 20), (1, 11)]:",
        "    obj[key] = value", "    ref[key] = value",
        "    assert {key: obj[key] for key in obj} == ref",
        "del obj[4]", "del ref[4]", "assert {key: obj[key] for key in obj} == ref",
        "assert all((key in obj) == (key in ref) for key in range(9))",
    ]
    if cache:
        lines += ["if hasattr(obj, 'currsize'):", "    assert obj.currsize == len(obj)"]
    return {name: _test(name, lines)}


def _sorted_mapping_tests(info: dict, ctor: str, methods: set[str], description: str) -> dict[str, str]:
    """Default popitem/peekitem against key order when the class documents sorted/ordered keys."""
    if not ({"popitem", "peekitem"} <= methods):
        return {}
    if "sorted" not in description and "ordered" not in description:
        return {}
    slug = re.sub(r"\W+", "_", info["name"]).lower()
    name = f"test_protocol_{slug}_sorted_ends"
    return {name: _test(name, [
        f"obj = {ctor}",
        "for key, value in [('c', 3), ('a', 1), ('b', 2)]:",
        "    obj[key] = value",
        "assert list(obj) == ['a', 'b', 'c']",
        "assert obj.peekitem(0) == ('a', 1)",
        "assert obj.peekitem(-1) == ('c', 3)",
        "assert obj.peekitem() == ('c', 3)",
        "assert obj.popitem() == ('c', 3)",
        "assert list(obj) == ['a', 'b']",
        "assert obj.popitem(0) == ('a', 1)",
        "assert list(obj) == ['b']",
    ])}


def _cache_tests(info: dict, ctor3: str, methods: set[str], description: str) -> dict[str, str]:
    slug = re.sub(r"\W+", "_", info["name"]).lower()
    tests = {}
    name = f"test_protocol_{slug}_capacity"
    tests[name] = _test(name, [
        f"obj = {ctor3}",
        "for key in range(8):",
        "    obj[key] = key * 10", "    assert len(obj) <= 3",
        "    if hasattr(obj, 'currsize') and hasattr(obj, 'maxsize'):",
        "        assert obj.currsize <= obj.maxsize",
        "    assert all(obj[present] == present * 10 for present in obj)",
    ])
    policy = ""
    if "least recently used" in description:
        policy = "lru"
    elif "least frequently used" in description:
        policy = "lfu"
    elif "first in first out" in description:
        policy = "fifo"
    if policy == "lru":
        name = f"test_protocol_{slug}_lru"
        tests[name] = _test(name, [
            f"obj = {ctor3}", "obj[1] = 10", "obj[2] = 20", "obj[3] = 30",
            "assert obj[1] == 10", "obj[4] = 40", "assert set(obj) == {1, 3, 4}",
        ])
    elif policy == "lfu":
        name = f"test_protocol_{slug}_lfu"
        tests[name] = _test(name, [
            f"obj = {ctor3}", "obj[1] = 10", "obj[2] = 20", "obj[3] = 30",
            "obj[1]", "obj[1]", "obj[2]", "obj[4] = 40", "assert set(obj) == {1, 2, 4}",
        ])
    elif policy == "fifo":
        name = f"test_protocol_{slug}_fifo"
        tests[name] = _test(name, [
            f"obj = {ctor3}", "obj[1] = 10", "obj[2] = 20", "obj[3] = 30",
            "obj[1]", "obj[4] = 40", "assert set(obj) == {2, 3, 4}",
        ])
    return tests


def _timed_tests(info: dict, ctor: str, params: set[str], methods: set[str]) -> dict[str, str]:
    if not ("expire" in methods and "timer" in params and ("ttl" in params or "ttu" in params)):
        return {}
    slug = re.sub(r"\W+", "_", info["name"]).lower()
    name = f"test_protocol_{slug}_expiry_boundary"
    tests = {name: _test(name, [
        "clock = _Clock()", f"obj = {ctor}", "obj[1] = 10",
        "clock.value = 4", "assert 1 in obj",
        "clock.value = 5", "assert 1 not in obj",
    ])}
    # getitem / delitem must agree with membership on the same clock (no separate policy guess).
    tests[f"test_protocol_{slug}_expiry_getitem"] = _test(f"test_protocol_{slug}_expiry_getitem", [
        "clock = _Clock()", f"obj = {ctor}", "obj[1] = 10",
        "clock.value = 4", "assert obj[1] == 10",
        "clock.value = 5",
        "try:",
        "    obj[1]",
        "    raised = False",
        "except KeyError:",
        "    raised = True",
        "assert raised",
    ])
    tests[f"test_protocol_{slug}_expiry_delitem"] = _test(f"test_protocol_{slug}_expiry_delitem", [
        "clock = _Clock()", f"obj = {ctor}", "obj[1] = 10",
        "clock.value = 5",
        "try:",
        "    del obj[1]",
        "    raised = False",
        "except KeyError:",
        "    raised = True",
        "assert raised",
    ])
    name = f"test_protocol_{slug}_expire_argument"
    tests[name] = _test(name, [
        "clock = _Clock()", f"obj = {ctor}", "obj[1] = 10",
        "clock.value = 100", "assert list(obj.expire(0)) == []",
        "expired = dict(obj.expire())", "assert expired == {1: 10}",
    ])
    return tests


def _callable_ref(package: str, info: dict) -> str:
    """Importable reference for a public function (top-level name or package.sub.module.fn)."""
    rel = info["file"].replace("\\", "/")
    stem = rel[:-3] if rel.endswith(".py") else rel
    if stem.endswith("/__init__"):
        return info["name"]
    return f"{stem.replace('/', '.')}.{info['name']}"


def _decorator_tests(package: str, info: dict) -> dict[str, str]:
    """Memoizing decorator factories: bare @f, sized @f(maxsize=...), and cache=/info= factories."""
    target = _callable_ref(package, info)
    slug = re.sub(r"\W+", "_", info["name"]).lower()
    doc = info["doc"].lower()
    params = info["params"]
    by_name = {p["name"]: p for p in params}
    looks_memo = "memoiz" in doc or ("decorator" in doc and "cache" in doc) or "maxsize" in by_name
    if not looks_memo:
        return {}
    tests: dict[str, str] = {}
    maxsize = by_name.get("maxsize")
    # functools-style: @decorator uses the callable(maxsize) branch and the documented default size.
    if maxsize and isinstance(maxsize.get("default"), int) and params and params[0]["name"] == "maxsize":
        default = maxsize["default"]
        tests[f"test_protocol_{slug}_bare_maxsize"] = _test(f"test_protocol_{slug}_bare_maxsize", [
            f"@{target}",
            "def _probe(value):",
            "    return value",
            "if hasattr(_probe, 'cache_parameters'):",
            f"    assert _probe.cache_parameters().get('maxsize') == {default}",
            "if hasattr(_probe, 'cache') and hasattr(_probe.cache, 'maxsize'):",
            f"    assert _probe.cache.maxsize == {default}",
        ])
        tests[f"test_protocol_{slug}_memoize"] = _test(f"test_protocol_{slug}_memoize", [
            "calls = []",
            f"@{target}",
            "def _probe(value):",
            "    calls.append(value)",
            "    return value * 2",
            "assert _probe(3) == 6",
            "assert _probe(3) == 6",
            "assert calls == [3]",
        ])
        tests[f"test_protocol_{slug}_capacity"] = _test(f"test_protocol_{slug}_capacity", [
            f"@{target}(maxsize=3)",
            "def _probe(value):",
            "    return value",
            "for value in range(10):",
            "    assert _probe(value) == value",
            "if hasattr(_probe, 'cache'):",
            "    assert len(_probe.cache) <= 3",
            "if hasattr(_probe, 'cache_parameters'):",
            "    assert _probe.cache_parameters().get('maxsize') == 3",
        ])
    # cache= factory with optional info=True (hits/misses / clear).
    required = [p["name"] for p in params if p["required"]]
    if required and required[0] == "cache":
        if "method" in doc:
            tests[f"test_protocol_{slug}_method_clear"] = _test(f"test_protocol_{slug}_method_clear", [
                "store = {}",
                "class _Holder:",
                "    def __init__(self):",
                "        self.store = store",
                f"    @{target}(lambda self: self.store)",
                "    def probe(self, value):",
                "        return value * 3",
                "holder = _Holder()",
                "assert holder.probe(4) == 12",
                "assert store",
                "holder.probe.cache_clear(holder)",
                "assert store == {}",
            ])
            # cache(self) may be None: clear must no-op without error.
            tests[f"test_protocol_{slug}_method_clear_none"] = _test(
                f"test_protocol_{slug}_method_clear_none", [
                    "class _Holder:",
                    f"    @{target}(lambda self: None)",
                    "    def probe(self, value):",
                    "        return value",
                    "holder = _Holder()",
                    "assert holder.probe(2) == 2",
                    "holder.probe.cache_clear(holder)",
                    "assert holder.probe(2) == 2",
                ])
        else:
            tests[f"test_protocol_{slug}_info"] = _test(f"test_protocol_{slug}_info", [
                "store = {}",
                f"@{target}(store, info=True)",
                "def _probe(value):",
                "    return value * 2",
                "assert _probe.cache_info().hits == 0",
                "assert _probe.cache_info().misses == 0",
                "assert _probe(5) == 10",
                "assert _probe(5) == 10",
                "assert _probe.cache_info().hits == 1",
                "assert _probe.cache_info().misses == 1",
                "_probe.cache_clear()",
                "assert _probe.cache_info().hits == 0",
                "assert _probe.cache_info().misses == 0",
                "assert store == {}",
            ])
            # cache=None: every call is a miss; hits stay 0.
            tests[f"test_protocol_{slug}_info_uncached"] = _test(
                f"test_protocol_{slug}_info_uncached", [
                    f"@{target}(None, info=True)",
                    "def _probe(value):",
                    "    return value * 2",
                    "assert _probe.cache_info().hits == 0",
                    "assert _probe.cache_info().misses == 0",
                    "assert _probe(1) == 2",
                    "assert _probe(1) == 2",
                    "assert _probe.cache_info().hits == 0",
                    "assert _probe.cache_info().misses == 2",
                    "_probe.cache_clear()",
                    "assert _probe.cache_info().hits == 0",
                    "assert _probe.cache_info().misses == 0",
                ])
            # Distinct keys accumulate misses one-by-one.
            tests[f"test_protocol_{slug}_info_distinct"] = _test(
                f"test_protocol_{slug}_info_distinct", [
                    "store = {}",
                    f"@{target}(store, info=True)",
                    "def _probe(value):",
                    "    return value",
                    "assert _probe(1) == 1",
                    "assert _probe(2) == 2",
                    "assert _probe(3) == 3",
                    "assert _probe.cache_info().misses == 3",
                    "assert _probe.cache_info().hits == 0",
                    "assert _probe(2) == 2",
                    "assert _probe.cache_info().hits == 1",
                    "assert _probe.cache_info().misses == 3",
                ])
    return tests


def _all_tests(workspace: Path, package: str) -> tuple[dict[str, str], list[str]]:
    """Return (test name -> source, submodule imports needed by decorator tests)."""
    tests: dict[str, str] = {}
    imports: set[str] = set()
    for info in public_classes(workspace, package):
        methods = _method_names(info)
        normal = _constructor(workspace, info)
        if normal is None:
            continue
        ctor, params = normal
        description = info["header"].lower()
        cache = "maxsize" in params
        setlike = {"add", "discard", "__contains__", "__iter__"} <= methods and bool(
            {"isdisjoint", "union", "__and__"} & methods)
        sequence = {"add", "discard", "__iter__", "__getitem__", "count", "bisect_left"} <= methods \
            and not setlike
        # __getitem__ is often inherited from dict/base classes and may not appear in the AST.
        mapping = {"__setitem__", "__iter__"} <= methods and (
            "__getitem__" in methods or "__delitem__" in methods or "pop" in methods
        ) and not sequence and not setlike
        if sequence:
            tests.update(_sequence_tests(info, ctor, methods))
            if "key" in params:
                # abs creates same-key collisions (1 and -1), which membership/remove must walk.
                keyed = _constructor(workspace, info, key="(lambda value: abs(value))")
                if keyed:
                    tests.update(_sequence_tests(info, keyed[0], methods, tag="_keyed",
                                                 key_expr="(lambda value: abs(value))"))
        elif setlike:
            tests.update(_set_tests(info, ctor, methods))
        elif mapping:
            tests.update(_mapping_tests(info, ctor, cache))
            tests.update(_sorted_mapping_tests(info, ctor, methods, description))
        if cache:
            small = _constructor(workspace, info, size=3)
            if small:
                tests.update(_cache_tests(info, small[0], methods, description))
        timed = _constructor(workspace, info, size=10, timed=True)
        if timed:
            tests.update(_timed_tests(info, timed[0], timed[1], methods))
    for info in public_functions(workspace, package):
        deco = _decorator_tests(package, info)
        if not deco:
            continue
        tests.update(deco)
        ref = _callable_ref(package, info)
        if "." in ref:
            imports.add(ref.rsplit(".", 1)[0])
    return tests, sorted(imports)


def _file(package: str, functions: list[str], comments: dict[str, str] | None = None,
          imports: list[str] | None = None) -> str:
    parts = [
        "# Deterministic public-protocol tests against Python's built-in containers.",
        "import bisect", "import pytest", f"import {package}", f"from {package} import *",
    ]
    for module in imports or ():
        parts.append(f"import {module}")
    parts.append("""class _Clock:
    def __init__(self):
        self.value = 0
    def __call__(self):
        return self.value""")
    for function in functions:
        name = re.search(r"def (\w+)\(", function).group(1)
        if comments and name in comments:
            parts.append(comments[name])
        parts.append(function)
    return "\n\n".join(parts).rstrip() + "\n"


def run_protocols(runner: wb.Runner, survey: wb.Survey, workspace: Path, *,
                  log_dir: Path | None = None, time_budget: float = 600.0) -> dict:
    started = time.time()
    log = Log(log_dir, "protocols")
    functions, imports = _all_tests(workspace, runner.package)
    if not functions:
        summary = {"generated": 0, "accepted": 0, "fixed_spots": []}
        log.save(summary)
        return summary
    draft = "test_protocol_draft.py"
    target = f"{wb.NEW_TESTS}/{draft}"
    content = _file(runner.package, list(functions.values()), imports=imports)
    if wb.source_problems(content):
        summary = {"generated": len(functions), "accepted": 0, "problems": wb.source_problems(content)}
        log.save(summary)
        return summary
    extra = {draft: content}
    current = wb.run_new_tests(runner, [target], None, trace=True, extra=extra, include_workspace_tests=False)
    # Prefer small keyed discard/remove/index failures first so one mutant can explain each.
    def _priority(name: str) -> tuple[int, str]:
        for rank, needle in enumerate(("bare_maxsize", "info_uncached", "info_distinct", "_info",
                                       "method_clear",
                                       "_keyed_discard_twin", "_keyed_discard", "_keyed_remove_twin",
                                       "_keyed_remove", "index_neg_start", "index_neg_stop",
                                       "_keyed_index_dup", "_keyed_contains", "_keyed_irange_key",
                                       "_keyed_index", "expiry_getitem", "expiry_delitem",
                                       "_contains", "_remove", "_irange", "_index", "memoize",
                                       "_keyed", "expire", "lfu", "lru", "fifo")):
            if needle in name:
                return (rank, name)
        return (50, name)

    failing = []
    for name in functions:
        nodeid = f"{target}::{name}"
        result = current.get("results", {}).get(nodeid, {})
        if result.get("outcome") in ("failed", "error") and not wb.is_test_error(result):
            failing.append(name)
    failing.sort(key=_priority)
    accepted, comments, fixed, claimed = [], {}, [], set()
    deadline = started + time_budget
    for name in failing:
        if time.time() > deadline:
            break
        nodeid = f"{target}::{name}"
        fix = wb.explain_failure(runner, survey, nodeid, current.get("lines", {}).get(nodeid, []),
                                 max_runs=50, deadline=deadline, extra=extra)
        if fix is None or (fix.file, fix.line) in claimed:
            continue
        stable = wb.run_new_tests(runner, [target], None, only=[nodeid], extra=extra,
                                  include_workspace_tests=False, hashseed="1")
        if stable.get("results", {}).get(nodeid, {}).get("outcome") not in ("failed", "error"):
            continue
        claimed.add((fix.file, fix.line))
        accepted.append(name)
        fixed.append((fix.file, fix.start, fix.end))
        comments[name] = f"# likely bug: {fix.file}:{fix.line}  `{fix.before}`  ->  `{fix.after}`"
        log.note(event="accepted", test=name, fix=fix.id)
    if accepted:
        path = workspace / wb.NEW_TESTS / "test_01_protocols.py"
        path.parent.mkdir(exist_ok=True)
        # Keep only submodule imports still referenced by accepted tests.
        used = sorted({mod for mod in imports if any(mod + "." in functions[name] for name in accepted)})
        path.write_text(_file(runner.package, [functions[name] for name in accepted], comments, used))
    summary = {"generated": len(functions), "failing": sum(
        current.get("results", {}).get(f"{target}::{name}", {}).get("outcome") in ("failed", "error")
        for name in functions), "accepted": len(accepted), "tests": accepted,
        "fixed_spots": fixed, "seconds": round(time.time() - started)}
    log.save(summary)
    return summary
