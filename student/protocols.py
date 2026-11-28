"""Deterministic protocol tests against trusted Python containers.

This phase does not know project names. It recognizes capabilities from public class methods and
constructor parameters, then compares sequence, set, mapping, cache and timed-container behavior
with list/dict/set/bisect or a controlled clock. Only a failing test explained by one small change
that preserves the existing suite is written.
"""

from __future__ import annotations

import ast
import re
import textwrap
import time
from pathlib import Path

import wb_core as wb
from blackbox import public_classes
from llm import Log


def _method_names(info: dict) -> set[str]:
    return {method.split("(", 1)[0] for method in info["methods"]}


def _constructor(workspace: Path, info: dict, *, size: int = 20, timed: bool = False) -> tuple[str, set[str]] | None:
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
    if "key" in required:
        args.append("key=lambda value: value")
    if "iterable" in required:
        args.append("iterable=[]")
    if "load" in required:
        args.append("load=100")
    return f"{info['name']}({', '.join(args)})", params


def _test(name: str, lines: list[str]) -> str:
    return f"def {name}():\n" + textwrap.indent("\n".join(lines), "    ") + "\n"


def _sequence_tests(info: dict, ctor: str, methods: set[str]) -> dict[str, str]:
    slug = re.sub(r"\W+", "_", info["name"]).lower()
    tests = {
        f"test_protocol_{slug}_sequence": _test(f"test_protocol_{slug}_sequence", [
            f"obj = {ctor}", "ref = []",
            "for value in [5, 1, 3, 3, 2, 8, 0]:",
            "    obj.add(value)", "    bisect.insort(ref, value)", "    assert list(obj) == ref",
            "obj.discard(3)", "ref.remove(3)", "assert list(obj) == ref",
            "obj.discard(99)", "assert list(obj) == ref",
        ]),
    }
    if {"count", "bisect_left", "bisect_right"} <= methods:
        tests[f"test_protocol_{slug}_queries"] = _test(f"test_protocol_{slug}_queries", [
            f"obj = {ctor}", "ref = []",
            "for value in [4, 1, 7, 1, 5, 1, 9, 2]:",
            "    obj.add(value)", "    bisect.insort(ref, value)",
            "for value in [0, 1, 3, 9, 10]:",
            "    assert obj.count(value) == ref.count(value)",
            "    assert obj.bisect_left(value) == bisect.bisect_left(ref, value)",
            "    assert obj.bisect_right(value) == bisect.bisect_right(ref, value)",
        ])
    if "__delitem__" in methods:
        tests[f"test_protocol_{slug}_delete"] = _test(f"test_protocol_{slug}_delete", [
            f"obj = {ctor}", "ref = []",
            "for value in [8, 1, 6, 2, 7, 3, 5, 4]:",
            "    obj.add(value)", "    bisect.insort(ref, value)",
            "del obj[2:6]", "del ref[2:6]", "assert list(obj) == ref",
            "del obj[-1]", "del ref[-1]", "assert list(obj) == ref",
        ])
    return tests


def _set_tests(info: dict, ctor: str) -> dict[str, str]:
    slug = re.sub(r"\W+", "_", info["name"]).lower()
    name = f"test_protocol_{slug}_set"
    return {name: _test(name, [
        f"obj = {ctor}", "ref = set()",
        "for value in [5, 1, 3, 3, 2, 8, 0]:",
        "    obj.add(value)", "    ref.add(value)", "    assert set(obj) == ref",
        "for value in [3, 99, 0]:",
        "    obj.discard(value)", "    ref.discard(value)", "    assert set(obj) == ref",
        "assert all((value in obj) == (value in ref) for value in range(10))",
    ])}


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
    name = f"test_protocol_{slug}_expire_argument"
    tests[name] = _test(name, [
        "clock = _Clock()", f"obj = {ctor}", "obj[1] = 10",
        "clock.value = 100", "assert list(obj.expire(0)) == []",
        "expired = dict(obj.expire())", "assert expired == {1: 10}",
    ])
    return tests


def _all_tests(workspace: Path, package: str) -> dict[str, str]:
    tests: dict[str, str] = {}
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
        mapping = {"__setitem__", "__getitem__", "__iter__"} <= methods and not sequence and not setlike
        if sequence:
            tests.update(_sequence_tests(info, ctor, methods))
        elif setlike:
            tests.update(_set_tests(info, ctor))
        elif mapping:
            tests.update(_mapping_tests(info, ctor, cache))
        if cache:
            small = _constructor(workspace, info, size=3)
            if small:
                tests.update(_cache_tests(info, small[0], methods, description))
        timed = _constructor(workspace, info, size=10, timed=True)
        if timed:
            tests.update(_timed_tests(info, timed[0], timed[1], methods))
    return tests


def _file(package: str, functions: list[str], comments: dict[str, str] | None = None) -> str:
    parts = [
        "# Deterministic public-protocol tests against Python's built-in containers.",
        "import bisect", "import pytest", f"from {package} import *",
        """class _Clock:
    def __init__(self):
        self.value = 0
    def __call__(self):
        return self.value""",
    ]
    for function in functions:
        name = re.search(r"def (\w+)\(", function).group(1)
        if comments and name in comments:
            parts.append(comments[name])
        parts.append(function)
    return "\n\n".join(parts).rstrip() + "\n"


def run_protocols(runner: wb.Runner, survey: wb.Survey, workspace: Path, *,
                  log_dir: Path | None = None, time_budget: float = 240.0) -> dict:
    started = time.time()
    log = Log(log_dir, "protocols")
    functions = _all_tests(workspace, runner.package)
    if not functions:
        summary = {"generated": 0, "accepted": 0, "fixed_spots": []}
        log.save(summary)
        return summary
    draft = "test_protocol_draft.py"
    target = f"{wb.NEW_TESTS}/{draft}"
    content = _file(runner.package, list(functions.values()))
    if wb.source_problems(content):
        summary = {"generated": len(functions), "accepted": 0, "problems": wb.source_problems(content)}
        log.save(summary)
        return summary
    extra = {draft: content}
    current = wb.run_new_tests(runner, [target], None, trace=True, extra=extra, include_workspace_tests=False)
    accepted, comments, fixed, claimed = [], {}, [], set()
    deadline = started + time_budget
    for name in functions:
        if time.time() > deadline:
            break
        nodeid = f"{target}::{name}"
        result = current.get("results", {}).get(nodeid, {})
        if result.get("outcome") not in ("failed", "error") or wb.is_test_error(result):
            continue
        fix = wb.explain_failure(runner, survey, nodeid, current.get("lines", {}).get(nodeid, []),
                                 max_runs=35, deadline=deadline, extra=extra)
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
        path.write_text(_file(runner.package, [functions[name] for name in accepted], comments))
    summary = {"generated": len(functions), "failing": sum(
        current.get("results", {}).get(f"{target}::{name}", {}).get("outcome") in ("failed", "error")
        for name in functions), "accepted": len(accepted), "tests": accepted,
        "fixed_spots": fixed, "seconds": round(time.time() - started)}
    log.save(summary)
    return summary
