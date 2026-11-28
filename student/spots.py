"""Weak spots: places in the code where a small change goes unnoticed by the existing tests.

The mutation survey in wb_core gives surviving variants (mutants). Here they are grouped by place in
the code (a Spot: one character span with its current text and its surviving alternatives) and by
unit (a method `Class.method` or a top-level function), which is what one prompt is about.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import wb_core as wb

KIND_ORDER = {"constant": 0, "comparison": 1, "arithmetic": 2, "boolean": 3, "remove_not": 4, "add_not": 5}


def unit_of(function: str, classes: set[str]) -> str:
    parts = function.split(".")
    if parts[0] in classes and len(parts) > 1:
        return ".".join(parts[:2])
    return parts[0]


def top_level_classes(workspace: Path, rel: str) -> set[str]:
    tree = ast.parse((workspace / rel).read_text())
    return {n.name for n in tree.body if isinstance(n, ast.ClassDef)}


class Spot:
    """One place in the code with its current text and its surviving variants."""

    def __init__(self, unit: str, mutants: list[wb.Mutant]):
        self.unit = unit
        self.mutants = mutants
        first = mutants[0]
        self.file, self.line, self.start, self.end = first.file, first.line, first.start, first.end
        self.current_text = first.before
        self.kind = first.kind

    @property
    def key(self) -> tuple[str, int, int]:
        return self.file, self.start, self.end


def build_units(runner: wb.Runner, survey: wb.Survey) -> dict[tuple[str, str], list[Spot]]:
    """All spots that have mutants, grouped by unit, ordered within a unit by position."""
    classes: dict[str, set[str]] = {}
    by_unit: dict[tuple[str, str], dict[tuple[int, int], list[wb.Mutant]]] = {}
    with wb.SURVEY_LOCK:
        mutants = [wb.Mutant(**d) for d in survey.mutants.values()]
    for m in mutants:
        if m.file not in classes:
            classes[m.file] = top_level_classes(runner.workspace, m.file)
        unit = unit_of(m.function, classes[m.file])
        by_unit.setdefault((m.file, unit), {}).setdefault((m.start, m.end), []).append(m)
    return {key: [Spot(key[1], ms) for _, ms in sorted(spans.items())] for key, spans in by_unit.items()}


def unit_status(survey: wb.Survey, spots: list[Spot]) -> tuple[bool, list[Spot]]:
    """(every variant classified?, the spots restricted to their surviving variants)."""
    ready, weak = True, []
    with wb.SURVEY_LOCK:
        status = dict(survey.status)
    for spot in spots:
        alive = []
        for m in spot.mutants:
            st = status.get(m.id)
            if st is None:
                ready = False
            elif st in ("survived", "uncovered"):
                alive.append(m)
        if alive:
            weak.append(Spot(spot.unit, alive))
    weak.sort(key=lambda s: (KIND_ORDER.get(s.kind, 9), s.line))
    return ready, weak


def hide_lines(source: str, hide: dict[int, str]) -> str:
    """Replace numbered source lines (from wb_core.function_source) with a placeholder comment."""
    out = []
    for line in source.splitlines():
        match = re.match(r"^(>>|  )\s*(\d+)  (.*)$", line)
        if match and int(match.group(2)) in hide:
            code = match.group(3)
            indent = code[:len(code) - len(code.lstrip())]
            out.append(f">>{int(match.group(2)):5d}  {indent}# <{hide[int(match.group(2))]}>")
        else:
            out.append(line)
    return "\n".join(out)
