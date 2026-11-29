"""Public API surface of a package: classes and module-level functions.

Shared by protocols (deterministic oracles) and black-box (Hypothesis rules). No project names.
"""

from __future__ import annotations

import ast
from pathlib import Path

import wb_core as wb

INTERESTING_DUNDERS = {
    "__init__", "__getitem__", "__setitem__", "__delitem__", "__contains__", "__len__",
    "__iter__", "__reversed__", "__eq__", "__add__", "__iadd__", "__mul__", "__or__", "__and__",
    "__sub__", "__xor__", "__call__",
}


def _signature(node: ast.FunctionDef) -> str:
    args = ast.unparse(node.args)
    doc = ast.get_docstring(node) or ""
    first = doc.strip().splitlines()[0] if doc.strip() else ""
    return f"{node.name}({args})" + (f"  # {first[:100]}" if first else "")


def public_classes(workspace: Path, package: str) -> list[dict]:
    """Public classes with their public methods (including those inherited inside the package)."""
    found: dict[str, dict] = {}
    for rel in wb.package_files(workspace, package):
        try:
            tree = ast.parse((workspace / rel).read_text())
        except (OSError, SyntaxError):
            continue
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                methods = [_signature(n) for n in node.body if isinstance(n, ast.FunctionDef)
                           and (not n.name.startswith("_") or n.name in INTERESTING_DUNDERS)]
                bases = [ast.unparse(b).split(".")[-1] for b in node.bases]
                found[node.name] = {"name": node.name, "file": rel, "own": methods, "bases": bases,
                                    "header": wb.class_header(workspace, rel, node.name + ".__init__")}
    for info in found.values():
        methods, seen, stack = list(info["own"]), {info["name"]}, list(info["bases"])
        while stack:
            base = stack.pop()
            if base in found and base not in seen:
                seen.add(base)
                names = {m.split("(")[0] for m in methods}
                methods += [m for m in found[base]["own"] if m.split("(")[0] not in names]
                stack += found[base]["bases"]
        info["methods"] = methods[:40]
    return list(found.values())


def public_functions(workspace: Path, package: str) -> list[dict]:
    """Public module-level functions (decorators and helpers), with parameter defaults."""
    found: list[dict] = []
    for rel in wb.package_files(workspace, package):
        try:
            tree = ast.parse((workspace / rel).read_text())
        except (OSError, SyntaxError):
            continue
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef) or node.name.startswith("_"):
                continue
            positional = list(node.args.posonlyargs) + list(node.args.args)
            defaults = [None] * (len(positional) - len(node.args.defaults)) + list(node.args.defaults)
            params = []
            for arg, default in zip(positional, defaults):
                value = None
                if default is not None:
                    try:
                        value = ast.literal_eval(default)
                    except Exception:
                        value = ast.unparse(default)
                params.append({"name": arg.arg, "default": value, "required": default is None})
            for arg, default in zip(node.args.kwonlyargs, node.args.kw_defaults):
                value = None
                if default is not None:
                    try:
                        value = ast.literal_eval(default)
                    except Exception:
                        value = ast.unparse(default)
                params.append({"name": arg.arg, "default": value, "required": default is None})
            found.append({
                "name": node.name,
                "file": rel,
                "doc": ast.get_docstring(node) or "",
                "params": params,
                "signature": _signature(node),
            })
    return found
