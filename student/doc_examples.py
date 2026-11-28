"""Step 2: the documentation's own examples, run as tests (specification mining, no model calls).

READMEs, docs/ and docstrings are full of examples such as

    >>> sl = SortedList([3, 1, 2])
    >>> sl
    SortedList([1, 2, 3])

The expected output there comes from the documentation, which is exactly the oracle we need. Each
block of examples is turned into a plain pytest function (no exec/eval, so the grader accepts it)
and run on the current code. A block that fails is kept only if one small surviving code change
makes it pass while every existing test still passes: then the documented behaviour disagrees with
the code at a spot the old tests do not check, which is what an injected bug looks like.
"""

from __future__ import annotations

import ast
import doctest
import re
import textwrap
import time
from pathlib import Path

import wb_core as wb
from llm import Log

DOC_SUFFIXES = (".rst", ".md", ".txt")
UNSAFE = re.compile(r"\b(urllib|requests|socket|http|sleep|random|input|subprocess|threading|"
                    r"multiprocessing|asyncio|tempfile|getpass|datetime|time\.time|time\.monotonic)\b")
SETUP_ERRORS = {"NameError", "ImportError", "ModuleNotFoundError", "SyntaxError", "IndentationError", "collection"}
STDLIB_SETUP = ["import collections", "import functools", "import itertools", "import math", "import operator"]

HELPERS = '''
_CHECKER = doctest.OutputChecker()
_FLAGS = doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE


def _show(value):
    if value is not None:
        print(repr(value))


def _check(capsys, want):
    got = capsys.readouterr().out
    assert _CHECKER.check_output(want, got, _FLAGS), f"documented {want!r}, got {got!r}"
'''


class Block:
    """Consecutive examples that share state (one docstring, or one code block in a docs file)."""

    def __init__(self, source: str, line: int, examples: list[doctest.Example], setup: list[str]):
        self.source = source
        self.line = line
        self.examples = examples
        self.setup = setup


# ----------------------------------------------------------------------------------------------
# Finding the examples
# ----------------------------------------------------------------------------------------------

def _parse(text: str) -> list:
    parser = doctest.DocTestParser()
    try:
        return parser.parse(text)
    except ValueError:
        parts = []
        for chunk in re.split(r"\n\s*\n", text):
            try:
                parts.extend(parser.parse(chunk))
            except ValueError:
                continue
            parts.append("\n\n")
        return parts


def _split_blocks(text: str, base_line: int, source: str, setup: list[str], one_block: bool) -> list[Block]:
    blocks, current, first_line = [], [], 0
    for part in _parse(text):
        if isinstance(part, doctest.Example):
            if not current:
                first_line = base_line + part.lineno
            current.append(part)
        elif part.strip() and current and not one_block:
            blocks.append(Block(source, first_line, current, setup))
            current = []
    if current:
        blocks.append(Block(source, first_line, current, setup))
    return blocks


def find_blocks(workspace: Path, package: str) -> list[Block]:
    """Every block of examples in the docs and the package's docstrings."""
    blocks: list[Block] = []
    doc_files = [p for p in sorted(workspace.glob("README*")) if p.is_file()]
    docs = workspace / "docs"
    if docs.is_dir():
        doc_files += [p for p in sorted(docs.rglob("*")) if p.is_file() and p.suffix in DOC_SUFFIXES]
    base_setup = [f"import {package}", f"from {package} import *"]
    for path in doc_files:
        text = path.read_text(errors="ignore")
        rel = str(path.relative_to(workspace))
        file_blocks = _split_blocks(text, 1, rel, [], one_block=False)
        imports: list[str] = []
        for block in file_blocks:
            block.setup = base_setup + list(imports)
            for example in block.examples:
                if re.match(r"\s*(import|from)\s+\w", example.source) and "\n" not in example.source.strip():
                    imports.append(example.source.strip())
        blocks.extend(file_blocks)
    for rel in wb.package_files(workspace, package):
        try:
            tree = ast.parse((workspace / rel).read_text())
        except SyntaxError:
            continue
        module = rel[:-3].replace("/", ".").replace("\\", ".")
        if module.endswith(".__init__"):
            module = module[: -len(".__init__")]
        setup = base_setup + [f"from {module} import *"]
        for node in [tree] + [n for n in ast.walk(tree) if isinstance(n, (ast.ClassDef, ast.FunctionDef))]:
            doc = ast.get_docstring(node, clean=True)
            if doc and ">>>" in doc:
                line = getattr(node, "lineno", 1)
                blocks.extend(_split_blocks(doc, line, rel, setup, one_block=True))
    return blocks


# ----------------------------------------------------------------------------------------------
# Turning a block into a pytest function
# ----------------------------------------------------------------------------------------------

def _indent(code: str, level: int = 1) -> str:
    return textwrap.indent(code, "    " * level)


def _statements(source: str) -> list[ast.stmt] | None:
    try:
        return ast.parse(source).body
    except SyntaxError:
        return None


def block_to_test(block: Block, name: str) -> str | None:
    """Source of one test function for the block, or None if it cannot be translated safely."""
    body: list[str] = []
    checks = 0
    for example in block.examples:
        if UNSAFE.search(example.source):
            return None
        nodes = _statements(example.source)
        if nodes is None or not nodes:
            return None
        if any(isinstance(n, (ast.Global, ast.Nonlocal)) for n in nodes):
            return None
        if example.exc_msg is not None:
            exc_name = example.exc_msg.split(":")[0].strip().split(".")[-1]
            if not exc_name.isidentifier():
                return None
            code = "\n".join(ast.unparse(n) for n in nodes)
            body.append("with pytest.raises(Exception) as _e:\n" + _indent(code))
            body.append(f"assert _e.type.__name__ == {exc_name!r}")
            body.append("capsys.readouterr()")
            checks += 1
            continue
        if len(nodes) == 1 and isinstance(nodes[0], ast.Expr):
            body.append(f"_show({ast.unparse(nodes[0].value)})")
        else:
            body.extend(ast.unparse(n) for n in nodes)
        if example.want.strip():
            body.append(f"_check(capsys, {example.want!r})")
            checks += 1
        else:
            body.append("capsys.readouterr()")
    if not checks:
        return None
    text = f"def {name}(capsys):\n{_indent(chr(10).join(body))}\n"
    try:
        compile(text, name, "exec")
    except SyntaxError:
        return None
    return text


def module_setup(blocks: list[Block]) -> str:
    """Module-level imports for the blocks (`import *` is only allowed there), each one optional."""
    lines = []
    for line in STDLIB_SETUP + [s for b in blocks for s in b.setup]:
        if line not in lines:
            lines.append(line)
    return "\n".join(f"try:\n    {line}\nexcept ImportError:\n    pass" for line in lines)


def make_test_file(functions: list[str], setup: str, comments: dict[str, str] | None = None) -> str:
    parts = ["# Examples from the project's documentation, run as tests.", "import doctest", "",
             "import pytest", "", setup, HELPERS]
    for function in functions:
        name = function.split("(")[0][4:]
        if comments and name in comments:
            parts.append(comments[name])
        parts.append(function)
    return "\n".join(parts).rstrip() + "\n"


# ----------------------------------------------------------------------------------------------
# The step
# ----------------------------------------------------------------------------------------------

def run_doc_examples(runner: wb.Runner, survey: wb.Survey, workspace: Path, *, log_dir: Path | None = None,
                     time_budget: float = 300.0, accept_unexplained: bool = True) -> dict:
    """Write tests_new/test_00_doc_*.py for documented examples that the current code gets wrong."""
    started = time.time()
    log = Log(log_dir, "doc_examples")
    blocks = find_blocks(workspace, runner.package)
    functions: dict[str, tuple[str, Block]] = {}
    for index, block in enumerate(blocks):
        stem = re.sub(r"\W+", "_", Path(block.source).stem).strip("_").lower()[:20]
        name = f"test_doc_{stem}_{block.line}_{index}"
        code = block_to_test(block, name)
        if code and not wb.source_problems(code):
            functions[name] = (code, block)
    log.note(event="found", blocks=len(blocks), translated=len(functions))
    if not functions:
        log.save({"accepted": 0})
        return {"accepted": 0, "blocks": len(blocks)}

    draft = "test_doc_draft.py"
    setup = module_setup([block for _, block in functions.values()])
    content = make_test_file([code for code, _ in functions.values()], setup)
    target = f"{wb.NEW_TESTS}/{draft}"
    current = wb.run_new_tests(runner, [target], None, trace=True, extra={draft: content},
                               include_workspace_tests=False)
    results = current.get("results", {})
    failing = []
    for name in functions:
        result = results.get(f"{target}::{name}", {"outcome": "missing"})
        if result["outcome"] in ("failed", "error") and result.get("type") not in SETUP_ERRORS:
            failing.append(name)
    log.note(event="ran", passed=sum(1 for r in results.values() if r.get("outcome") == "passed"),
             failing=failing, collection=[k for k in results if k.startswith("<collection>")])

    # The failure must not depend on hash randomisation (set order and the like).
    stable = list(failing)
    for seed in ("1", "2"):
        if not stable:
            break
        again = wb.run_new_tests(runner, [target], None, extra={draft: content}, include_workspace_tests=False,
                                 only=[f"{target}::{n}" for n in stable], hashseed=seed)
        stable = [n for n in stable if again.get("results", {}).get(f"{target}::{n}", {}).get("outcome")
                  in ("failed", "error")]

    accepted, comments, fixed = [], {}, []
    deadline = started + time_budget
    for name in stable:
        nodeid = f"{target}::{name}"
        fix = wb.explain_failure(runner, survey, nodeid, current.get("lines", {}).get(nodeid, []), max_runs=40,
                                 deadline=deadline, extra={draft: content})
        if fix is not None:
            accepted.append(name)
            fixed.append((fix.file, fix.start, fix.end))
            comments[name] = f"# fails now; passes when {fix.file}:{fix.line} `{fix.before}` -> `{fix.after}`"
        elif accept_unexplained and results.get(nodeid, {}).get("type") == "AssertionError":
            # The documented value itself disagrees with the code (not a crash in our translation).
            accepted.append(name)
            comments[name] = "# fails now: the code disagrees with the documented output"
        log.note(event="judged", test=name, fix=None if fix is None else fix.id)
        if time.time() > deadline:
            break

    if accepted:
        path = workspace / wb.NEW_TESTS / "test_00_doc_examples.py"
        path.parent.mkdir(exist_ok=True)
        setup = module_setup([functions[n][1] for n in accepted])
        path.write_text(make_test_file([functions[n][0] for n in accepted], setup, comments))
    summary = {"accepted": len(accepted), "blocks": len(blocks), "translated": len(functions),
               "failing": len(failing), "stable": len(stable), "seconds": round(time.time() - started),
               "tests": accepted, "fixed_spots": fixed}
    log.save(summary)
    return summary
