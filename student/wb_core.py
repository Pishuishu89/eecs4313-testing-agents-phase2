"""White-box analysis engine: mutation analysis of the project against its own test suite.

Why this exists
---------------
The bugs we have to find are small code changes (a flipped comparison, an off-by-one constant, a
swapped operator...) that the existing test suite does not detect. So a bug sits exactly at a spot
where *a small change to the code does not make any existing test fail*. Mutation analysis finds
those spots for us without spending a single model token:

1. Generate small "variants" of the code (mutants) with the same kinds of edits.
2. Run the existing tests that execute each variant's line (found by per-test line coverage).
3. A variant that no existing test kills is a SURVIVOR: the tests cannot tell the current code and
   the variant apart. Every injected bug shows up as a survivor (its fix is one of our variants),
   together with some harmless (equivalent) survivors.

The white-box phase then asks the model to write documentation-based tests for those spots, and we
judge every test by running it on the current code AND on the variant (differential testing):

- fails on current, passes on the variant -> the documented behaviour disagrees with the current
  code and a one-token fix explains it: a likely real bug. Keep.
- passes on current -> the test agrees with the current code. It cannot reveal a bug here and, if
  the current code is wrong somewhere, it is a false alarm. Drop. (We never assume the current code
  is right.)
- fails on both, or errors -> wrong expectation or broken test. Drop unless some other surviving
  variant explains the failure.

Nothing here calls a model or the network, and nothing reads outside the workspace (we only work on
private copies of it in the temp folder). Standard library plus pytest only.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

NEW_TESTS = "tests_new"
EXISTING_TESTS = "tests"

# ----------------------------------------------------------------------------------------------
# Mutation operators. For each operator we list the alternatives we try. They cover both the
# injection direction and its reverse, because the agent sees the *buggy* code and the variant
# that matters is the fix.
# ----------------------------------------------------------------------------------------------

COMPARE_TEXT = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!=",
                ast.In: "in", ast.NotIn: "not in", ast.Is: "is", ast.IsNot: "is not"}
COMPARE_ALTS = {"<": ["<="], "<=": ["<"], ">": [">="], ">=": [">"],
                "==": ["!="], "!=": ["=="], "in": ["not in"], "not in": ["in"],
                "is": ["is not"], "is not": ["is"]}
BINOP_TEXT = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.FloorDiv: "//", ast.Div: "/", ast.Mod: "%",
              ast.LShift: "<<", ast.RShift: ">>", ast.BitAnd: "&", ast.BitOr: "|", ast.BitXor: "^"}
BINOP_ALTS = {"+": ["-", "*"], "-": ["+"], "*": ["+", "//", "/"], "//": ["*", "/", "%"], "/": ["*", "//"],
              "%": ["//"], "<<": [">>"], ">>": ["<<"], "&": ["|"], "|": ["&"], "^": ["|"]}
# Extra alternatives only used when explaining a failing test (wider net, other kinds of bugs).
BINOP_ALTS_WIDE = {"+": ["-", "*"], "-": ["+", "*"], "*": ["+", "-", "//", "/"], "//": ["*", "/", "%", "-"],
                   "/": ["*", "//"], "%": ["//", "*"], "<<": [">>"], ">>": ["<<"], "&": ["|", "^"],
                   "|": ["&", "^"], "^": ["|", "&"]}
COMPARE_ALTS_WIDE = {"<": ["<=", ">", ">=", "==", "!="], "<=": ["<", ">=", ">", "==", "!="],
                     ">": [">=", "<", "<=", "==", "!="], ">=": [">", "<=", "<", "==", "!="],
                     "==": ["!=", "is"], "!=": ["==", "is not"], "in": ["not in"], "not in": ["in"],
                     "is": ["is not", "=="], "is not": ["is", "!="]}

FORBIDDEN_MODULES = {"inspect", "os", "io", "pathlib", "importlib", "linecache", "dis", "subprocess", "shutil",
                     "glob", "marshal", "ast", "tokenize", "pkgutil", "runpy", "sys", "gc", "ctypes", "mmap"}
FORBIDDEN_NAMES = {"open", "exec", "eval", "compile", "globals", "vars", "__import__", "breakpoint"}
FORBIDDEN_ATTRS = {"__code__", "__file__", "__globals__", "__loader__", "__spec__", "__path__", "modules",
                   "getsource", "getsourcelines", "read_text", "read_bytes", "co_code", "f_code"}

# Failures of these types almost always mean the test itself is broken (wrong API, wrong call).
TEST_ERROR_TYPES = {"AttributeError", "NameError", "ImportError", "ModuleNotFoundError", "SyntaxError",
                    "TypeError", "fixture", "collection", "IndentationError", "UnboundLocalError"}


@dataclass
class Mutant:
    id: str
    file: str          # path relative to the workspace
    line: int
    function: str      # qualified name, e.g. "TTLCache.__getitem__"
    kind: str
    start: int         # character offsets into the file text
    end: int
    original: str
    replacement: str
    before: str = ""   # the source line before / after the change, for humans and the model
    after: str = ""


# ----------------------------------------------------------------------------------------------
# Workspace helpers
# ----------------------------------------------------------------------------------------------

def find_package(workspace: Path, package: str | None = None) -> str:
    """Name of the package folder in the workspace."""
    if package and (workspace / package).is_dir():
        return package
    skip = {EXISTING_TESTS, NEW_TESTS, "docs", "doc", "build", "dist"}
    for child in sorted(workspace.iterdir()):
        if child.is_dir() and child.name not in skip and (child / "__init__.py").exists():
            return child.name
    for child in sorted(workspace.glob("*.py")):
        return child.stem
    raise SystemExit("could not find the package in the workspace")


def package_files(workspace: Path, package: str) -> list[str]:
    root = workspace / package
    if root.is_dir():
        return sorted(str(p.relative_to(workspace)) for p in root.rglob("*.py") if "__pycache__" not in p.parts)
    return [f"{package}.py"]


def fingerprint(workspace: Path, files: list[str]) -> str:
    digest = hashlib.sha1()
    for rel in files:
        digest.update(rel.encode())
        digest.update((workspace / rel).read_bytes())
    tests = workspace / EXISTING_TESTS
    for path in sorted(tests.rglob("*.py")) if tests.is_dir() else []:
        digest.update(str(path.relative_to(workspace)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def cache_dir(workspace: Path) -> Path:
    """Private cache in the temp folder (never inside the workspace, so pytest never collects it)."""
    key = hashlib.sha1(str(workspace.resolve()).encode()).hexdigest()[:12]
    path = Path(tempfile.gettempdir()) / f"wb-{key}"
    path.mkdir(parents=True, exist_ok=True)
    return path


# ----------------------------------------------------------------------------------------------
# Mutant generation
# ----------------------------------------------------------------------------------------------

def _line_starts(text: str) -> list[int]:
    starts = [0]
    for index, char in enumerate(text):
        if char == "\n":
            starts.append(index + 1)
    return starts


class _Source:
    def __init__(self, text: str):
        self.text = text
        self.starts = _line_starts(text)
        self.lines = text.splitlines()

    def offset(self, lineno: int, col_bytes: int) -> int:
        line = self.lines[lineno - 1] if lineno - 1 < len(self.lines) else ""
        col = len(line.encode()[:col_bytes].decode(errors="ignore"))
        return self.starts[lineno - 1] + col

    def start(self, node: ast.AST) -> int:
        return self.offset(node.lineno, node.col_offset)

    def end(self, node: ast.AST) -> int:
        return self.offset(node.end_lineno, node.end_col_offset)

    def line_of(self, offset: int) -> int:
        lo, hi = 0, len(self.starts) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.starts[mid] <= offset:
                lo = mid
            else:
                hi = mid - 1
        return lo + 1


def _find_token(src: _Source, start: int, end: int, token: str) -> tuple[int, int] | None:
    """Locate operator `token` in the text between two operands (only parens/space/comments around)."""
    segment = src.text[start:end]
    cleaned = re.sub(r"#[^\n]*", " ", segment).replace("\\\n", " ").replace("(", " ").replace(")", " ")
    if " ".join(cleaned.split()) != token:
        return None
    words = token.split()
    first = segment.find(words[0])
    if first < 0:
        return None
    if len(words) == 1:
        return start + first, start + first + len(token)
    last = segment.find(words[-1], first + len(words[0]))
    if last < 0 or "\n" in segment[first:last]:
        return None
    return start + first, start + last + len(words[-1])


def _needs_parens(node: ast.AST) -> bool:
    return isinstance(node, (ast.BoolOp, ast.IfExp, ast.Lambda, ast.NamedExpr, ast.Await, ast.Yield))


def _functions(tree: ast.AST) -> list[tuple[int, int, str]]:
    found = []

    def visit(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = f"{prefix}{child.name}"
                if not isinstance(child, ast.ClassDef):
                    found.append((child.lineno, child.end_lineno, name))
                visit(child, name + ".")
            else:
                visit(child, prefix)

    visit(tree, "")
    return found


def _docstring_nodes(tree: ast.AST) -> set[int]:
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                found.add(id(first.value))
    return found


def generate_mutants(workspace: Path, rel: str, wide: bool = False, lines: set[int] | None = None) -> list[Mutant]:
    """Every mutant of one file. `wide` adds operators used only to explain failing tests."""
    text = (workspace / rel).read_text()
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    src = _Source(text)
    functions = _functions(tree)
    docstrings = _docstring_nodes(tree)
    compare_alts = COMPARE_ALTS_WIDE if wide else COMPARE_ALTS
    binop_alts = BINOP_ALTS_WIDE if wide else BINOP_ALTS
    edits: list[tuple[str, int, int, str, str]] = []   # kind, start, end, original, replacement

    def between(left: ast.AST, right: ast.AST, token: str):
        return _find_token(src, src.end(left), src.start(right), token)

    def negate(node: ast.AST):
        start, end = src.start(node), src.end(node)
        original = text[start:end]
        if "\n" in original:
            return
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return  # removing an existing `not` is its own operator
        replacement = f"not ({original})" if _needs_parens(node) else f"not {original}"
        edits.append(("add_not", start, end, original, replacement))

    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            for index, op in enumerate(node.ops):
                token = COMPARE_TEXT.get(type(op))
                left = node.left if index == 0 else node.comparators[index - 1]
                span = token and between(left, node.comparators[index], token)
                if span:
                    for alt in compare_alts[token]:
                        edits.append(("comparison", span[0], span[1], token, alt))
        elif isinstance(node, ast.BinOp) and type(node.op) in BINOP_TEXT:
            token = BINOP_TEXT[type(node.op)]
            span = between(node.left, node.right, token)
            if span:
                for alt in binop_alts.get(token, []):
                    edits.append(("arithmetic", span[0], span[1], token, alt))
        elif isinstance(node, ast.AugAssign) and type(node.op) in BINOP_TEXT:
            token = BINOP_TEXT[type(node.op)] + "="
            span = between(node.target, node.value, token)
            if span:
                for alt in binop_alts.get(token[:-1], []):
                    edits.append(("arithmetic", span[0], span[1], token, alt + "="))
        elif isinstance(node, ast.BoolOp):
            token = "and" if isinstance(node.op, ast.And) else "or"
            alt = "or" if token == "and" else "and"
            for left, right in zip(node.values, node.values[1:]):
                span = between(left, right, token)
                if span:
                    edits.append(("boolean", span[0], span[1], token, alt))
            for value in node.values:
                negate(value)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            start, end = src.start(node), src.start(node.operand)
            if text[start:end].strip() == "not":
                edits.append(("remove_not", start, end, text[start:end], ""))
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and wide:
            start, end = src.start(node), src.start(node.operand)
            if text[start:end].strip() == "-":
                edits.append(("remove_minus", start, end, text[start:end], ""))
        elif isinstance(node, (ast.If, ast.While, ast.IfExp, ast.Assert)):
            negate(node.test)
        elif isinstance(node, ast.Constant) and id(node) not in docstrings:
            start, end = src.start(node), src.end(node)
            literal = text[start:end]
            if type(node.value) is int and literal.isdigit():
                edits.append(("constant", start, end, literal, str(node.value + 1)))
                if node.value > 0:
                    edits.append(("constant", start, end, literal, str(node.value - 1)))
            elif type(node.value) is bool and literal in ("True", "False"):
                edits.append(("constant", start, end, literal, "False" if literal == "True" else "True"))
        elif wide and isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("min", "max"):
            start, end = src.start(node.func), src.end(node.func)
            edits.append(("min_max", start, end, node.func.id, "max" if node.func.id == "min" else "min"))
        if wide and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.For, ast.While, ast.If, ast.With,
                                      ast.Try)):
            # statement deletion: replace a simple statement inside a block with `pass`
            for block in (getattr(node, "body", []), getattr(node, "orelse", [])):
                for stmt in block:
                    if isinstance(stmt, (ast.Expr, ast.Assign, ast.AugAssign, ast.Return)) and \
                            stmt.lineno == stmt.end_lineno and id(getattr(stmt, "value", None)) not in docstrings:
                        start, end = src.start(stmt), src.end(stmt)
                        replacement = "return None" if isinstance(stmt, ast.Return) else "pass"
                        if text[start:end] != replacement:
                            edits.append(("delete_statement", start, end, text[start:end], replacement))

    mutants, seen = [], set()
    for kind, start, end, original, replacement in edits:
        line = src.line_of(start)
        if lines is not None and line not in lines:
            continue
        function = next((name for first, last, name in reversed(functions) if first <= line <= last), "")
        if not function:
            continue  # module- or class-level code runs at import time; leave it alone
        key = (start, end, replacement)
        if key in seen:
            continue
        seen.add(key)
        before = src.lines[line - 1]
        line_start = src.starts[line - 1]
        mutated_text = text[:start] + replacement + text[end:]
        after_line = mutated_text[line_start:].split("\n", 1)[0]
        digest = hashlib.sha1(f"{rel}:{start}:{end}:{replacement}".encode()).hexdigest()[:6]
        stem = Path(rel).stem
        mutants.append(Mutant(f"{stem}:{line}:{digest}", rel, line, function, kind, start, end, original,
                              replacement, before.strip(), after_line.strip()))
    mutants.sort(key=lambda m: (m.file, m.start, m.replacement))
    return mutants


def apply_mutant(text: str, mutant: Mutant) -> str:
    return text[:mutant.start] + mutant.replacement + text[mutant.end:]


# ----------------------------------------------------------------------------------------------
# Running pytest on private copies of the workspace
# ----------------------------------------------------------------------------------------------

PLUGIN = r'''
"""Pytest plugin used by the white-box tools: outcomes, per-test line coverage, timeouts, order."""
import json, os, signal, sys, random
import pytest

_OUT = os.environ.get("WB_OUT", "")
_TRACE = os.environ.get("WB_TRACE", "") == "1"
_ROOT = os.path.realpath(os.environ.get("WB_ROOT", "."))
_PKG = os.path.realpath(os.environ.get("WB_PKG_DIR", "/nonexistent"))
_ONLY = os.environ.get("WB_ONLY", "")
_ORDER = os.environ.get("WB_ORDER", "")
_TIMEOUT = int(os.environ.get("WB_TIMEOUT", "10") or 0)
_results = {}
_lines = {}
_durations = {}
_current = None
_files = {}

def _rel(filename):
    hit = _files.get(filename)
    if hit is None:
        real = os.path.realpath(filename)
        hit = os.path.relpath(real, _ROOT) if (real == _PKG + ".py" or real.startswith(_PKG + os.sep)) else ""
        _files[filename] = hit
    return hit

if _TRACE and hasattr(sys, "monitoring"):
    _mon = sys.monitoring
    _TOOL = 4
    try:
        _mon.use_tool_id(_TOOL, "wb")
    except ValueError:
        _TOOL = 5
        _mon.use_tool_id(_TOOL, "wb")
    def _on_line(code, line):
        rel = _rel(code.co_filename)
        if rel and _current is not None:
            _current.add(rel + ":" + str(line))
        return _mon.DISABLE
    _mon.register_callback(_TOOL, _mon.events.LINE, _on_line)
    _mon.set_events(_TOOL, _mon.events.LINE)
    def _restart():
        _mon.restart_events()
elif _TRACE:
    import threading
    def _local(frame, event, arg):
        if event == "line" and _current is not None:
            _current.add(_rel(frame.f_code.co_filename) + ":" + str(frame.f_lineno))
        return _local
    def _global(frame, event, arg):
        if not _rel(frame.f_code.co_filename):
            return None
        if _current is not None:
            _current.add(_rel(frame.f_code.co_filename) + ":" + str(frame.f_lineno))
        return _local
    sys.settrace(_global)
    threading.settrace(_global)
    def _restart():
        pass

def pytest_collection_modifyitems(session, config, items):
    if _ONLY:
        keep = set(json.loads(open(_ONLY).read()))
        dropped = [i for i in items if i.nodeid not in keep]
        items[:] = [i for i in items if i.nodeid in keep]
        if dropped:
            config.hook.pytest_deselected(items=dropped)
    if _ORDER == "only" and _ONLY:
        rank = {n: i for i, n in enumerate(json.loads(open(_ONLY).read()))}
        items.sort(key=lambda i: rank.get(i.nodeid, 1 << 30))
    elif _ORDER == "reverse":
        items.reverse()
    elif _ORDER.startswith("seed:"):
        random.Random(_ORDER[5:]).shuffle(items)

def _alarm(signum, frame):
    raise TimeoutError("test took too long")

@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    global _current
    if _TRACE:
        _current = set()
        _restart()
    if _TIMEOUT and hasattr(signal, "SIGALRM"):
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(_TIMEOUT)
    import time as _t
    _t0 = _t.perf_counter()
    try:
        yield
    finally:
        if _TIMEOUT and hasattr(signal, "SIGALRM"):
            signal.alarm(0)
        _durations[item.nodeid] = round(_t.perf_counter() - _t0, 4)
        if _TRACE:
            _lines[item.nodeid] = sorted(_current)
            _current = None

@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    entry = _results.setdefault(item.nodeid, {"outcome": "passed", "type": "", "message": ""})
    if report.failed and entry["outcome"] == "passed":
        entry["outcome"] = "failed" if call.when == "call" else "error"
        if call.excinfo is not None:
            entry["type"] = call.excinfo.typename
            entry["message"] = str(call.excinfo.value)[:300]
            if call.excinfo.typename == "AssertionError":
                try:
                    entry["message"] = str(report.longreprtext).strip().splitlines()[-1][:300] if not entry["message"] else entry["message"]
                except Exception:
                    pass
        else:
            entry["type"] = "fixture"
    elif report.skipped and call.when in ("setup", "call") and entry["outcome"] == "passed":
        entry["outcome"] = "skipped"

def pytest_collectreport(report):
    if report.failed:
        _results["<collection>" + report.nodeid] = {"outcome": "error", "type": "collection",
                                                    "message": str(report.longreprtext)[-600:]}

def pytest_sessionfinish(session, exitstatus):
    if _OUT:
        with open(_OUT, "w") as handle:
            json.dump({"results": _results, "lines": _lines, "durations": _durations}, handle)
'''


SERVER = r"""
# Fork server for the white-box tools: pytest is imported once; every job runs in a fresh fork, so the
# code under test is imported anew from disk each time (mutated or not).
import json, os, sys, time, signal
import importlib
import pytest, _pytest.config  # warm imports: pytest, all of its built-in plugins, hypothesis
for _name in _pytest.config.default_plugins:
    try:
        importlib.import_module("_pytest." + _name)
    except Exception:
        pass
try:
    import hypothesis, hypothesis.strategies  # noqa: F401
except Exception:
    pass
for raw in sys.stdin:
    job = json.loads(raw)
    pid = os.fork()
    if pid == 0:
        try:
            os.chdir(job["cwd"])
            os.environ.clear()
            os.environ.update(job["env"])
            sys.path[:0] = [p for p in job["env"].get("PYTHONPATH", "").split(os.pathsep) if p]
            # The warm imports may have pulled in an installed copy of the project under test (hypothesis
            # itself imports sortedcontainers, for example). Forget it so the workspace copy is imported.
            pkg = job["package"]
            for name in [n for n in sys.modules if n == pkg or n.startswith(pkg + ".")]:
                del sys.modules[name]
            importlib.invalidate_caches()
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, 1)
            os.dup2(devnull, 2)
            code = pytest.main(job["args"])
            os._exit(int(code) if isinstance(code, int) else 1)
        except BaseException:
            os._exit(3)
    deadline = time.time() + job["timeout"]
    status = None
    while True:
        done, st = os.waitpid(pid, os.WNOHANG)
        if done:
            status = os.waitstatus_to_exitcode(st)
            break
        if time.time() > deadline:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            status = "timeout"
            break
        time.sleep(0.005)
    sys.stdout.write(json.dumps({"status": status}) + "\n")
    sys.stdout.flush()
"""


class Runner:
    """Runs pytest in private copies of the workspace (one per parallel worker)."""

    def __init__(self, workspace: Path, package: str, workers: int | None = None):
        self.workspace = workspace.resolve()
        self.package = package
        self.cache = cache_dir(self.workspace)
        self.files = package_files(self.workspace, package)
        self.workers = workers or max(1, min(8, os.cpu_count() or 2))
        (self.cache / "wb_plugin.py").write_text(PLUGIN)
        (self.cache / "wb_server.py").write_text(SERVER)
        self._copies: list[Path] = []
        self._free: list[Path] = []
        self._servers: dict[str, subprocess.Popen] = {}
        self.use_server = hasattr(os, "fork") and os.environ.get("WB_NO_FORKSERVER", "") != "1"
        import threading
        self._lock = threading.Lock()

    # -- copies ---------------------------------------------------------------------------------
    def _fresh_copy(self, index: int) -> Path:
        dest = self.cache / "work" / f"w{index}"
        if dest.exists():
            shutil.rmtree(dest)
        ignore = shutil.ignore_patterns("__pycache__", ".pytest_cache", ".hypothesis", "*.pyc")
        shutil.copytree(self.workspace, dest, ignore=ignore, symlinks=True)
        return dest

    def acquire(self) -> Path:
        with self._lock:
            if self._free:
                return self._free.pop()
            index = len(self._copies)
            self._copies.append(None)  # reserve the slot
        copy = self._fresh_copy(index)
        with self._lock:
            self._copies[index] = copy
        return copy

    def release(self, copy: Path) -> None:
        with self._lock:
            self._free.append(copy)

    def close(self) -> None:
        for server in self._servers.values():
            try:
                server.stdin.close()
                server.wait(timeout=5)
            except Exception:
                server.kill()
        self._servers.clear()

    def _server(self, copy: Path) -> subprocess.Popen | None:
        server = self._servers.get(str(copy))
        if server is not None and server.poll() is None:
            return server
        try:
            env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST_")}
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["PYTHONHASHSEED"] = "0"  # forked jobs inherit the server's hash seed
            server = subprocess.Popen([sys.executable, "-u", str(self.cache / "wb_server.py")], cwd=self.cache,
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                      text=True, env=env)
        except OSError:
            return None
        self._servers[str(copy)] = server
        return server

    def sync_new_tests(self, copy: Path) -> None:
        """Make the copy's tests_new/ identical to the workspace's."""
        target = copy / NEW_TESTS
        shutil.rmtree(target, ignore_errors=True)
        source = self.workspace / NEW_TESTS
        if source.is_dir():
            shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            target.mkdir()

    # -- running --------------------------------------------------------------------------------
    def pytest(self, copy: Path, targets: list[str], *, only: list[str] | None = None, trace: bool = False,
               stop_first: bool = False, timeout: int = 110, test_timeout: int = 10, order: str = "",
               hashseed: str = "0") -> dict:
        out = copy / ".wb_out.json"
        out.unlink(missing_ok=True)
        env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST_")}
        env.update({
            "PYTHONHASHSEED": hashseed,
            "PYTHONPATH": os.pathsep.join([str(self.cache), str(copy)]),
            "PYTHONDONTWRITEBYTECODE": "1",
            "WB_OUT": str(out),
            "WB_TRACE": "1" if trace else "",
            "WB_ROOT": str(copy),
            "WB_PKG_DIR": str(copy / self.package),
            "WB_TIMEOUT": str(test_timeout),
            "WB_ORDER": order,
            "HYPOTHESIS_STORAGE_DIRECTORY": str(copy / ".hypothesis"),
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        })
        if only is not None:
            (copy / ".wb_only.json").write_text(json.dumps(only))
            env["WB_ONLY"] = str(copy / ".wb_only.json")
        else:
            env.pop("WB_ONLY", None)
        args = ["-q", "-p", "no:cacheprovider", "-p", "wb_plugin", "--rootdir", str(copy), "-c", os.devnull,
                "-W", "ignore", "--tb=no" if stop_first else "--tb=short"] + (["-x"] if stop_first else []) + targets
        server = self._server(copy) if self.use_server and hashseed == "0" else None
        if server is not None:
            try:
                server.stdin.write(json.dumps({"cwd": str(copy), "env": env, "args": args, "timeout": timeout,
                                                "package": self.package}) + "\n")
                server.stdin.flush()
                reply = json.loads(server.stdout.readline() or "{}")
            except (OSError, ValueError):
                reply = {"status": "crash"}
            if reply.get("status") == "timeout":
                return {"results": {}, "lines": {}, "timeout": True}
            if out.exists():
                return json.loads(out.read_text())
            if reply.get("status") not in ("crash", None):
                return {"results": {}, "lines": {}, "crash": f"pytest exited with {reply.get('status')}"}
            self._servers.pop(str(copy), None)  # fall through to a plain subprocess
        command = [sys.executable, "-m", "pytest"] + args
        try:
            proc = subprocess.run(command, cwd=copy, env=env, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"results": {}, "lines": {}, "timeout": True}
        if not out.exists():
            return {"results": {}, "lines": {}, "crash": (proc.stdout + proc.stderr)[-1500:]}
        data = json.loads(out.read_text())
        data["stdout"] = proc.stdout[-3000:]
        return data

    def with_mutant(self, copy: Path, mutant: Mutant | None):
        """Context manager: apply a mutant to the copy for the duration of a block."""
        runner = self

        class _Ctx:
            def __enter__(self_inner):
                if mutant is not None:
                    path = copy / mutant.file
                    self_inner.original = (runner.workspace / mutant.file).read_text()
                    path.write_text(apply_mutant(self_inner.original, mutant))
                return copy

            def __exit__(self_inner, *exc):
                if mutant is not None:
                    (copy / mutant.file).write_text(self_inner.original)
                return False

        return _Ctx()


# ----------------------------------------------------------------------------------------------
# Survey: coverage of the existing tests and the surviving mutants
# ----------------------------------------------------------------------------------------------

@dataclass
class Survey:
    fingerprint: str = ""
    package: str = ""
    coverage: dict = field(default_factory=dict)        # "file:line" -> [test nodeids]
    test_files: dict = field(default_factory=dict)      # nodeid -> file
    durations: dict = field(default_factory=dict)       # nodeid -> seconds
    status: dict = field(default_factory=dict)          # mutant id -> survived / killed / uncovered
    mutants: dict = field(default_factory=dict)         # mutant id -> Mutant as dict
    baseline_failures: list = field(default_factory=list)
    complete: bool = False

    def mutant(self, mid: str) -> Mutant:
        return Mutant(**self.mutants[mid])


def survey_path(runner: Runner) -> Path:
    return runner.cache / "survey.json"


def load_survey(runner: Runner) -> Survey:
    path = survey_path(runner)
    fp = fingerprint(runner.workspace, runner.files)
    if path.exists():
        try:
            data = json.loads(path.read_text())
            if data.get("fingerprint") == fp:
                return Survey(**data)
        except (ValueError, TypeError):
            pass
    return Survey(fingerprint=fp, package=runner.package)


import threading as _threading

SURVEY_LOCK = _threading.RLock()   # the survey is shared by the background survey and the judge


def save_survey(runner: Runner, survey: Survey) -> None:
    with SURVEY_LOCK:
        text = json.dumps(asdict(survey))
    tmp = survey_path(runner).with_suffix(f".{_threading.get_ident()}.tmp")
    tmp.write_text(text)
    tmp.replace(survey_path(runner))


def set_status(survey: Survey, m: Mutant, status: str) -> None:
    with SURVEY_LOCK:
        survey.mutants.setdefault(m.id, asdict(m))
        survey.status[m.id] = status


def build_coverage(runner: Runner, survey: Survey) -> None:
    copy = runner.acquire()
    try:
        tests_dir = EXISTING_TESTS if (copy / EXISTING_TESTS).is_dir() else "."
        data = runner.pytest(copy, [tests_dir], trace=True, timeout=600, test_timeout=60)
    finally:
        runner.release(copy)
    coverage: dict[str, list[str]] = {}
    for nodeid, lines in data.get("lines", {}).items():
        for key in lines:
            coverage.setdefault(key, []).append(nodeid)
    survey.coverage = coverage
    survey.test_files = {nodeid: nodeid.split("::")[0] for nodeid in data.get("lines", {})}
    survey.durations = data.get("durations", {})
    survey.baseline_failures = sorted(n for n, r in data.get("results", {}).items() if r["outcome"] != "passed")


def is_private(function: str) -> bool:
    return any(part.startswith("_") and not part.startswith("__") for part in function.split("."))


def mutant_priority(m: Mutant) -> tuple:
    """Public API first, and whole functions together, so their groups become ready early."""
    return (is_private(m.function), m.file, m.function, m.line)


def covering_tests(survey: Survey, m: Mutant) -> list[str]:
    """Existing tests that execute the mutant's line, fastest first (most mutants die on the first one)."""
    bad = set(survey.baseline_failures)
    tests = [t for t in survey.coverage.get(f"{m.file}:{m.line}", []) if t not in bad]
    return sorted(tests, key=lambda t: survey.durations.get(t, 1.0))


def prepare_survey(runner: Runner) -> Survey:
    """Coverage of the existing tests, all mutants, and the uncovered ones (no test runs needed)."""
    survey = load_survey(runner)
    if not survey.coverage:
        build_coverage(runner, survey)
    if not survey.mutants:
        for rel in runner.files:
            for m in generate_mutants(runner.workspace, rel):
                survey.mutants[m.id] = asdict(m)
    for mid, data in list(survey.mutants.items()):
        if mid not in survey.status and not covering_tests(survey, Mutant(**data)):
            survey.status[mid] = "uncovered"
    save_survey(runner, survey)
    return survey


def kill_check(runner: Runner, survey: Survey, m: Mutant) -> str:
    """Run the existing tests that cover the mutant's line: 'killed' or 'survived'."""
    tests = covering_tests(survey, m)
    if not tests:
        return "uncovered"
    copy = runner.acquire()
    try:
        with runner.with_mutant(copy, m):
            files = sorted({t.split("::")[0] for t in tests})
            data = runner.pytest(copy, files, only=tests, stop_first=True, timeout=60, test_timeout=3, order="only")
    finally:
        runner.release(copy)
    results = data.get("results", {})
    if data.get("timeout") or not results:
        return "killed"  # hung or crashed on import: certainly detected
    failed = any(r["outcome"] not in ("passed", "skipped") for r in results.values())
    return "killed" if failed else "survived"


def classify(runner: Runner, survey: Survey, time_budget: float = 100.0, verbose: bool = False,
             stop=None) -> Survey:
    """Run the covered mutants against the existing tests within a time budget (resumable)."""
    started = time.time()
    with SURVEY_LOCK:
        todo = [Mutant(**d) for mid, d in survey.mutants.items() if mid not in survey.status]
    todo.sort(key=mutant_priority)

    def work(m: Mutant):
        if time.time() - started > time_budget or (stop is not None and stop.is_set()):
            return m, None
        with SURVEY_LOCK:
            known = survey.status.get(m.id)
        return m, known or kill_check(runner, survey, m)

    done = 0
    with ThreadPoolExecutor(runner.workers) as pool:
        for m, status in pool.map(work, todo):
            if status is not None:
                set_status(survey, m, status)
                done += 1
                if done % 50 == 0:
                    save_survey(runner, survey)
                    if verbose:
                        print(f"  ... {done}/{len(todo)} mutants run", file=sys.stderr, flush=True)
    with SURVEY_LOCK:
        survey.complete = all(mid in survey.status for mid in survey.mutants)
    save_survey(runner, survey)
    return survey


def run_survey(runner: Runner, time_budget: float = 100.0, verbose: bool = False, stop=None) -> Survey:
    """prepare_survey + classify: the whole mutation analysis, resumable across calls."""
    started = time.time()
    survey = prepare_survey(runner)
    return classify(runner, survey, max(1.0, time_budget - (time.time() - started)), verbose, stop)


def survivors(survey: Survey, include_uncovered: bool = True) -> list[Mutant]:
    keep = {"survived", "uncovered"} if include_uncovered else {"survived"}
    with SURVEY_LOCK:
        found = [survey.mutant(mid) for mid, st in survey.status.items() if st in keep]
    found.sort(key=lambda m: (m.file, m.line, m.start, m.replacement))
    return found


def group_by_function(mutants: list[Mutant]) -> dict[tuple[str, str], list[Mutant]]:
    groups: dict[tuple[str, str], list[Mutant]] = {}
    for m in mutants:
        groups.setdefault((m.file, m.function), []).append(m)
    return groups


# ----------------------------------------------------------------------------------------------
# Judging new tests: differential runs on the current code and on variants
# ----------------------------------------------------------------------------------------------

def static_problems(path: Path) -> list[str]:
    """Problems the evaluator would reject the whole file for, found without running it."""
    return source_problems(path.read_text())


def source_problems(text: str) -> list[str]:
    """static_problems for source text."""
    try:
        tree = ast.parse(text)
    except SyntaxError as error:
        return [f"syntax error on line {error.lineno}: {error.msg}"]
    problems = []
    for node in ast.walk(tree):
        names = set()
        if isinstance(node, ast.Import):
            names = {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            names = {(node.module or "").split(".")[0]}
        if names & FORBIDDEN_MODULES:
            problems.append(f"imports {sorted(names & FORBIDDEN_MODULES)[0]} (the evaluator rejects the file)")
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            problems.append(f"uses {node.id} (the evaluator rejects the file)")
        if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRS:
            problems.append(f"uses .{node.attr} (the evaluator rejects the file)")
    return sorted(set(problems))


def is_test_error(result: dict) -> bool:
    return result.get("outcome") == "error" or result.get("type", "") in TEST_ERROR_TYPES


def run_new_tests(runner: Runner, targets: list[str], mutant: Mutant | None = None, *, trace: bool = False,
                  only: list[str] | None = None, order: str = "", extra: dict[str, str] | None = None,
                  include_workspace_tests: bool = True, hashseed: str = "0") -> dict:
    """Run new tests on the current code, or with one mutant applied, in a private copy.

    `extra` maps file names to contents placed in the copy's tests_new/ (drafts never touch the
    real workspace until they are accepted).
    """
    copy = runner.acquire()
    try:
        if include_workspace_tests:
            runner.sync_new_tests(copy)
        else:
            shutil.rmtree(copy / NEW_TESTS, ignore_errors=True)
            (copy / NEW_TESTS).mkdir()
        for name, content in (extra or {}).items():
            (copy / NEW_TESTS / name).write_text(content)
        with runner.with_mutant(copy, mutant):
            return runner.pytest(copy, targets, trace=trace, only=only, timeout=110, test_timeout=10, order=order,
                                 hashseed=hashseed)
    finally:
        runner.release(copy)


def run_script(runner: Runner, script: str, mutant: Mutant | None = None, *, timeout: int = 30,
               hashseed: str = "0") -> dict:
    """Run a plain Python script in a private copy, on the current code or with one mutant applied."""
    copy = runner.acquire()
    path = copy / ".wb_script.py"
    try:
        path.write_text(script)
        env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST_")}
        env.update({"PYTHONPATH": str(copy), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": hashseed})
        with runner.with_mutant(copy, mutant):
            try:
                proc = subprocess.run([sys.executable, str(path)], cwd=copy, env=env, capture_output=True,
                                      text=True, timeout=timeout)
            except subprocess.TimeoutExpired:
                return {"code": "timeout", "out": "", "err": ""}
        return {"code": proc.returncode, "out": proc.stdout, "err": proc.stderr[-2000:]}
    finally:
        path.unlink(missing_ok=True)
        runner.release(copy)


def survives_existing(runner: Runner, survey: Survey, m: Mutant) -> bool:
    """Does the existing suite still pass with this mutant? (cached in the survey)"""
    with SURVEY_LOCK:
        known = survey.status.get(m.id)
    if known is None:
        known = kill_check(runner, survey, m)
        set_status(survey, m, known)
    return known in ("survived", "uncovered")


def explain_failure(runner: Runner, survey: Survey, nodeid: str, executed: list[str], *, max_runs: int = 60,
                    prefer: list[Mutant] | None = None, deadline: float | None = None,
                    extra: dict[str, str] | None = None) -> Mutant | None:
    """Find one small code change that makes a failing test pass while every existing test still passes."""
    lines_by_file: dict[str, set[int]] = {}
    for key in executed:
        rel, _, line = key.rpartition(":")
        lines_by_file.setdefault(rel, set()).add(int(line))
    candidates: list[Mutant] = list(prefer or [])
    known = {m.id for m in candidates}
    # survey survivors on executed lines first (already known to keep the old tests passing) ...
    with SURVEY_LOCK:
        statuses = list(survey.status.items())
    for mid, st in statuses:
        if st in ("survived", "uncovered") and mid not in known:
            m = survey.mutant(mid)
            if m.line in lines_by_file.get(m.file, ()):
                candidates.append(m)
                known.add(mid)
    # ... then the wider operator set on the executed lines.
    for rel, lines in lines_by_file.items():
        for m in generate_mutants(runner.workspace, rel, wide=True, lines=lines):
            if m.id not in known and survey.status.get(m.id) != "killed":
                candidates.append(m)
                known.add(m.id)
    runs = 0
    target = nodeid.split("::")[0]
    for m in candidates:
        if runs >= max_runs or (deadline and time.time() > deadline):
            break
        runs += 1
        data = run_new_tests(runner, [target], m, only=[nodeid], extra=extra, include_workspace_tests=extra is None)
        result = data.get("results", {}).get(nodeid)
        if result and result["outcome"] == "passed" and survives_existing(runner, survey, m):
            return m
    return None


# ----------------------------------------------------------------------------------------------
# Context for the model: source slices with line numbers, and documentation mining
# ----------------------------------------------------------------------------------------------

def function_source(workspace: Path, rel: str, qualname: str, mark: set[int] | None = None,
                    max_lines: int = 80) -> str:
    """The function's source with line numbers; marked lines get a '>>' gutter."""
    text = (workspace / rel).read_text()
    lines = text.splitlines()
    tree = ast.parse(text)
    span = next(((a, b) for a, b, name in _functions(tree) if name == qualname), None)
    if not span:
        return ""
    first, last = span
    node = next(n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                and n.lineno == first)
    if node.decorator_list:
        first = min(d.lineno for d in node.decorator_list)
    chosen = list(range(first, last + 1))
    if len(chosen) > max_lines and mark:
        keep = set(range(first, first + 12))
        for line in mark:
            keep.update(range(line - 8, line + 9))
        chosen = [n for n in chosen if n in keep]
    out, previous = [], None
    for number in chosen:
        if previous is not None and number != previous + 1:
            out.append("     ...")
        gutter = ">>" if mark and number in mark else "  "
        out.append(f"{gutter}{number:5d}  {lines[number - 1]}")
        previous = number
    return "\n".join(out)


def class_header(workspace: Path, rel: str, qualname: str, max_lines: int = 25) -> str:
    """Class line, class docstring and __init__ signature for a method, so the model knows how to build it."""
    if "." not in qualname:
        return ""
    class_name = qualname.split(".")[0]
    text = (workspace / rel).read_text()
    tree = ast.parse(text)
    node = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name), None)
    if node is None:
        return ""
    lines = text.splitlines()
    parts = [lines[node.lineno - 1]]
    doc = ast.get_docstring(node)
    if doc:
        parts.append(textwrap.indent('"""' + "\n".join(doc.splitlines()[:max_lines]) + '"""', "    "))
    init = next((n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
    if init is not None:
        parts.append(lines[init.lineno - 1])
    return "\n".join(parts)


def docs_text(workspace: Path) -> str:
    chunks = []
    for name in ("README.rst", "README.md", "README.txt", "README"):
        if (workspace / name).exists():
            chunks.append((workspace / name).read_text(errors="ignore"))
    docs = workspace / "docs"
    if docs.is_dir():
        for path in sorted(docs.rglob("*")):
            if path.suffix in (".rst", ".md", ".txt") and path.is_file():
                chunks.append(path.read_text(errors="ignore"))
    return "\n\n".join(chunks)


def doc_excerpts(workspace: Path, names: list[str], limit: int = 2200) -> str:
    """Documentation paragraphs that mention any of the names (specification mining from the docs)."""
    text = docs_text(workspace)
    paragraphs = re.split(r"\n\s*\n", text)
    scored = []
    for index, para in enumerate(paragraphs):
        score = sum(para.count(n) for n in names if n)
        if score:
            scored.append((score, index, para.strip()))
    scored.sort(key=lambda s: (-s[0], s[1]))
    picked, used = [], 0
    for _, index, para in scored:
        para = para[:900]
        if used + len(para) > limit:
            continue
        picked.append((index, para))
        used += len(para)
    picked.sort()
    return "\n\n".join(p for _, p in picked)


def describe_mutant(m: Mutant, number: int | None = None) -> str:
    head = f"V{number}" if number is not None else m.id
    return f"{head} (line {m.line}): `{m.before}`  ->  `{m.after}`"


def new_test_nodeids(path: Path) -> list[str]:
    """Top-level test functions in a test file (we ask the model for plain functions)."""
    try:
        tree = ast.parse(path.read_text())
    except SyntaxError:
        return []
    rel = f"{NEW_TESTS}/{path.name}"
    return [f"{rel}::{n.name}" for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test")]


def keep_only_tests(source: str, keep: set[str]) -> str:
    """Remove the top-level test functions whose names are not in `keep`; helpers stay."""
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    drop = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test") \
                and node.name not in keep:
            first = min([node.lineno] + [d.lineno for d in node.decorator_list])
            drop.append((first, node.end_lineno))
    for first, last in sorted(drop, reverse=True):
        del lines[first - 1:last]
    return re.sub(r"\n{3,}", "\n\n\n", "".join(lines)).rstrip() + "\n"
