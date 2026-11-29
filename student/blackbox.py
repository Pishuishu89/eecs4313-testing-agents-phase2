"""Step 8: black-box property tests (property-based and model-based testing with Hypothesis).

Some bugs are not one tiny edit at a weak spot, so this step tests documented rules without looking
at code lines. For each public class the model lists, in a fixed line format, how to create an
object, which operations to apply, and rules the documentation says always hold:

    SETUP: obj = cachetools.LRUCache(maxsize=3)
    OP: obj[a] = b
    RULE: len(obj) <= 3

The computer turns every rule into a Hypothesis test that applies random sequences of the operations
(with derandomize=True, so it is reproducible) and checks the rule after each step. A test that
fails on the current code is kept only if one small surviving code change makes it pass while every
existing test still passes; a wrong rule rarely has such a fix.
"""

from __future__ import annotations

import ast
import builtins
import re
import textwrap
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml
from jinja2 import StrictUndefined, Template
from minisweagent.exceptions import LimitsExceeded

import wb_core as wb
from llm import Budget, Log, ask
from surface import INTERESTING_DUNDERS, public_classes

LINE = re.compile(r"^\s*(?:[-*]\s*)?(SETUP|OP|RULE)\s*:\s*(.+?)\s*$")
BROKEN = {"NameError", "SyntaxError", "ImportError", "ModuleNotFoundError", "AttributeError", "TypeError",
          "UnboundLocalError", "collection", "fixture", "IndentationError"}


class Block:
    def __init__(self, setup: str):
        self.setup = setup
        self.ops: list[str] = []
        self.rules: list[str] = []


STEP_NAMES = {"a", "b", "c"}
MAX_OPS = 12
HOLDS = '''def _holds(rule):
    # A rule that cannot be evaluated in this state (for example obj[0] when empty) does not apply.
    try:
        return bool(rule())
    except Exception:
        return True'''


def _names(tree: ast.AST) -> tuple[set[str], set[str]]:
    """(names read, names bound) in a parsed line."""
    read, bound = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            (bound if isinstance(node.ctx, (ast.Store, ast.Del)) else read).add(node.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            bound.update((alias.asname or alias.name).split(".")[0] for alias in node.names)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
    return read, bound


def _unknown(read: set[str], known: set[str]) -> set[str]:
    """Names nothing defines. Capitalised ones may be classes from `from package import *`."""
    return {n for n in read - known if not hasattr(builtins, n) and not n[:1].isupper()}


def parse_blocks(reply: str | None, max_rules: int, package: str = "") -> list[Block]:
    """Blocks of SETUP/OP/RULE lines. Lines that are not valid Python, or that use names nothing
    defines (the model sometimes uses c, d, x as if they were given), are dropped."""
    blocks: list[Block] = []
    known: set[str] = set()
    for raw in (reply or "").splitlines():
        match = LINE.match(raw)
        if not match:
            continue
        kind, text = match.group(1), match.group(2).strip().strip("`")
        try:
            tree = ast.parse(text, mode="eval" if kind == "RULE" else "exec")
        except SyntaxError:
            continue
        # `a in obj == a in list(obj)` is a Python comparison chain, not two membership
        # expressions being compared. Models frequently write it while intending parentheses.
        if kind == "RULE" and any(isinstance(node, ast.Compare) and len(node.ops) > 1
                                  and any(isinstance(op, (ast.In, ast.NotIn)) for op in node.ops)
                                  for node in ast.walk(tree)):
            continue
        read, bound = _names(tree)
        if kind == "SETUP":
            known = bound | STEP_NAMES | {package}
            if not _unknown(read - bound, known):
                blocks.append(Block(text))
            continue
        if not blocks or _unknown(read - bound, known | bound):
            continue
        if kind == "OP" and text not in blocks[-1].ops and len(blocks[-1].ops) < MAX_OPS:
            blocks[-1].ops.append(text)
        elif kind == "RULE" and text not in blocks[-1].rules and len(blocks[-1].rules) < max_rules:
            blocks[-1].rules.append(text)
    return [b for b in blocks if b.ops and b.rules]


def _method_aliases(name: str) -> set[str]:
    """Surface forms an OP might use for a method (including common dunder spellings)."""
    aliases = {name}
    dunders = {
        "__getitem__": ("[",),
        "__setitem__": ("]",),  # paired with [; checked loosely via '[' in OP for set/get
        "__delitem__": ("del ",),
        "__contains__": (" in ",),
        "__len__": ("len(",),
        "__iter__": ("list(", "tuple(", "for "),
    }
    aliases.update(dunders.get(name, ()))
    return aliases


def block_hits_weak_methods(block: Block, weak_methods: list[str], *, minimum: int = 2) -> bool:
    """True when enough OP lines mention a weakly tested method (or its public spelling)."""
    if not weak_methods:
        return True
    hits = 0
    for op in block.ops:
        for method in weak_methods:
            if method.startswith("__"):
                if any(token in op for token in _method_aliases(method) if len(token) > 1):
                    hits += 1
                    break
            elif re.search(rf"\.{re.escape(method)}\s*\(", op):
                hits += 1
                break
    return hits >= min(minimum, max(1, len(weak_methods)))


# ----------------------------------------------------------------------------------------------
# Rules to Hypothesis tests
# ----------------------------------------------------------------------------------------------

def block_tests(block: Block, prefix: str, settings: dict) -> dict[str, str]:
    """name -> test function source, one per rule."""
    max_examples = int(settings.get("max_examples", 100))
    max_steps = int(settings.get("max_steps", 25))
    branches = []
    for index, op in enumerate(block.ops):
        keyword = "if" if index == 0 else "elif"
        branches.append(f"{keyword} op == {index}:\n" + textwrap.indent(op, "    "))
    dispatch = "\n".join(branches)
    tests = {}
    for index, rule in enumerate(block.rules, 1):
        name = f"{prefix}_rule_{index}"
        body = "\n".join([
            "a = b = c = 0",
            block.setup,
            f"assert _holds(lambda: ({rule})), {('rule broken right after setup: ' + rule)!r}",
            "for step, (op, a, b, c) in enumerate(steps):",
            "    try:",
            textwrap.indent(dispatch, "        "),
            "    except (KeyError, IndexError, ValueError):",
            "        pass",
            f"    assert _holds(lambda: ({rule})), f'rule broken after step {{step}}: ' + {rule!r}",
        ])
        tests[name] = (
            f"@settings(derandomize=True, deadline=None, max_examples={max_examples}, database=None,\n"
            f"          report_multiple_bugs=False, suppress_health_check=list(HealthCheck))\n"
            f"@given(st.lists(st.tuples(st.integers(0, {len(block.ops) - 1}), st.integers(0, 7), "
            f"st.integers(0, 7), st.integers(0, 7)), max_size={max_steps}))\n"
            f"def {name}(steps):\n" + textwrap.indent(body, "    ") + "\n")
    return tests


def make_test_file(package: str, cls: str, functions: list[str], comments: dict[str, str] | None = None) -> str:
    parts = [f"# Black-box property tests for {cls}: documented rules checked after random operation sequences.",
             "from hypothesis import HealthCheck, given, settings", "from hypothesis import strategies as st", "",
             f"import {package}", f"try:\n    from {package} import *\nexcept ImportError:\n    pass", "",
             HOLDS]
    for function in functions:
        name = re.search(r"def (\w+)\(", function).group(1)
        if comments and name in comments:
            parts.append(comments[name])
        parts.append(function)
    return "\n\n".join(parts).rstrip() + "\n"


# ----------------------------------------------------------------------------------------------
# The step
# ----------------------------------------------------------------------------------------------

class BlackBox:
    def __init__(self, task, model, runner: wb.Runner, survey: wb.Survey, budget: Budget, *,
                 log_dir: Path | None = None, claimed: set | None = None):
        self.task = task
        self.model = model
        self.runner = runner
        self.survey = survey
        self.budget = budget
        self.workspace = runner.workspace
        self.config = yaml.safe_load((Path(task.student_dir) / "prompts" / "blackbox.yaml").read_text())
        self.settings = self.config.get("settings", {})
        self.log = Log(log_dir, "blackbox")
        self.lock = threading.Lock()
        self.counter = 0
        self.accepted: list[dict] = []
        self.tried: dict[str, list[str]] = {}
        # Spots/lines already explained by docs or protocols: skip them so tokens go to new bugs.
        self.fixed_spots: set = set()
        self.fixed_lines: set = set()
        for item in claimed or ():
            if len(item) == 3:
                file, start, end = item
                self.fixed_spots.add((file, start, end))
                try:
                    text = (self.workspace / file).read_text()
                    self.fixed_lines.add((file, text.count("\n", 0, start) + 1))
                except OSError:
                    pass
            elif len(item) == 2:
                self.fixed_lines.add((item[0], item[1]))
        self.stop = threading.Event()

    def _weak_count(self, cls: str) -> int:
        with wb.SURVEY_LOCK:
            statuses = dict(self.survey.status)
            mutants = dict(self.survey.mutants)
        return sum(1 for mid, st in statuses.items() if st in ("survived", "uncovered")
                   and mid in mutants and mutants[mid]["function"].split(".")[0] == cls)

    def _weak_methods(self, cls: str, limit: int = 8) -> list[str]:
        """Public methods that still have surviving/uncovered mutants (survey hints for the model)."""
        with wb.SURVEY_LOCK:
            statuses = dict(self.survey.status)
            mutants = dict(self.survey.mutants)
        counts: dict[str, int] = {}
        claimed_lines = set(self.fixed_lines)
        for mid, st in statuses.items():
            if st not in ("survived", "uncovered") or mid not in mutants:
                continue
            info = mutants[mid]
            qual = info.get("function") or ""
            owner = qual.split(".")[0]
            if owner != cls:
                continue
            if (info.get("file"), info.get("line")) in claimed_lines:
                continue
            method = qual.split(".")[-1] if "." in qual else qual
            if method.startswith("_") and method not in INTERESTING_DUNDERS:
                continue
            counts[method] = counts.get(method, 0) + 1
        # Prefer under-tested structural methods that protocols may not have finished explaining.
        boost = {"discard", "remove", "index", "irange", "irange_key", "count", "bisect_left",
                 "bisect_right", "popitem", "peekitem", "expire"}
        return [name for name, _ in sorted(
            counts.items(),
            key=lambda item: (-(item[1] + (3 if item[0] in boost else 0)), item[0]),
        )[:limit]]

    def _target_classes(self) -> list[dict]:
        """Prefer classes that still have unclaimed weak methods; fall back to all public classes."""
        classes = [c for c in public_classes(self.workspace, self.runner.package) if c["methods"]]
        classes.sort(key=lambda c: -self._weak_count(c["name"]))
        focused = [c for c in classes if self._weak_methods(c["name"])]
        return focused or classes

    def run(self) -> dict:
        started = time.time()
        classes = self._target_classes()
        self.log.note(event="classes", names=[c["name"] for c in classes])
        parallel = max(1, int(self.settings.get("parallel_prompts", 2)))
        for round_index in range(int(self.settings.get("passes", 2))):
            # Recompute each round so newly claimed lines free budget for other classes.
            classes = self._target_classes()
            if not classes:
                break
            self.log.note(event="pass", round=round_index, names=[c["name"] for c in classes])
            with ThreadPoolExecutor(parallel) as pool:
                futures = [pool.submit(self._safe, c) for c in classes]
                for future in futures:
                    future.result()
            if not self._can_go():
                break
        summary = {"accepted": len(self.accepted), "tokens": self.budget.used(),
                   "seconds": round(time.time() - started), "tests": self.accepted}
        self.log.save(summary)
        return summary

    def _can_go(self) -> bool:
        return not self.stop.is_set() and self.budget.can_query()

    def _safe(self, cls: dict) -> None:
        if not self._can_go():
            return
        try:
            self.process(cls)
        except LimitsExceeded:
            self.stop.set()
        except Exception as error:
            self.log.note(event="class_error", cls=cls["name"], error=repr(error), trace=traceback.format_exc()[-1500:])

    def _messages(self, cls: dict, weak: list[str]) -> list[dict]:
        base = {"project": self.task.project, "summary": self.task.summary, "package": self.runner.package}
        with self.lock:
            previous = list(self.tried.get(cls["name"], []))
        system = Template(self.config["system_template"], undefined=StrictUndefined).render(**base)
        user = Template(self.config["rules_template"], undefined=StrictUndefined).render(
            **base, cls=cls, docs=wb.doc_excerpts(self.workspace, [cls["name"]], limit=1800),
            previous=previous, weak_methods=weak)
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def _filter_blocks(self, blocks: list[Block], weak: list[str]) -> list[Block]:
        if not weak or not self.settings.get("require_weak_ops", True):
            return blocks
        kept = [block for block in blocks if block_hits_weak_methods(block, weak)]
        return kept

    def process(self, cls: dict) -> None:
        weak = self._weak_methods(cls["name"])
        messages = self._messages(cls, weak)
        max_tokens = int(self.settings.get("max_tokens", 3000))
        max_rules = int(self.settings.get("max_rules", 5))
        reply = ask(self.model, self.budget, messages, self.log, f"rules {cls['name']}", max_tokens=max_tokens)
        blocks = self._filter_blocks(parse_blocks(reply, max_rules, self.runner.package), weak)
        if not blocks:
            self.log.note(event="no_rules", cls=cls["name"], weak=weak)
            return
        broken, error = self.check(cls, blocks)
        if broken and self._can_go():
            follow = messages + [{"role": "assistant", "content": reply or ""},
                                 {"role": "user", "content": Template(self.config["repair_template"]).render(
                                     error=error)}]
            reply = ask(self.model, self.budget, follow, self.log, f"repair {cls['name']}", max_tokens=max_tokens)
            blocks = self._filter_blocks(parse_blocks(reply, max_rules, self.runner.package), weak)
            if blocks:
                self.check(cls, blocks)

    def check(self, cls: dict, blocks: list[Block]) -> tuple[bool, str]:
        """Run the tests built from the blocks; keep the explained failures. Returns (all broken?, error)."""
        with self.lock:
            self.counter += 1
            number = self.counter
            self.tried.setdefault(cls["name"], []).extend(r for b in blocks for r in b.rules)
        slug = re.sub(r"\W+", "_", cls["name"]).lower()[:30]
        functions: dict[str, str] = {}
        for index, block in enumerate(blocks, 1):
            functions.update(block_tests(block, f"test_bb_{slug}_{number}_{index}", self.settings))
        package = self.runner.package
        content = make_test_file(package, cls["name"], list(functions.values()))
        problems = wb.source_problems(content)
        if problems:
            self.log.note(event="rejected", cls=cls["name"], problems=problems)
            return False, ""
        draft = f"test_bbdraft_{number}.py"
        target = f"{wb.NEW_TESTS}/{draft}"
        extra = {draft: content}
        now = wb.run_new_tests(self.runner, [target], None, trace=True, extra=extra, include_workspace_tests=False)
        results = now.get("results", {})
        collection = [r for k, r in results.items() if k.startswith("<collection>")]
        if collection or now.get("timeout") or now.get("crash"):
            message = collection[0]["message"] if collection else str(now.get("crash") or "timed out")
            return True, message.strip()[-800:]
        outcomes = {name: results.get(f"{target}::{name}", {"outcome": "missing"}) for name in functions}
        failing = [n for n, r in outcomes.items() if r["outcome"] in ("failed", "error")]
        broken = [n for n in failing if outcomes[n].get("type") in BROKEN]
        self.log.note(event="ran", cls=cls["name"], tests=len(functions), failing=len(failing), broken=len(broken))
        accepted, comments = [], {}
        deadline = time.time() + 180
        for name in failing:
            if name in broken or time.time() > deadline:
                continue
            nodeid = f"{target}::{name}"
            fix = wb.explain_failure(self.runner, self.survey, nodeid, now.get("lines", {}).get(nodeid, []),
                                     max_runs=40, deadline=deadline, extra=extra)
            if fix is None:
                continue
            again = wb.run_new_tests(self.runner, [target], None, extra=extra, include_workspace_tests=False,
                                     only=[nodeid], hashseed="1")
            if again.get("results", {}).get(nodeid, {}).get("outcome") not in ("failed", "error"):
                continue
            key = (fix.file, fix.start, fix.end)
            line_key = (fix.file, fix.line)
            with self.lock:
                if key in self.fixed_spots or line_key in self.fixed_lines:
                    continue
                self.fixed_spots.add(key)
                self.fixed_lines.add(line_key)
            accepted.append(name)
            comments[name] = f"# likely bug: {fix.file}:{fix.line}  `{fix.before}`  ->  `{fix.after}`"
            self.log.note(event="accepted", test=name, fix=fix.id)
        if accepted:
            path = self.workspace / wb.NEW_TESTS / f"test_02_bb_{number:03d}_{slug}.py"
            path.parent.mkdir(exist_ok=True)
            path.write_text(make_test_file(package, cls["name"], [functions[n] for n in accepted], comments))
            with self.lock:
                self.accepted.extend({"file": path.name, "test": n, "fix": comments[n][2:]} for n in accepted)
        all_broken = bool(functions) and len(broken) == len(functions)
        error = ""
        if all_broken:
            first = outcomes[broken[0]]
            error = f"{first.get('type')}: {first.get('message', '')}"[:600]
        return all_broken, error


def run_blackbox(task, model, runner: wb.Runner, survey: wb.Survey, budget: Budget, *,
                 log_dir: Path | None = None, claimed: set | None = None) -> dict:
    """Entry point used by agent.py."""
    return BlackBox(task, model, runner, survey, budget, log_dir=log_dir, claimed=claimed).run()
