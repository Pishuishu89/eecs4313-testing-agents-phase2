"""Steps 3 to 7: white-box tests built from the model's blind choices (mutation + differential testing).

For each unit (method or function) with weak spots:

3. The model writes a short "try it out" script that uses the public API and prints results. It
   has no assertions, so there are no expected values for the model to get wrong.
4. The computer runs the script on the current code and on every surviving variant of each weak
   line. A spot where all versions print the same thing is dropped without spending more tokens.
5. For a spot where the outputs differ, the model sees the code with that line hidden, the options
   for the line and what each one printed, and picks the one the documentation describes. It is
   not told which option is the code that exists today.
6. If it picks something other than today's code, the question is asked again with the options
   in another order. Only a repeated choice counts.
7. The computer turns the chosen output into assertions and keeps the test only if it fails on the
   current code (twice, with different hash seeds) and passes with the chosen one-line change,
   and every existing test still passes with that change.
"""

from __future__ import annotations

import ast
import random
import re
import textwrap
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import yaml
from jinja2 import StrictUndefined, Template
from minisweagent.exceptions import LimitsExceeded

import wb_core as wb
from llm import Budget, Log, ask, extract_answer, extract_evidence, extract_file, quote_found
from spots import Spot, build_units, hide_lines, unit_status

SCRIPT_ERRORS = {"NameError", "ImportError", "ModuleNotFoundError", "SyntaxError", "IndentationError",
                 "AttributeError", "TypeError", "UnboundLocalError"}
ADDRESS = re.compile(r"0x[0-9a-fA-F]+")
RUN_FOOTER = '''

try:
    _scenario()
except Exception as _error:
    print("EXCEPTION:", type(_error).__name__)
    import traceback
    traceback.print_exc()
'''
TEST_HELPERS = '''

def _norm(line):
    return re.sub(r"0x[0-9a-fA-F]+", "0x?", line.rstrip())


def _lines(capsys):
    try:
        _scenario()
    except Exception as _error:
        print("EXCEPTION:", type(_error).__name__)
    return [_norm(line) for line in capsys.readouterr().out.splitlines()]


def _line(lines, label, occurrence):
    found = [line for line in lines if line.startswith(label)]
    return found[occurrence] if occurrence < len(found) else ""
'''


def norm(line: str) -> str:
    return ADDRESS.sub("0x?", line.rstrip())


TOKEN = re.compile(r"\w+|[^\w\s]")


def _label(now: str, want: str) -> str:
    """The fixed text a printed line starts with (up to its first colon), if it comes before the change."""
    same = 0
    while same < min(len(now), len(want)) and now[same] == want[same]:
        same += 1
    colon = now.find(":")
    if 0 < colon < 60 and colon < same:
        return now[:colon + 1]
    return ""


def _fragments(now: str, want: str) -> list[tuple[str, str]]:
    """Short pieces that differ, with two tokens of context before: ("want", text) must appear in the
    line and ("now", text) must not."""
    import difflib
    a, b = list(TOKEN.finditer(now)), list(TOKEN.finditer(want))
    matcher = difflib.SequenceMatcher(None, [t.group() for t in a], [t.group() for t in b], autojunk=False)
    found = []
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op == "equal":
            continue
        tokens, start, end, kind, line = (b, j1, j2, "want", want) if j2 > j1 else (a, i1, i2, "now", now)
        first = max(0, start - 2)
        last = end + 1 if end < len(tokens) and not tokens[end].group()[0].isalnum() else end
        found.append((kind, line[tokens[first].start():tokens[last - 1].end()]))
    return found


class Script:
    """A try-it-out script: module-level imports, and a body that runs inside `_scenario()`."""

    def __init__(self, imports: list[str], body: str, text: str):
        self.imports = imports
        self.body = body
        self.text = text

    @classmethod
    def parse(cls, text: str | None) -> "Script | None":
        if not text:
            return None
        try:
            tree = ast.parse(text)
        except SyntaxError:
            return None
        imports, body = [], []

        def take(nodes):
            for node in nodes:
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    imports.append(ast.unparse(node))
                elif isinstance(node, ast.If) and "__name__" in ast.unparse(node.test):
                    take(node.body)
                elif isinstance(node, (ast.Global, ast.Nonlocal)):
                    raise ValueError("global")
                else:
                    body.append(ast.unparse(node))

        try:
            take(tree.body)
        except ValueError:
            return None
        if not body:
            return None
        return cls(imports, "\n".join(body), text)

    def module_code(self) -> str:
        return "\n".join(self.imports) + "\n\n\ndef _scenario():\n" + textwrap.indent(self.body, "    ") + "\n"

    def runnable(self) -> str:
        return self.module_code() + RUN_FOOTER


@dataclass
class Run:
    lines: list[str]
    error: str = ""          # traceback tail when the script failed

    @property
    def failed_early(self) -> bool:
        last = self.lines[-1] if self.lines else ""
        return (last.startswith("EXCEPTION:") and last.split(":", 1)[1].strip() in SCRIPT_ERRORS) or \
            last.startswith("CRASH:")


@dataclass
class Option:
    letter: str
    code: str
    lines: list[str]
    mutants: list[wb.Mutant] = field(default_factory=list)   # empty for today's code

    @property
    def is_current(self) -> bool:
        return not self.mutants


@dataclass
class Candidate:
    name: str
    spot: Spot
    mutant: wb.Mutant
    asserts: list[str]


class Scenarios:
    def __init__(self, task, model, runner: wb.Runner, survey: wb.Survey, budget: Budget, *,
                 log_dir: Path | None = None, claimed: set | None = None):
        self.task = task
        self.model = model
        self.runner = runner
        self.survey = survey
        self.budget = budget
        self.workspace = runner.workspace
        config = yaml.safe_load((Path(task.student_dir) / "prompts" / "scenario.yaml").read_text())
        self.config = config
        self.settings = config.get("settings", {})
        self.log = Log(log_dir, "scenarios")
        self.claimed: set = set(claimed or ())
        self.lock = threading.Lock()
        self.unreached: list[tuple[tuple[str, str], list[Spot]]] = []
        self.accepted: list[dict] = []
        self.counter = 0
        self.stop = threading.Event()

    # -- main loop --------------------------------------------------------------------------------
    def run(self, survey_done: Callable[[], bool]) -> dict:
        started = time.time()
        units = build_units(self.runner, self.survey)
        pending = sorted(units, key=lambda k: (wb.is_private(k[1]), k[0], min(s.line for s in units[k])))
        parallel = max(1, int(self.settings.get("parallel_prompts", 4)))
        max_spots = int(self.settings.get("max_spots_per_prompt", 6))
        with ThreadPoolExecutor(parallel) as pool:
            futures = []

            def submit(key, chunk, previous):
                while sum(not f.done() for f in futures) >= parallel:
                    time.sleep(0.2)
                futures.append(pool.submit(self._safe_process, key, chunk, previous))

            while pending and self._can_go():
                picked = None
                for key in pending:
                    ready, weak = unit_status(self.survey, units[key])
                    if ready or survey_done():
                        picked = (key, weak)
                        break
                if picked is None:
                    time.sleep(1.0)
                    continue
                key, weak = picked
                pending.remove(key)
                with self.lock:
                    weak = [s for s in weak if s.key not in self.claimed]
                for index in range(0, len(weak), max_spots):
                    if self._can_go():
                        submit(key, weak[index:index + max_spots], False)
            for future in futures:
                future.result()
            if self.settings.get("second_round", True):
                with self.lock:
                    again = list(self.unreached)
                futures = []
                for key, chunk in again:
                    if not self._can_go():
                        break
                    with self.lock:
                        chunk = [s for s in chunk if s.key not in self.claimed]
                    if chunk:
                        submit(key, chunk, True)
                for future in futures:
                    future.result()
        summary = {"accepted": len(self.accepted), "tokens": self.budget.used(),
                   "seconds": round(time.time() - started), "tests": self.accepted}
        self.log.save(summary)
        return summary

    def _can_go(self) -> bool:
        return not self.stop.is_set() and self.budget.can_query()

    def _safe_process(self, key, spots: list[Spot], previous: bool) -> None:
        try:
            self.process(key, spots, previous)
        except LimitsExceeded:
            self.stop.set()
        except Exception as error:  # one unit must never stop the step
            self.log.note(event="unit_error", unit=key[1], error=repr(error), trace=traceback.format_exc()[-1500:])

    # -- one unit -----------------------------------------------------------------------------------
    def _messages(self, template: str, **variables) -> list[dict]:
        base = {"project": self.task.project, "summary": self.task.summary, "package": self.runner.package}
        system = Template(self.config["system_template"], undefined=StrictUndefined).render(**base)
        user = Template(self.config[template], undefined=StrictUndefined).render(**base, **variables)
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def _docs(self, unit: str) -> str:
        names = [n for n in unit.split(".") if n and not n.startswith("__")]
        return wb.doc_excerpts(self.workspace, names, limit=1500)

    def process(self, key, spots: list[Spot], previous: bool) -> None:
        rel, unit = key
        source = wb.function_source(self.workspace, rel, unit, mark={s.line for s in spots}, max_lines=80)
        view = {"name": unit, "file": rel, "source": source, "header": wb.class_header(self.workspace, rel, unit)}
        spot_view = [{"line": s.line, "current": s.current_text,
                      "alternatives": sorted({m.after for m in s.mutants if m.after != s.current_text})}
                     for s in spots]
        messages = self._messages("script_template", units=[view], spots=spot_view, docs=self._docs(unit),
                                  previous=previous)
        reply = ask(self.model, self.budget, messages, self.log, f"script {unit}",
                    max_tokens=int(self.settings.get("script_max_tokens", 4000)))
        script = Script.parse(extract_file(reply))
        if script is None or wb.source_problems(script.module_code()):
            self.log.note(event="no_script", unit=unit)
            return
        outcome = self._explore(script, spots)
        if outcome is None or (not outcome[1] and outcome[0][0].failed_early):
            error = outcome[0][0].error if outcome else "the output changed between two runs (not deterministic)"
            follow = messages + [{"role": "assistant", "content": f"```python\n{script.text}```"},
                                 {"role": "user", "content": Template(self.config["repair_template"]).render(
                                     error=error[-1500:] or "\n".join(outcome[0][0].lines[-5:]))}]
            reply = ask(self.model, self.budget, follow, self.log, f"repair {unit}",
                        max_tokens=int(self.settings.get("script_max_tokens", 4000)))
            fixed = Script.parse(extract_file(reply))
            if fixed is None or wb.source_problems(fixed.module_code()):
                return
            script, outcome = fixed, self._explore(fixed, spots)
            if outcome is None:
                return
        (current, mask), differing = outcome
        reached = {s.key for s, _ in differing}
        unreached = [s for s in spots if s.key not in reached]
        self.log.note(event="explored", unit=unit, spots=len(spots), differing=len(differing),
                      lines=len(current.lines))
        if unreached and not previous:
            with self.lock:
                self.unreached.append((key, unreached))
        candidates = []
        for spot, options in differing:
            if not self._can_go():
                break
            with self.lock:
                if spot.key in self.claimed:
                    continue
            chosen = self._judge(key, spot, script, options)
            if chosen is None:
                continue
            asserts = self._asserts(current, mask, chosen)
            if asserts:
                with self.lock:
                    self.counter += 1
                    number = self.counter
                slug = re.sub(r"\W+", "_", unit).strip("_").lower()[:30]
                candidates.append(Candidate(f"test_wb_{slug}_{spot.line}_{number}", spot, chosen.mutants[0], asserts))
        if candidates:
            self._verify_and_write(key, script, candidates)

    # -- running the script ---------------------------------------------------------------------------
    def _run(self, script: Script, mutant: wb.Mutant | None, seed: str = "0") -> Run:
        result = wb.run_script(self.runner, script.runnable(), mutant, timeout=30, hashseed=seed)
        lines = [norm(line) for line in result["out"].splitlines()]
        error = result["err"]
        if result["code"] == "timeout":
            lines.append("CRASH: timeout")
        elif result["code"] != 0:
            last = [l for l in error.strip().splitlines() if l.strip()]
            lines.append("CRASH: " + (last[-1].split(":")[0] if last else "error"))
        return Run(lines, error)

    def _explore(self, script: Script, spots: list[Spot]):
        """((current run, masked line indexes), [(spot, options)]) or None if not deterministic."""
        first = self._run(script, None, "0")
        second = self._run(script, None, "1")
        if len(first.lines) != len(second.lines):
            return None
        mask = {i for i, (a, b) in enumerate(zip(first.lines, second.lines)) if a != b}

        def key_of(lines):
            if len(lines) == len(first.lines):
                return tuple("?" if i in mask else line for i, line in enumerate(lines))
            return tuple(lines)

        current_key = key_of(first.lines)
        differing = []
        for spot in spots:
            groups: dict[tuple, list] = {}
            for m in spot.mutants:
                run = self._run(script, m)
                k = key_of(run.lines)
                if k != current_key:
                    groups.setdefault(k, [run.lines, []])[1].append(m)
            if groups:
                options = [Option("", spot.current_text, first.lines)]
                for lines, mutants in groups.values():
                    code = " / ".join(dict.fromkeys(m.after for m in mutants))
                    options.append(Option("", code, lines, mutants))
                differing.append((spot, options))
        return (first, mask), differing

    # -- the blind question -----------------------------------------------------------------------------
    def _show(self, option: Option, others: list[Option]) -> str:
        limit = int(self.settings.get("max_output_lines", 30))
        other_sets = [set(o.lines) for o in others]
        shown = []
        for line in option.lines:
            marked = any(line not in s for s in other_sets)
            shown.append((line[:160] + ("   <--" if marked else ""), marked))
        if len(shown) > limit:
            keep = [s for s in shown[:5]] + [s for s in shown[5:] if s[1]]
            shown = keep[:limit] + [("...", False)]
        return "\n".join(text for text, _ in shown) or "(nothing printed)"

    def _corpus(self, key) -> str:
        """The text an answer's evidence must come from: doc excerpts, class and function docstrings,
        and comments in the function."""
        rel, unit = key
        parts = [self._docs(unit)]
        try:
            text = (self.workspace / rel).read_text()
            tree = ast.parse(text)
        except (OSError, SyntaxError):
            return "\n".join(parts)
        cls = unit.split(".")[0] if "." in unit else ""
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == cls:
                parts.append(ast.get_docstring(node) or "")
        span = next(((a, b) for a, b, name in wb._functions(tree) if name == unit), None)
        if span:
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.lineno == span[0]:
                    parts.append(ast.get_docstring(node) or "")
            lines = text.splitlines()[span[0] - 1:span[1]]
            parts += [line.split("#", 1)[1] for line in lines if "#" in line]
        return "\n".join(parts)

    def _ask_choice(self, key, spot: Spot, script: Script, options: list[Option], seed: str) -> Option | None:
        rng = random.Random(f"{spot.file}:{spot.start}:{seed}")
        order = list(options)
        rng.shuffle(order)
        for index, option in enumerate(order):
            option.letter = "ABCDEFGH"[index]
        rel, unit = key
        source = wb.function_source(self.workspace, rel, unit, mark={spot.line}, max_lines=80)
        source = hide_lines(source, {spot.line: "hidden line"})
        view = [{"letter": o.letter, "code": o.code,
                 "output": self._show(o, [x for x in order if x is not o])} for o in order]
        messages = self._messages("judge_template", header=wb.class_header(self.workspace, rel, unit),
                                  source=source, docs=self._docs(unit), script=script.text.strip(), options=view)
        reply = ask(self.model, self.budget, messages, self.log, f"judge {unit}:{spot.line}:{seed}",
                    max_tokens=int(self.settings.get("judge_max_tokens", 3000)))
        answer = extract_answer(reply)
        picked = next((o for o in order if o.letter == answer), None)
        if picked is not None and not picked.is_current and self.settings.get("require_evidence", True):
            evidence = extract_evidence(reply)
            if not quote_found(evidence, self._corpus(key)):
                self.log.note(event="no_evidence", unit=unit, line=spot.line, evidence=evidence[:200])
                return None
        return picked

    def _judge(self, key, spot: Spot, script: Script, options: list[Option]) -> Option | None:
        first = self._ask_choice(key, spot, script, options, "1")
        self.log.note(event="choice", unit=key[1], line=spot.line, options=len(options),
                      picked=None if first is None else ("current" if first.is_current else first.code))
        if first is None or first.is_current:
            return None
        if not self.settings.get("confirm", True):
            return first
        second = self._ask_choice(key, spot, script, options, "2")
        agreed = second is not None and second.lines == first.lines
        self.log.note(event="confirm", unit=key[1], line=spot.line, agreed=agreed)
        if not agreed:
            return None
        if self.settings.get("final_pairwise", True) and len(options) > 2:
            current = next(o for o in options if o.is_current)
            third = self._ask_choice(key, spot, script, [current, first], "3")
            agreed = third is not None and third.lines == first.lines
            self.log.note(event="pairwise", unit=key[1], line=spot.line, agreed=agreed)
        return first if agreed else None

    # -- the test ---------------------------------------------------------------------------------------
    @staticmethod
    def _asserts(current: Run, mask: set[int], chosen: Option) -> list[str]:
        """Assertions on only the parts of lines that differ.

        The workspace has many bugs at once and the grader checks each one alone, so a whole printed
        line would also pin down the values other bugs produce on it.
        """
        if len(chosen.lines) != len(current.lines):
            expected = [l for l in dict.fromkeys(chosen.lines) if l.startswith("EXCEPTION:") and l not in current.lines]
            gone = [l for l in dict.fromkeys(current.lines) if l.startswith("EXCEPTION:") and l not in chosen.lines]
            return ([f"assert {l!r} in lines" for l in expected] + [f"assert {l!r} not in lines" for l in gone])[:5]
        asserts = []
        for index, (now, want) in enumerate(zip(current.lines, chosen.lines)):
            if index in mask or now == want:
                continue
            label = _label(now, want)
            if not label:
                continue
            occurrence = sum(1 for line in current.lines[:index] if line.startswith(label))
            target = f"_line(lines, {label!r}, {occurrence})"
            for kind, fragment in _fragments(now, want):
                check = f"assert {fragment!r} {'in' if kind == 'want' else 'not in'} {target}"
                if check not in asserts:
                    asserts.append(check)
            if len(asserts) >= 5:
                break
        return asserts[:5]

    def _test_file(self, unit: str, script: Script, candidates: list[Candidate]) -> str:
        parts = [f"# White-box tests for {unit}: a scenario script whose documented output was chosen blind",
                 "# by the model among the outputs of small variants of a weak line.", "import re",
                 script.module_code().rstrip(), TEST_HELPERS]
        for c in candidates:
            m = c.mutant
            body = "\n".join(["lines = _lines(capsys)"] + c.asserts)
            parts.append(f"\ndef {c.name}(capsys):\n    # likely bug: {m.file}:{m.line}  `{m.before}`  ->  `{m.after}`\n"
                         + textwrap.indent(body, "    ") + "\n")
        return "\n".join(parts).rstrip() + "\n"

    def _verify_and_write(self, key, script: Script, candidates: list[Candidate]) -> None:
        rel, unit = key
        content = self._test_file(unit, script, candidates)
        if wb.source_problems(content):
            return
        with self.lock:
            self.counter += 1
            draft = f"test_wbdraft_{self.counter}.py"
        target = f"{wb.NEW_TESTS}/{draft}"
        extra = {draft: content}
        now = wb.run_new_tests(self.runner, [target], None, extra=extra, include_workspace_tests=False)
        keep = []
        for c in candidates:
            nodeid = f"{target}::{c.name}"
            reason = ""
            if now.get("results", {}).get(nodeid, {}).get("outcome") not in ("failed", "error"):
                reason = "passes-now"
            else:
                fixed = wb.run_new_tests(self.runner, [target], c.mutant, extra=extra, include_workspace_tests=False,
                                         only=[nodeid])
                again = wb.run_new_tests(self.runner, [target], None, extra=extra, include_workspace_tests=False,
                                         only=[nodeid], hashseed="1")
                if fixed.get("results", {}).get(nodeid, {}).get("outcome") != "passed":
                    reason = "fails-with-fix"
                elif again.get("results", {}).get(nodeid, {}).get("outcome") not in ("failed", "error"):
                    reason = "flaky"
                elif not wb.survives_existing(self.runner, self.survey, c.mutant):
                    reason = "fix-breaks-existing-tests"
            self.log.note(event="verified", test=c.name, ok=not reason, reason=reason)
            if not reason:
                with self.lock:
                    if c.spot.key in self.claimed:
                        continue
                    self.claimed.add(c.spot.key)
                keep.append(c)
        if not keep:
            return
        with self.lock:
            self.counter += 1
            number = self.counter
        slug = re.sub(r"\W+", "_", unit).strip("_").lower()[:30]
        path = self.workspace / wb.NEW_TESTS / f"test_01_wb_{number:03d}_{slug}.py"
        path.parent.mkdir(exist_ok=True)
        path.write_text(self._test_file(unit, script, keep))
        with self.lock:
            for c in keep:
                m = c.mutant
                self.accepted.append({"file": path.name, "test": c.name, "line": f"{m.file}:{m.line}",
                                      "fix": f"{m.before} -> {m.after}"})


def run_scenarios(task, model, runner: wb.Runner, survey: wb.Survey, budget: Budget, survey_done: Callable[[], bool],
                  *, log_dir: Path | None = None, claimed: set | None = None) -> dict:
    """Entry point used by agent.py."""
    return Scenarios(task, model, runner, survey, budget, log_dir=log_dir, claimed=claimed).run(survey_done)
