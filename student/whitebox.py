"""White-box phase: mutation-guided, differential test generation.

Pipeline for one project (all deterministic except the model's test writing):

1. Survey (wb_core): line coverage of the existing tests, then every small one-token variant of the
   code is run against the tests that cover it. Variants nobody kills are the project's *weak spots*.
   This runs in a background thread while the model works; no tokens are spent on it.
2. Prompting: the weak spots of one or a few functions are shown to the model BLIND. The real line
   is replaced by a placeholder and all versions are listed as options A/B/C in random order. The
   model chooses the documented behaviour and labels its test with that choice (test_s<k><letter>_).
3. Judging (differential testing): every test runs on the current code and on its chosen option.
   It is accepted only if it FAILS on the current code and PASSES once that single line is changed
   to the chosen option, while every existing test still passes with that change (survivor). So
   each accepted test is a bug report with a concrete one-line fix attached. Tests that agree
   with the current code are never kept: we do not assume the current code is right.
4. Repair: one follow-up turn with precise feedback for tests that crashed, did not separate the
   options, or failed under every option.
5. Stability: accepted tests are re-run in other orders, on the current code and with their fix.

Accepted tests are written to tests_new/test_00_wb_*.py, so they are collected before the other
phases' tests (only the first 300 tests count).
"""

from __future__ import annotations

import json
import random
import re
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml
from jinja2 import StrictUndefined, Template

import wb_core as wb

try:
    from minisweagent.exceptions import FormatError, LimitsExceeded
except Exception:  # pragma: no cover - only without mini-swe-agent
    class FormatError(Exception):
        pass

    class LimitsExceeded(Exception):
        pass

LABEL = re.compile(r"^test_s(\d+)([A-Z])(?:_|$)")
HEREDOC = re.compile(r"cat\s*>+\s*([^\s<]+)\s*<<-?\s*['\"]?(\w+)['\"]?[ \t]*\n(.*?)\n\2[ \t]*(?:\n|$)", re.S)
FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)
KIND_ORDER = {"constant": 0, "comparison": 1, "arithmetic": 2, "boolean": 3, "remove_not": 4, "add_not": 5}


# ----------------------------------------------------------------------------------------------
# Units of work: a method (Class.method) or a top-level function, with its weak spots
# ----------------------------------------------------------------------------------------------

def unit_of(function: str, file_text_classes: set[str]) -> str:
    parts = function.split(".")
    if parts[0] in file_text_classes and len(parts) > 1:
        return ".".join(parts[:2])
    return parts[0]


def top_level_classes(workspace: Path, rel: str) -> set[str]:
    import ast
    tree = ast.parse((workspace / rel).read_text())
    return {n.name for n in tree.body if isinstance(n, ast.ClassDef)}


class Spot:
    """One place in the code (one character span) with the current text and its surviving variants."""

    def __init__(self, unit: str, mutants: list[wb.Mutant]):
        self.unit = unit
        self.mutants = mutants
        first = mutants[0]
        self.file, self.line, self.start, self.end = first.file, first.line, first.start, first.end
        self.current_text = first.before
        self.kind = first.kind
        self.number = 0
        self.options: list[dict] = []   # {"letter", "text", "mutant": Mutant | None}

    def assign_letters(self, rng: random.Random) -> None:
        options = [{"text": self.current_text, "mutant": None}]
        seen = {self.current_text}
        for m in self.mutants:
            if m.after not in seen:
                options.append({"text": m.after, "mutant": m})
                seen.add(m.after)
        rng.shuffle(options)
        for index, option in enumerate(options):
            option["letter"] = "ABCDEFGH"[index]
        self.options = options

    def option(self, letter: str) -> dict | None:
        return next((o for o in self.options if o["letter"] == letter), None)

    @property
    def current_letter(self) -> str:
        return next(o["letter"] for o in self.options if o["mutant"] is None)


def build_units(runner: wb.Runner, survey: wb.Survey) -> dict[tuple[str, str], list[Spot]]:
    """Weak spots grouped by unit, ordered within a unit by line."""
    classes: dict[str, set[str]] = {}
    by_unit: dict[tuple[str, str], dict[tuple[int, int], list[wb.Mutant]]] = {}
    with wb.SURVEY_LOCK:
        mutants = [wb.Mutant(**d) for d in survey.mutants.values()]
    for m in mutants:
        if m.file not in classes:
            classes[m.file] = top_level_classes(runner.workspace, m.file)
        unit = unit_of(m.function, classes[m.file])
        by_unit.setdefault((m.file, unit), {}).setdefault((m.start, m.end), []).append(m)
    units = {}
    for key, spans in by_unit.items():
        units[key] = [Spot(key[1], ms) for _, ms in sorted(spans.items())]
    return units


def unit_status(survey: wb.Survey, spots: list[Spot]) -> tuple[bool, list[Spot]]:
    """(all mutants classified?, spots with at least one surviving variant restricted to survivors)."""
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
            weak_spot = Spot(spot.unit, alive)
            weak.append(weak_spot)
    return ready, weak


# ----------------------------------------------------------------------------------------------
# Talking to the model
# ----------------------------------------------------------------------------------------------

def _charge(model, response: dict) -> None:
    """Count the tokens of a response the budget wrapper did not see (it raised FormatError)."""
    usage = (response or {}).get("usage") or {}
    try:
        with model._lock:
            model.prompt_tokens += int(usage.get("prompt_tokens") or 0)
            model.completion_tokens += int(usage.get("completion_tokens") or 0)
            model.calls += 1
    except Exception:
        pass


def ask_for_file(model, messages: list[dict]) -> tuple[str | None, str]:
    """Query the model; return (python file content or None, raw text for the log)."""
    try:
        message = model.query(messages)
        commands = [a.get("command", "") for a in message.get("extra", {}).get("actions", [])]
        content = message.get("content") or ""
    except FormatError as error:
        extra = (error.messages[0].get("extra") if getattr(error, "messages", None) else {}) or {}
        response = extra.get("response") or {}
        _charge(model, response)
        try:
            content = response["choices"][0]["message"].get("content") or ""
        except (KeyError, IndexError, TypeError):
            content = ""
        commands = []
    raw = "\n".join(commands) + ("\n" + content if content else "")
    for command in reversed(commands):
        for match in reversed(list(HEREDOC.finditer(command + "\n"))):
            if match.group(1).endswith(".py"):
                return match.group(3) + "\n", raw
    blocks = FENCE.findall(content)
    if blocks:
        return max(blocks, key=len), raw
    return None, raw


# ----------------------------------------------------------------------------------------------
# The phase
# ----------------------------------------------------------------------------------------------

class WhiteBox:
    def __init__(self, task, model, env, *, token_cap: int | None = None, log_dir: Path | None = None):
        self.task = task
        self.model = model
        self.env = env
        self.workspace = Path(task.workspace).resolve()
        config = yaml.safe_load((Path(task.student_dir) / "prompts" / "whitebox.yaml").read_text())
        self.config = config
        self.settings = config.get("settings", {})
        share = float(self.settings.get("token_share", 0.6))
        self.start_tokens = model.total_tokens
        self.token_cap = token_cap if token_cap is not None else int(task.token_limit * share)
        self.reserve = int(self.settings.get("reserve_tokens", 14000))
        self.package = wb.find_package(self.workspace, task.package)
        self.runner = wb.Runner(self.workspace, self.package)
        self.log_dir = Path(log_dir) if log_dir else None
        self.log: list[dict] = []
        self.trajectory: list[dict] = []
        self.accepted: list[dict] = []          # {"file", "test", "mutant", "spot"}
        self.claimed_spots: dict[tuple[str, int, int], int] = {}
        self.lock = threading.Lock()
        self.file_counter = 0
        self.stop = threading.Event()

    # -- budget ---------------------------------------------------------------------------------
    def tokens_used(self) -> int:
        return self.model.total_tokens - self.start_tokens

    def can_query(self) -> bool:
        return (self.tokens_used() + self.reserve <= self.token_cap) and self.model.tokens_left > self.reserve

    def note(self, **entry) -> None:
        entry["t"] = round(time.time(), 1)
        with self.lock:
            self.log.append(entry)

    # -- main loop ------------------------------------------------------------------------------
    def run(self) -> dict:
        started = time.time()
        survey = wb.prepare_survey(self.runner)
        self.survey = survey
        units = build_units(self.runner, survey)
        self.note(event="survey_prepared", mutants=len(survey.mutants), units=len(units),
                  uncovered=sum(1 for s in survey.status.values() if s == "uncovered"))
        survey_thread = threading.Thread(
            target=wb.classify, args=(self.runner, survey, float(self.settings.get("survey_seconds", 1200))),
            kwargs={"stop": self.stop}, daemon=True)
        survey_thread.start()

        pending = sorted(units, key=lambda key: (wb.is_private(key[1]), key[0], self._first_line(units[key])))
        parallel = max(1, int(self.settings.get("parallel_prompts", 3)))
        futures = []
        with ThreadPoolExecutor(parallel) as pool:
            while pending and self.can_query():
                batch = self._next_batch(pending, units, survey_thread.is_alive())
                if batch is None:
                    time.sleep(0.5)
                    futures = [f for f in futures if not f.done()]
                    continue
                if not batch:
                    continue
                while len([f for f in futures if not f.done()]) >= parallel:
                    time.sleep(0.2)
                futures.append(pool.submit(self._safe_process, batch))
            for future in futures:
                future.result()
        self.stop.set()
        try:
            self._stability_check()
        except Exception as error:  # keep the accepted tests even if the re-check itself fails
            self.note(event="stability_error", error=repr(error))
        survey_thread.join(timeout=5)
        wb.save_survey(self.runner, survey)
        self.runner.close()
        summary = {"accepted_tests": len(self.accepted), "tokens": self.tokens_used(),
                   "seconds": round(time.time() - started), "survey_complete": survey.complete,
                   "accepted": self.accepted}
        self.note(event="done", **{k: v for k, v in summary.items() if k != "accepted"})
        self._write_logs(summary)
        return summary

    @staticmethod
    def _first_line(spots: list[Spot]) -> int:
        return min(s.line for s in spots) if spots else 0

    def _next_batch(self, pending: list, units: dict, survey_running: bool):
        """Pick ready units (all variants classified) in priority order, packed into one prompt.

        Returns None to mean 'wait for the survey', [] when a unit was discarded."""
        max_spots = int(self.settings.get("max_spots_per_prompt", 8))
        max_lines = int(self.settings.get("max_source_lines", 130))
        batch, spots_used, lines_used = [], 0, 0
        for key in list(pending):
            ready, weak = unit_status(self.survey, units[key])
            if not ready and survey_running:
                continue
            pending.remove(key)
            if not weak:
                if not batch:
                    return []
                continue
            weak.sort(key=lambda s: (KIND_ORDER.get(s.kind, 9), s.line))
            weak = weak[:max_spots]
            source_lines = self._unit_lines(key)
            if batch and (key[0] != batch[0][0][0] or spots_used + len(weak) > max_spots
                          or lines_used + source_lines > max_lines):
                pending.insert(0, key)
                break
            batch.append((key, weak))
            spots_used += len(weak)
            lines_used += source_lines
            if spots_used >= max_spots or lines_used >= max_lines:
                break
        if batch:
            return batch
        return None if pending and survey_running else []

    def _unit_lines(self, key) -> int:
        source = wb.function_source(self.workspace, key[0], key[1], max_lines=80)
        return max(1, source.count("\n") + 1)

    def _safe_process(self, batch) -> None:
        try:
            self.process(batch)
        except LimitsExceeded:
            self.note(event="budget_exhausted")
        except Exception as error:  # never let one unit kill the phase
            self.note(event="unit_error", units=[k[1] for k, _ in batch], error=repr(error),
                      trace=traceback.format_exc()[-2000:])

    # -- one prompt -----------------------------------------------------------------------------
    def build_prompt(self, batch) -> tuple[list[dict], list[Spot], list[dict]]:
        rng = random.Random("|".join(k[1] for k, _ in batch))
        spots, units_view, names = [], [], []
        for key, weak in batch:
            rel, unit = key
            hide: dict[int, list[str]] = {}
            for spot in weak:
                spot.number = len(spots) + 1
                spot.assign_letters(rng)
                spots.append(spot)
                hide.setdefault(spot.line, []).append(f"S{spot.number}")
            source = wb.function_source(self.workspace, rel, unit, mark=set(hide), max_lines=80)
            source = self._hide_lines(source, hide)
            units_view.append({"name": unit, "file": rel, "source": source,
                               "header": wb.class_header(self.workspace, rel, unit)})
            names.extend(n for n in unit.split(".") if n and not n.startswith("__"))
        docs = wb.doc_excerpts(self.workspace, sorted(set(names)), limit=2400)
        view_spots = [{"number": s.number, "unit": s.unit, "line": s.line,
                       "options": [{"letter": o["letter"], "text": o["text"]} for o in s.options]} for s in spots]
        variables = {"project": self.task.project, "summary": self.task.summary, "package": self.package,
                     "units": units_view, "spots": view_spots, "docs": docs}
        prompt = Template(self.config["instance_template"], undefined=StrictUndefined).render(**variables)
        system = Template(self.config["system_template"], undefined=StrictUndefined).render(**variables)
        return [{"role": "system", "content": system}, {"role": "user", "content": prompt}], spots, units_view

    @staticmethod
    def _hide_lines(source: str, hide: dict[int, list[str]]) -> str:
        out = []
        for line in source.splitlines():
            match = re.match(r"^(>>|  )\s*(\d+)  (.*)$", line)
            if match and int(match.group(2)) in hide:
                code = match.group(3)
                indent = code[:len(code) - len(code.lstrip())]
                labels = ", ".join(hide[int(match.group(2))])
                out.append(f">>{int(match.group(2)):5d}  {indent}# <{labels}>")
            else:
                out.append(line)
        return "\n".join(out)

    def process(self, batch) -> None:
        if not self.can_query():
            return
        messages, spots, _ = self.build_prompt(batch)
        unit_names = [k[1] for k, _ in batch]
        content, raw = ask_for_file(self.model, messages)
        self.trajectory.append({"units": unit_names, "messages": messages, "response": raw})
        if content is None:
            self.note(event="no_file", units=unit_names)
            return
        verdicts = self.judge(content, spots)
        problems = [v for v in verdicts if v["status"] == "fix"]
        accepted_names = {v["name"] for v in verdicts if v["status"] == "accept"}
        self._accept(content, verdicts, spots, unit_names, round_number=1)
        self.note(event="judged", units=unit_names, round=1, spots=len(spots),
                  verdicts=[{k: v[k] for k in ("name", "status", "reason")} for v in verdicts])
        if problems and self.settings.get("repair_round", True) and self.can_query():
            repair = Template(self.config["repair_template"], undefined=StrictUndefined).render(
                problems=[{"name": p["name"], "feedback": p["feedback"]} for p in problems])
            follow_up = messages + [{"role": "assistant", "content": f"```python\n{content}```"},
                                    {"role": "user", "content": repair}]
            content2, raw2 = ask_for_file(self.model, follow_up)
            self.trajectory.append({"units": unit_names, "messages": follow_up[-1:], "response": raw2})
            if content2:
                verdicts2 = [v for v in self.judge(content2, spots) if v["name"] not in accepted_names]
                self._accept(content2, verdicts2, spots, unit_names, round_number=2)
                self.note(event="judged", units=unit_names, round=2,
                          verdicts=[{k: v[k] for k in ("name", "status", "reason")} for v in verdicts2])

    # -- judging --------------------------------------------------------------------------------
    def judge(self, content: str, spots: list[Spot]) -> list[dict]:
        """Run the draft on the current code and under the chosen options; one verdict per test."""
        with self.lock:
            self.file_counter += 1
            draft_name = f"test_wbdraft_{self.file_counter}.py"
        draft_path = f"{wb.NEW_TESTS}/{draft_name}"
        scratch = self.runner.cache / "drafts"
        scratch.mkdir(exist_ok=True)
        (scratch / draft_name).write_text(content)
        problems = wb.static_problems(scratch / draft_name)
        names = [n.split("::")[1] for n in wb.new_test_nodeids(scratch / draft_name)]
        if problems or not names:
            reason = "; ".join(problems) or "no test functions found"
            return [{"name": n, "status": "fix", "reason": "static", "feedback": reason} for n in names] or \
                [{"name": "<file>", "status": "drop", "reason": reason, "feedback": reason}]
        extra = {draft_name: content}
        current = wb.run_new_tests(self.runner, [draft_path], None, trace=True, extra=extra,
                                   include_workspace_tests=False)
        results = current.get("results", {})
        collection = [r for k, r in results.items() if k.startswith("<collection>")]
        if collection or current.get("timeout") or current.get("crash"):
            message = (collection[0]["message"] if collection else current.get("crash", "the file timed out"))
            message = message.strip().splitlines()[-1][:300] if message.strip() else "could not be collected"
            return [{"name": n, "status": "fix", "reason": "collection", "feedback":
                     f"the file could not be imported/collected: {message}"} for n in names]
        by_spot = {s.number: s for s in spots}
        verdicts, need_variant = [], {}
        for name in names:
            nodeid = f"{draft_path}::{name}"
            result = results.get(nodeid, {"outcome": "missing"})
            label = LABEL.match(name)
            spot = by_spot.get(int(label.group(1))) if label else None
            option = spot.option(label.group(2)) if spot else None
            verdict = {"name": name, "nodeid": nodeid, "current": result, "spot": spot, "option": option,
                       "status": "drop", "reason": "", "feedback": ""}
            verdicts.append(verdict)
            if result["outcome"] == "skipped":
                verdict["reason"] = "skipped"
            elif option is None:
                # unlabeled or wrong label: accept only if a single surviving change explains a failure
                if result["outcome"] == "failed":
                    verdict["reason"] = "unlabeled-failing"
                    verdict["explain"] = True
                else:
                    verdict["reason"] = "unlabeled-passing"
            elif option["mutant"] is None:
                # the model chose the option that is the current code: nothing to find here
                if result["outcome"] == "passed":
                    verdict["reason"] = "chose-current-and-passes"
                else:
                    need_variant.setdefault(None, [])
                    verdict["status"] = "fix"
                    verdict["reason"] = "fails-under-chosen-option"
                    verdict["feedback"] = (f"fails under option {option['letter']}, the option you chose: "
                                           f"{self._describe(result)}. The expected value or the test setup is "
                                           "probably wrong.")
            else:
                need_variant.setdefault(option["mutant"].id, []).append(verdict)
        # run each chosen variant once with all tests that chose it
        for mid, group in need_variant.items():
            if mid is None:
                continue
            mutant = group[0]["option"]["mutant"]
            data = wb.run_new_tests(self.runner, [draft_path], mutant, extra=extra, include_workspace_tests=False,
                                    only=[v["nodeid"] for v in group])
            for verdict in group:
                under = data.get("results", {}).get(verdict["nodeid"], {"outcome": "missing"})
                verdict["variant"] = under
                cur, var = verdict["current"]["outcome"], under["outcome"]
                letter = verdict["option"]["letter"]
                cur_letter = verdict["spot"].current_letter
                if cur in ("failed", "error") and var == "passed":
                    if wb.survives_existing(self.runner, self.survey, mutant):
                        verdict["status"] = "accept"
                        verdict["reason"] = "fails-now-fixed-by-chosen-option"
                        verdict["mutant"] = mutant
                    else:
                        verdict["reason"] = "chosen-option-breaks-existing-tests"
                elif cur == "passed" and var == "passed":
                    verdict["status"] = "fix"
                    verdict["reason"] = "does-not-separate"
                    verdict["feedback"] = (f"passes under option {letter} and also under option {cur_letter}, so it "
                                           "does not tell the options apart. Use inputs where they behave differently.")
                elif cur == "passed" and var in ("failed", "error"):
                    verdict["status"] = "fix"
                    verdict["reason"] = "asserts-other-option"
                    verdict["feedback"] = (f"you labeled it {letter}, but its assertions hold under option {cur_letter} "
                                           f"and fail under option {letter} ({self._describe(under)}). Re-check which "
                                           "behaviour the documentation specifies, and fix the label or the expected values.")
                else:
                    # The model judged the current line wrong; maybe it only picked the wrong alternative
                    # (e.g. `+= 2` instead of `-=`). Try the spot's other non-current options.
                    sibling = self._sibling_fix(verdict, extra, draft_path)
                    if sibling is not None:
                        verdict["status"] = "accept"
                        verdict["reason"] = "fixed-by-other-option-of-spot"
                        verdict["mutant"] = sibling
                        continue
                    verdict["status"] = "fix"
                    verdict["reason"] = "fails-under-all"
                    verdict["feedback"] = (f"fails under option {letter} too ({self._describe(under)}), so the expected "
                                           "value or the setup is wrong whichever option is right.")
        # unlabeled failing tests: search for a single surviving change that explains them
        deadline = time.time() + 60
        executed = current.get("lines", {})
        prefer = [o["mutant"] for s in spots for o in s.options if o["mutant"] is not None]
        for verdict in verdicts:
            if verdict.get("explain"):
                fix = wb.explain_failure(self.runner, self.survey, verdict["nodeid"],
                                         executed.get(verdict["nodeid"], []), max_runs=25, prefer=prefer,
                                         deadline=deadline, extra=extra)
                if fix is not None:
                    verdict["status"] = "accept"
                    verdict["reason"] = "unlabeled-but-explained"
                    verdict["mutant"] = fix
                else:
                    verdict["reason"] = "unlabeled-unexplained"
        return verdicts

    def _sibling_fix(self, verdict: dict, extra: dict, draft_path: str) -> wb.Mutant | None:
        chosen = verdict["option"]["mutant"]
        for option in verdict["spot"].options:
            m = option["mutant"]
            if m is None or m.id == chosen.id:
                continue
            data = wb.run_new_tests(self.runner, [draft_path], m, extra=extra, include_workspace_tests=False,
                                    only=[verdict["nodeid"]])
            if data.get("results", {}).get(verdict["nodeid"], {}).get("outcome") == "passed" \
                    and wb.survives_existing(self.runner, self.survey, m):
                return m
        return None

    @staticmethod
    def _describe(result: dict) -> str:
        kind = result.get("type") or result.get("outcome", "")
        message = (result.get("message") or "").strip().replace("\n", " ")
        return f"{kind}: {message[:200]}" if message else kind

    # -- accepting --------------------------------------------------------------------------------
    def _accept(self, content: str, verdicts: list[dict], spots: list[Spot], unit_names: list[str],
                round_number: int) -> None:
        per_spot = int(self.settings.get("max_tests_per_spot", 1))
        keep = []
        with self.lock:
            for verdict in verdicts:
                if verdict["status"] != "accept":
                    continue
                mutant = verdict["mutant"]
                key = (mutant.file, mutant.start, mutant.end)
                if self.claimed_spots.get(key, 0) >= per_spot:
                    verdict["status"] = "drop"
                    verdict["reason"] = "spot-already-covered"
                    continue
                self.claimed_spots[key] = self.claimed_spots.get(key, 0) + 1
                keep.append(verdict)
            if not keep:
                return
            self.file_counter += 1
            index = self.file_counter
        filtered = wb.keep_only_tests(content, {v["name"] for v in keep})
        stem = re.sub(r"\W+", "_", unit_names[0]).strip("_").lower()[:40]
        name = f"test_00_wb_{index:03d}_{stem}.py"
        target = self.workspace / wb.NEW_TESTS / name
        target.parent.mkdir(exist_ok=True)
        header = (f"# White-box tests for {', '.join(unit_names)} (mutation-guided, round {round_number}).\n"
                  "# Each test fails on the current code and passes once the line named in its comment is fixed.\n")
        target.write_text(header + self._annotate(filtered, {v["name"]: v["mutant"] for v in keep}))
        with self.lock:
            for verdict in keep:
                m = verdict["mutant"]
                self.accepted.append({"file": name, "test": verdict["name"], "mutant": m.id,
                                      "line": f"{m.file}:{m.line}", "fix": f"{m.before} -> {m.after}",
                                      "reason": verdict["reason"]})

    @staticmethod
    def _annotate(source: str, fixes: dict[str, wb.Mutant]) -> str:
        """Put a '# likely bug: ...' comment at the top of each accepted test's body."""
        import ast
        tree = ast.parse(source)
        lines = source.splitlines()
        inserts = []
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in fixes and node.body:
                first = node.body[0]
                if isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant) \
                        and len(node.body) > 1:
                    first = node.body[1]
                start = min([first.lineno] + [d.lineno for d in getattr(first, "decorator_list", [])])
                indent = lines[first.lineno - 1][:first.col_offset]
                m = fixes[node.name]
                inserts.append((start - 1, f"{indent}# likely bug: {m.file}:{m.line}  `{m.before}`  ->  `{m.after}`"))
        for index, text in sorted(inserts, reverse=True):
            lines.insert(index, text)
        return "\n".join(lines) + "\n"

    # -- final check --------------------------------------------------------------------------------
    def _stability_check(self) -> None:
        """Accepted tests must fail on the current code and pass with their fix, in other orders too."""
        if not self.accepted:
            return
        files = sorted({a["file"] for a in self.accepted})
        targets = [f"{wb.NEW_TESTS}/{f}" for f in files]
        bad = set()
        for order in ("reverse", "seed:7"):
            data = wb.run_new_tests(self.runner, targets, None, order=order)
            for a in self.accepted:
                outcome = data.get("results", {}).get(f"{wb.NEW_TESTS}/{a['file']}::{a['test']}", {}).get("outcome")
                if outcome not in ("failed", "error"):
                    bad.add((a["file"], a["test"]))
        by_mutant: dict[str, list[dict]] = {}
        for a in self.accepted:
            by_mutant.setdefault(a["mutant"], []).append(a)
        for mid, group in by_mutant.items():
            with wb.SURVEY_LOCK:
                mutant = self.survey.mutant(mid) if mid in self.survey.mutants else None
            if mutant is None:
                continue
            nodeids = [f"{wb.NEW_TESTS}/{a['file']}::{a['test']}" for a in group]
            for order in ("reverse", "seed:11"):
                data = wb.run_new_tests(self.runner, sorted({n.split('::')[0] for n in nodeids}), mutant,
                                        only=nodeids, order=order)
                for a, nodeid in zip(group, nodeids):
                    if data.get("results", {}).get(nodeid, {}).get("outcome") != "passed":
                        bad.add((a["file"], a["test"]))
        if not bad:
            return
        for file in files:
            path = self.workspace / wb.NEW_TESTS / file
            keep = {a["test"] for a in self.accepted if a["file"] == file and (file, a["test"]) not in bad}
            if keep:
                path.write_text(wb.keep_only_tests(path.read_text(), keep))
            else:
                path.unlink(missing_ok=True)
        self.note(event="stability_removed", tests=sorted(f"{f}::{t}" for f, t in bad))
        self.accepted = [a for a in self.accepted if (a["file"], a["test"]) not in bad]

    def _write_logs(self, summary: dict) -> None:
        if not self.log_dir:
            return
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            (self.log_dir / "whitebox_log.json").write_text(json.dumps({"summary": summary, "log": self.log},
                                                                       indent=1, default=str))
            (self.log_dir / "whitebox_trajectory.json").write_text(json.dumps(self.trajectory, indent=1,
                                                                              default=str))
        except OSError:
            pass


def run_whitebox(task, model, env, token_cap: int | None = None) -> dict:
    """Entry point used by agent.py."""
    log_dir = Path(task.trajectory_path).parent if getattr(task, "trajectory_path", None) else None
    return WhiteBox(task, model, env, token_cap=token_cap, log_dir=log_dir).run()
