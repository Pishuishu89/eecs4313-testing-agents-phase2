"""Our agent. The harness calls solve(task, model, env) once per project.

The model is never left in a long chat. The computer does the searching, running and judging; the
model answers short, separate questions. See DESIGN.md for the whole picture.

1. Survey (wb_core.py): coverage of the existing tests and all small code variants ("mutants");
   the variants the existing tests miss are the weak spots. Runs in the background.
2. Documented examples (doc_examples.py): `>>>` examples from the docs and docstrings become tests;
   kept if the code disagrees with them. No tokens.
3. Protocols (protocols.py): public sequence/set/mapping/cache/time behavior and memoizing
   decorators are compared with Python containers, bisect, and controlled clocks. No tokens.
4-8. Optional scenarios (scenarios.py, enabled with WB_ENABLE=1): for each weak spot the model
   writes a try-it script and picks the documented output blind. Disabled by default because
   repeated measurements showed that its guesses create more false alarms than unique bugs.
9. Black-box rules (blackbox.py): the model lists documented rules per class; the computer turns them
   into Hypothesis tests and keeps the failures that a small fix explains.

Comparison switches: DOCS_DISABLE=1, PROTOCOLS_DISABLE=1, WB_ENABLE=1, BB_DISABLE=1.
"""

import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

from minisweagent.exceptions import LimitsExceeded

SHARES = {"scenarios": 0.30, "blackbox": 0.60}   # protocol/doc tests use no tokens


def _enabled(name: str) -> bool:
    return os.environ.get(name, "") != "1"


def solve(task, model, env) -> None:
    student_dir = str(Path(task.student_dir).resolve())
    if student_dir not in sys.path:
        sys.path.insert(0, student_dir)
    import wb_core as wb
    from llm import Budget, unbilled_tokens

    log_dir = Path(task.trajectory_path).parent
    log_dir.mkdir(parents=True, exist_ok=True)
    phases: dict = {}

    def record(name: str, value) -> None:
        phases[name] = value
        try:
            (log_dir / "phases.json").write_text(json.dumps(phases, indent=1, default=str))
        except OSError:
            pass

    workspace = Path(task.workspace).resolve()
    runner = wb.Runner(workspace, wb.find_package(workspace, task.package))
    stop = threading.Event()
    try:
        started = time.time()
        survey = wb.prepare_survey(runner)
        record("survey", {"mutants": len(survey.mutants), "seconds": round(time.time() - started)})
        survey_thread = threading.Thread(target=wb.classify, args=(runner, survey, 1500.0),
                                         kwargs={"stop": stop}, daemon=True)
        survey_thread.start()

        claimed: set = set()
        if _enabled("DOCS_DISABLE"):
            try:
                import doc_examples
                summary = doc_examples.run_doc_examples(runner, survey, workspace, log_dir=log_dir)
                claimed.update(tuple(k) for k in summary.get("fixed_spots", []))
                record("doc_examples", summary)
            except Exception:
                record("doc_examples", {"crash": traceback.format_exc()[-2000:]})

        if _enabled("PROTOCOLS_DISABLE"):
            try:
                import protocols
                summary = protocols.run_protocols(runner, survey, workspace, log_dir=log_dir)
                claimed.update(tuple(k) for k in summary.get("fixed_spots", []))
                record("protocols", summary)
            except Exception:
                record("protocols", {"crash": traceback.format_exc()[-2000:]})

        # Scenario judgements repeatedly produced the same false alarms on boundary and cache-policy
        # choices. Keep the technique available for experiments, but prefer the deterministic
        # protocol oracles and property tests in normal submissions.
        if os.environ.get("WB_ENABLE", "") == "1":
            try:
                import scenarios
                budget = Budget(model, int(task.token_limit * SHARES["scenarios"]))
                summary = scenarios.run_scenarios(task, model, runner, survey, budget,
                                                  lambda: not survey_thread.is_alive(),
                                                  log_dir=log_dir, claimed=claimed)
                record("scenarios", summary)
            except LimitsExceeded:
                return
            except Exception:
                record("scenarios", {"crash": traceback.format_exc()[-2000:]})

        if _enabled("BB_DISABLE"):
            try:
                import blackbox
                spent = model.total_tokens + unbilled_tokens()
                # Scenarios are usually off: give nearly the whole budget to black-box exploration.
                share = SHARES["scenarios"] + SHARES["blackbox"]
                if os.environ.get("WB_ENABLE", "") != "1":
                    share = 0.95
                budget = Budget(model, int(task.token_limit * share) - spent)
                record("blackbox", blackbox.run_blackbox(task, model, runner, survey, budget,
                                                         log_dir=log_dir, claimed=claimed))
            except LimitsExceeded:
                return
            except Exception:
                record("blackbox", {"crash": traceback.format_exc()[-2000:]})
    finally:
        stop.set()
        try:
            wb.save_survey(runner, survey)
        except Exception:
            pass
        runner.close()
