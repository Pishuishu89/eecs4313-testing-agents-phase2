"""Our agent. The harness calls solve(task, model, env) once per project.

Phases (each one is a separate module so team members can work on them independently):

1. White-box phase (student/whitebox.py + student/wb_core.py): mutation analysis of the code against
   its own test suite finds the spots the existing tests do not check; the model writes
   documentation-based tests for those spots, shown blind, and every test is judged by running it on
   the current code and on the alternative (differential testing). Only tests that fail now and
   pass with a one-line fix that keeps all existing tests green are kept. Uses at most
   `token_share` of the budget (prompts/whitebox.yaml).
2. Exploration phase: the starter mini-swe-agent loop with the remaining budget. It sees our tools
   (wb_spots, wb_check, check_tests) on the PATH.

Set WB_DISABLE=1 in the environment to run without the white-box phase (for `testagent.compare`).
"""

import os
import sys
import traceback
from pathlib import Path

import yaml
from minisweagent.agents.default import DefaultAgent
from minisweagent.exceptions import LimitsExceeded


def _log(task, name: str, text: str) -> None:
    try:
        path = Path(task.trajectory_path).parent / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as handle:
            handle.write(text + "\n")
    except OSError:
        pass


def solve(task, model, env) -> None:
    student_dir = str(Path(task.student_dir).resolve())
    if student_dir not in sys.path:
        sys.path.insert(0, student_dir)

    # ---- phase 1: white-box ---------------------------------------------------------------------
    if os.environ.get("WB_DISABLE", "") != "1":
        try:
            import whitebox
            summary = whitebox.run_whitebox(task, model, env)
            _log(task, "phases.log", f"whitebox: {summary['accepted_tests']} tests accepted, "
                                     f"{summary['tokens']} tokens, {summary['seconds']} s")
        except LimitsExceeded:
            return
        except Exception:
            _log(task, "phases.log", "whitebox crashed:\n" + traceback.format_exc())

    if model.tokens_left < 20000:
        return

    # ---- phase 2: exploration (starter loop) ----------------------------------------------------
    prompts = yaml.safe_load((Path(task.student_dir) / "prompts" / "agent.yaml").read_text())
    agent = DefaultAgent(
        model,
        env,
        system_template=prompts["system_template"],
        instance_template=prompts["instance_template"],
        step_limit=task.step_limit,
        cost_limit=0,
        output_path=task.trajectory_path,
    )
    try:
        agent.run(
            project=task.project,
            package=task.package,
            summary=task.summary,
            new_tests_dir=task.new_tests_dir,
            max_tests=task.max_tests,
            tools=task.tools,
        )
    except LimitsExceeded:
        pass
