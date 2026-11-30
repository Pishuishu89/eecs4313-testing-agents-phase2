# Report: 

## 1. Team

Ishaan Das-Basak - 219502251
Maaz Ibrahim – 219400795
Anthony Hua – 219549245
Abhishek Lal George – 219400795
Tajae Whitley - 219722727

## 2. Your agent

The starter agent keeps one long chat with the model and resends all of it on every step, so the
budget goes on re-reading files. It found 0 of 40 bugs (`starter1`). Our agent works the other way:
the computer searches, runs and judges, and the model only answers short, separate questions.
`solve()` in `student/agent.py` runs these stages once per project:

1. **Survey** (`wb_core.py`, no tokens). Per-test line coverage of the existing suite, then every
   small one-token variant of the code (`<` to `<=`, a constant plus or minus one, `+` to `-`,
   `and` to `or`, an added or removed `not`) is run against the tests that cover its line. Variants
   the suite does not detect are the *weak spots*. This runs in a background thread while the other
   stages work.
2. **Documented examples** (`doc_examples.py`, no tokens). `>>>` examples in the README, docs and
   docstrings become pytest functions that assert the documented output.
3. **Public protocols** (`protocols.py`, `protocol_templates.py`, `surface.py`, no tokens). The
   public API is classified by its methods and constructor parameters (sequence, set, mapping,
   bounded cache, timed container, memoizing decorator), not by class names. Small deterministic
   tests compare the library with Python's `list`, `dict`, `set` and `bisect`, or check metamorphic
   relations such as expiry on a controlled clock.
4. **Black-box rules** (`blackbox.py`, `prompts/blackbox.yaml`, up to 95% of the budget). For each
   public class that still has weak methods, the model lists in a fixed format how to build an
   object, which operations to apply, and which documented rules always hold. The computer turns
   these into Hypothesis tests over random operation sequences.
5. **Scenarios** (`scenarios.py`, off by default, `WB_ENABLE=1`). A blind-oracle stage, described
   in section 6.

**Accept filter.** A protocol or black-box test is kept only if it fails on the current code, a
single small change on a line it executes makes it pass, and that change keeps every existing test
passing (`wb_core.explain_failure`). A doc-example test is also kept when its documented value
disagrees with the code (an assertion failure, not a crash in our translation), because the
documentation itself is the oracle there. Lines explained by an accepted test are *claimed*, so later
stages do not spend tokens on the same bug. `llm.py` makes every model call a fresh, short,
deterministic conversation with its own token cap and logs every prompt and reply.

## 3. Testing techniques

| Technique | Lecture topic | Where in the code | What it does |
|---|---|---|---|
| Differential and metamorphic testing | Test oracles | `protocols.py` (`run_protocols`), `protocol_templates.py` | Runs the same operations on the library and on `list`/`dict`/`set`/`bisect`, or checks relations (an item is gone after the clock passes its TTL; keyed order matches `sorted(..., key=...)`) |
| Property-based testing | Property-based testing (Hypothesis) | `blackbox.py` (`run_blackbox`) | Turns the model's documented rules into Hypothesis tests over random operation sequences, steered to methods with surviving mutants |
| Mutation analysis | Mutation testing, coverage | `wb_core.py` (`classify`, `explain_failure`) | Finds where the existing tests are blind, and decides whether a failing new test is explained by a one-line fix |
| Specification mining | Specification mining from docstrings | `doc_examples.py` (`run_doc_examples`) | Turns documented `>>>` examples into executable assertions |

## 4. Evidence that a technique finds new bugs

<!-- FILL: paste the output of these two commands (run each version twice):
python -m testagent.compare --run <final> --against <final-without-protocols>   (PROTOCOLS_DISABLE=1)
python -m testagent.compare --run <final> --against starter1
-->

<!-- FILL after pasting: 3-4 sentences naming 2-3 bugs only the protocol run found. Good candidates
from full16: the bare `@lru_cache` / `@fifo_cache` default maxsize (cache_parameters reports the wrong
size), TTL `__getitem__` / `__delitem__` at the expiry boundary on a controlled clock, and the keyed
discard with colliding keys (`key=abs`, insert 2 and -2, discard -2 must leave [2]). Explain why the
others missed them: the starter never built the right object or input, and the existing suite never
calls these paths with a collision or an exact expiry time. -->

## 5. Results on the development projects

| Run | Bugs found (of 40) | False alarms | Score | Tokens | Cost (USD) |
|---|---|---|---|---|---|
| Starter agent (`starter1`) | 0 | 0 | 0.0 | <!-- FILL --> | <!-- FILL --> |
| Final agent, run 1 (`full15`) | 29 | 0 | 29.0 | <!-- FILL --> | <!-- FILL --> |
| Final agent, run 2 (`full16`) | 30 | 0 | 30.0 | about 153,000 <!-- FILL exact --> | <!-- FILL --> |

`full15` and `full16` use the same `student/` code. The one-bug difference is run-to-run variance in
which failing test gets attributed to which line. In `full16`, cachetools: 15/20 and
sortedcontainers: 15/20, with no false alarms.

## 6. What you tried

| Change | Bugs found | False alarms | Kept? |
|---|---|---|---|
| Blind white-box prompting: weak spots shown as options A/B/C with the real line hidden; a test is kept if it fails now and passes with the chosen option | <!-- FILL --> | <!-- FILL --> | No, evolved into scenarios |
| Scenarios: the model writes a try-it script, picks the documented output blind three times, and must quote the docs (`WB_ENABLE=1`) | <!-- FILL --> | <!-- FILL: >0 --> | No: recurring false alarms on cache policy and `<` vs `<=` boundaries, no unique bugs |
| Protocol catalogue, first version (`full13`) | 21 | 0 | Yes |
| Bare decorator `maxsize` and timed get/delete checks (`full14`) | 26 | 0 | Yes |
| Keyed discard/remove/index checks with colliding keys (`full15`) | 29 | 0 | Yes |
| Skip black-box classes whose weak lines are already claimed | <!-- FILL --> | <!-- FILL --> | Yes, saves tokens |

## 7. Questions

**1. Expected values when the code is buggy.** Never from what the current code returns. The
oracles are documented `>>>` output, Python's own containers and `bisect` (differential), relations
that must hold (metamorphic, for example expiry on a clock we control), and documented rules checked
by Hypothesis. The model never supplies an expected value for protocol or doc tests.

**2. Where to look.** The project never goes into one chat. The survey lists weak lines;
`surface.py` restricts to the public API; protocols run only for interfaces a class actually has; and
black-box prompts cover one class at a time, list its weak methods, and skip classes whose weak lines
are already claimed.

**3. False alarms.** Protocol and black-box failures must be explained by a one-line change that
keeps the existing suite green. Doc tests must fail with an assertion on the documented value, not a
crash. Test files may not import modules that read source. Scenarios, the stage that produced false
alarms, is off. Result: 0 false alarms in our final runs.

**4. Unseen projects.** No project, class or bug names are used by the agent; it never reads
`data/`. Interfaces are recognised by capabilities, so an unmatched template simply produces no tests,
and docs plus black-box still run on any project. The honest limit: we grew the protocol catalogue by
studying which dev bugs we still missed, so it is strongest on container-, cache- and
decorator-shaped APIs. On a held-out project of another shape we expect black-box and docs to carry
more of the work and the score to be lower.

**5. Two bugs we still miss.** (a) Counter bugs in `cachetools.cached` when `cache is None`
(`cache_info` hits/misses, `cache_clear`): protocols cover the common decorator paths, and once they
claim the nearby lines black-box accepts no cachetools tests, so this branch is never stressed. (b)
The mutant in `SortedList._check`: it is a private invariant check, not client API, so neither
protocols nor black-box call it. <!-- FILL: cite the run and file, e.g. runs/full16/cachetools/phases.json, blackbox_log.json -->
