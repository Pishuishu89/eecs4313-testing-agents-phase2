# Report: <!-- FILL: team name -->

## 1. Team

| Name | Student number |
|---|---|
| Ishaan Das-Basak | 219502251 |
| Maaz Ibrahim | 219400795 |
| Anthony Hua | 219549245 |
| Abhishek Lal George | 219400795 <!-- FILL: same number as Maaz; one of them is wrong --> |
| Tajae Whitley | 219722727 |

## 2. Your agent

The starter agent is one long mini-swe-agent chat that resends its whole history on every step, so
the 400,000-token budget goes on re-reading files. It found 0 of 40 bugs (`starter1`). Our agent
inverts that: the computer searches, runs and judges, and the model only answers short, separate
questions. `solve()` in `student/agent.py` runs these stages once per project:

1. **Survey** (`wb_core.py`, no tokens). We record which existing tests execute each line, then
   generate every small one-token variant of the code (`<` to `<=`, a constant plus or minus one,
   `+` to `-`, `and` to `or`, an added or removed `not`) and run only the tests that cover its line.
   Variants no test detects are the *weak spots*. The survey runs in a background thread while the
   other stages work.
2. **Documented examples** (`doc_examples.py`, no tokens). `>>>` examples in the README, docs and
   docstrings become pytest functions that assert the documented output.
3. **Public protocols** (`protocols.py`, `protocol_templates.py`, `surface.py`, no tokens).
   `surface.py` lists the public API, and each class is classified by its methods and constructor
   parameters (sequence, set, mapping, bounded cache, timed container, memoizing decorator), never
   by its name. Small deterministic tests then compare the library with Python's `list`, `dict`,
   `set` and `bisect`, or check relations that must hold, such as expiry on a clock we control.
   Classes that accept `key=` also get a keyed variant with colliding keys.
4. **Black-box rules** (`blackbox.py`, `prompts/blackbox.yaml`, up to 95% of the budget). For each
   public class that still has unclaimed weak methods, the model writes `SETUP:`, `OP:` and `RULE:`
   lines from the documentation. The computer drops lines that are not valid Python or use undefined
   names, and turns the rest into Hypothesis tests (`derandomize=True`, so they are reproducible).
5. **Scenarios** (`scenarios.py`, off by default, `WB_ENABLE=1`). A blind-oracle stage; see section 6.

**Accept filter.** A protocol or black-box test is kept only if (a) it fails on the current code,
(b) a single small change on a line it executed makes it pass, and (c) that change keeps every
existing test passing (`wb_core.explain_failure`). A doc-example test is also kept when it fails on
an assertion against the documented value, because the documentation itself is the oracle there.
Lines explained by an accepted test are *claimed*, so later stages do not spend tokens finding the
same bug again. `llm.py` makes every model call a fresh, short conversation at temperature 0 with its
own token cap, and logs every prompt and reply.

## 3. Testing techniques

| Technique | Lecture topic | Where in the code | What it does |
|---|---|---|---|
| Differential and metamorphic testing | Test oracles | `protocols.py` (`run_protocols`), `protocol_templates.py` | Runs the same operations on the library and on `list`/`dict`/`set`/`bisect`, or checks relations (an item is gone once the clock passes its TTL; keyed order matches `sorted(..., key=...)`) |
| Property-based testing | Property-based testing (Hypothesis) | `blackbox.py` (`run_blackbox`) | Turns documented rules into Hypothesis tests over random operation sequences, steered to methods with surviving mutants |
| Mutation analysis | Mutation testing, coverage | `wb_core.py` (`classify`, `explain_failure`) | Finds where the existing tests are blind, and decides whether a failing new test is explained by a one-line fix |
| Specification mining | Test oracles / specification mining | `doc_examples.py` (`run_doc_examples`) | Turns documented `>>>` examples into executable assertions |

## 4. Evidence that a technique finds new bugs

<!-- FILL: paste the output of both commands here -->
```
python -m testagent.compare --run full16 --against <run with PROTOCOLS_DISABLE=1>
python -m testagent.compare --run full16 --against starter1
```

The protocol stage (differential and metamorphic testing) accounts for most of our bugs, with no
model tokens. Three examples it found:

- **Bare decorator default size.** `@lru_cache` and `@fifo_cache` used without parentheses report the
  wrong `maxsize` in `cache_parameters()`. The protocol checks the documented default of 128.
- **TTL expiry at the deadline.** With a controlled clock advanced exactly to an item's expiry
  time, `__getitem__` and `__delitem__` must treat it as expired, the same as `__contains__` does.
- **Keyed discard with collisions.** With `key=abs`, inserting 2 and -2 and then discarding -2 must
  leave `[2]`. The buggy code steps past duplicate keys two at a time and removes the wrong item.

The starter and the existing suite never use a bare decorator, an exact expiry time or colliding
keys, so these bugs survive both. Without protocols, black-box must rediscover them from
model-written rules and, by the comparison above, misses <!-- FILL: number --> of them.

## 5. Results on the development projects

| Run | Bugs found (of 40) | False alarms | Score | Tokens | Cost (USD) |
|---|---|---|---|---|---|
| Starter agent (`starter1`) | 0 | 0 | 0.0 | <!-- FILL --> | <!-- FILL --> |
| Final agent, run 1 (`full15`) | 29 | 0 | 29.0 | <!-- FILL --> | <!-- FILL --> |
| Final agent, run 2 (`full16`) | 30 | 0 | 30.0 | <!-- FILL: ~153,000 --> | <!-- FILL --> |

`full15` and `full16` run identical code; the one-bug gap is run-to-run variance. `full16` found
15/20 in each project. Token use is low because the zero-token stages claim most weak lines, so
black-box skips those classes.

## 6. What you tried

| Change | Bugs found | False alarms | Kept? |
|---|---|---|---|
| Blind white-box prompting: weak spots shown as options A/B/C with the real line hidden; a test kept if it fails now and passes with the chosen option | <!-- FILL --> | <!-- FILL --> | No, evolved into scenarios |
| Scenarios: the model writes a try-it script, picks the documented output blind three times and must quote the docs | <!-- FILL --> | <!-- FILL --> | No: recurring false alarms on cache policy and `<` vs `<=` boundaries, no unique bugs |
| First protocol catalogue (`full13`) | 21 | 0 | Yes |
| Bare decorator `maxsize` and timed get/delete checks (`full14`) | 26 | 0 | Yes |
| Keyed discard/remove/index checks with colliding keys (`full15`) | 29 | 0 | Yes |
| Skip black-box classes whose weak lines are already claimed | <!-- FILL --> | <!-- FILL --> | Yes, saves tokens |

Overall the score went 0, about 11, 17, 21, 26, then 29 to 30, mostly from better oracles rather than
a looser accept filter.

## 7. Questions

**1. Expected values when the code is buggy.** Never from what the current code returns. Our
oracles are documented `>>>` output (specification mining), Python's own containers and `bisect`
(differential), relations that must hold such as expiry on a controlled clock (metamorphic), and
documented rules checked by Hypothesis. The model never supplies an expected value for protocol or
doc tests; for black-box rules, the accept filter must still confirm the failure.

**2. Where to look.** The project never goes into one chat. The survey narrows it to weak lines,
`surface.py` to the public API, protocols to interfaces a class has, and black-box to one class at a
time with its weak methods listed. Claimed lines are skipped.

**3. False alarms.** Failing is never enough on its own. Protocol and black-box failures need a
one-line fix that keeps the existing suite green; doc tests must fail on the documented value, not
crash. Test files may not import modules that can read source. The one stage that produced false
alarms, scenarios, is off. Result: 0 false alarms in our final runs.

**4. Unseen projects.** The agent uses no project, class or bug names and never reads `data/`.
Interfaces are recognised by their capabilities, so a template that does not match produces no
tests, and docs plus black-box still run on any project. The honest limit: we grew the protocol
catalogue by studying which dev bugs we still missed, so it is strongest on container-, cache- and
decorator-shaped APIs. On a held-out project of another shape, docs and black-box carry more of the
work and we expect a lower score.

**5. Two bugs we still miss.** (a) Counter bugs in `cachetools.cached` when `cache is None`
(`cache_info` hits and misses, `cache_clear`). Protocols cover the common decorator paths and claim
the nearby lines, after which black-box accepts no cachetools tests, so this branch is never
stressed. (b) The mutant in `SortedList._check`, a private invariant check. No public protocol or
black-box test calls it; in `full16` a public failure was attributed to the neighbouring line
instead. <!-- FILL: cite the evidence file, e.g. runs/full16/cachetools/phases.json and blackbox_log.json -->
