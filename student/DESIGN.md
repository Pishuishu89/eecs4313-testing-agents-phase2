# How our agent works

The starter agent kept one long chat with the model and resent all of it on every step, so the
token budget went on re-reading files and it found no bugs. Our agent asks the model short,
separate questions and lets the computer do the running, comparing and test writing. A test is
written only when the computer has evidence that it catches a real bug.

| Step | File | Technique | Model tokens |
|------|------|-----------|--------------|
| 1. Survey | `wb_core.py` | Coverage and mutation analysis of the existing tests | none |
| 2. Documented examples | `doc_examples.py` | Specification mining (`>>>` examples in the docs and docstrings) | none |
| 3. Public protocols | `protocols.py` | Differential/metamorphic testing against Python containers | none |
| 4-8. Optional scenarios | `scenarios.py`, `prompts/scenario.yaml` | Differential testing with a blind oracle | disabled by default |
| 9. Black-box rules | `blackbox.py`, `prompts/blackbox.yaml` | Property-based testing with Hypothesis | up to 90% |

**Survey.** Every small variant of the code (`<` becomes `<=`, `+ 1` is removed, and so on) is
run against the project's own tests. The variants the tests miss are the weak spots.

**Documented examples.** Examples in the docs become tests. One that fails on the current code is
kept when a one-line fix makes it pass, or when the code disagrees with a documented value.

**Public protocols.** Public methods and constructor parameters identify sequence, set, mapping,
bounded-cache and timed-container interfaces. Their behavior is compared with trusted `list`,
`dict`, `set` and `bisect` behavior. When a constructor accepts `key=`, a keyed variant (with a
key that creates collisions) also checks membership, remove, index bounds, and `irange_key`.
Public memoizing decorators (bare `@f`, sized `@f(maxsize=...)`, and `cache=` / `info=` factories,
including `cache=None`) are checked the same way. Cache policy checks are enabled only when the
class docstring states the policy, and expiration checks use a controlled clock. The model supplies
no expected values. A protocol test is still kept only when a small fix explains its failure.

**Scenarios (optional).** For each unit with weak spots the model writes a script that uses the public API
and prints results. It writes no assertions. The computer runs the script on the current code and
on every variant of each weak line. Where the outputs differ, the model sees the code with that
line hidden and the output of each option, and picks the one the documentation describes. It is
not told which option is today's code. Every answer must quote the documentation or a docstring,
and code checks that the quote is really there. The question is asked twice in different orders,
then once more with only today's output and the chosen one; only a choice repeated all three
times counts. The computer turns the chosen output into assertions. The test is kept only
if it fails now (with two hash seeds), passes with the chosen fix, and the fix keeps every existing
test passing.
Repeated evaluations showed that its semantic guesses produced recurring cache-policy and boundary
false alarms without adding unique bugs, so normal submissions skip this phase. Set `WB_ENABLE=1`
to include it in an experiment.

**Black-box rules.** For each public class the model lists, in a fixed line format, how to create
an object, which operations to apply and which rules the documentation says always hold. The prompt
includes survey hints: public methods that still have surviving mutants. Classes with no remaining
weak methods are skipped so tokens go where protocols have not already claimed the easy lines.
Blocks that never call those weak methods are dropped. The computer turns each rule into a
Hypothesis test over random operation sequences. Lines that use names nothing defines are dropped,
and a rule that cannot be evaluated in some state is skipped there. A failure is kept only if a
small code change that keeps the existing tests passing explains it.

`llm.py` holds the shared parts: deterministic model calls, one conversation per question, a token
cap per step, and a log of every prompt and reply (`*_log.json` next to the run's results).

Comparison switches: `DOCS_DISABLE=1`, `PROTOCOLS_DISABLE=1`, `WB_ENABLE=1`, `BB_DISABLE=1`.
