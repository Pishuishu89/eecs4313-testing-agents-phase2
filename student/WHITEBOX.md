# White-box phase (Ishaan)

Files: `whitebox.py` (the phase), `wb_core.py` (analysis engine), `prompts/whitebox.yaml` (prompts and
settings), `tools/wb_spots` and `tools/wb_check` (the same analysis as shell tools for any phase).

## The problem with "white-box = read the code and test it"

The code we can run is buggy. A test whose expected value comes from reading or running the current
code just agrees with the bugs: it finds nothing, and wherever the code is wrong it is a false alarm
(-0.5). So the white-box phase uses the code to decide **where** to test, never **what** to expect.

## How it works

1. **Mutation analysis (no tokens).** We record which existing tests execute each line (per-test line
   coverage), then make every small one-token variant of the code (flipped comparison, +-1 constant,
   swapped arithmetic operator, and/or, added/removed `not`) and run only the tests that cover that line.
   Variants no test kills are the *weak spots*. The injected bugs are exactly this kind of edit and the
   suite does not catch them, so each bug's fix is one of these surviving variants.
   On the dev projects it surfaces the fix of **all 40/40 bugs**, among 103 survivors in 26 functions
   (cachetools) and 303 in 39 functions (sortedcontainers), out of 260 / 1116 variants.
2. **Blind prompting.** The weak spots of one or a few functions go to the model with the real line
   replaced by a placeholder, and the current line and its variants listed as options A/B/C in random
   order. The model is not told which option is the current code, so it cannot just trust it. It picks
   the documented behaviour (docs, Python conventions, consistency with sibling methods) and labels its
   test with that choice: `test_s3B_...`.
3. **Differential judging.** Each test runs on the current code and on the option it chose. It is
   accepted only if it **fails on the current code and passes when that one line becomes the chosen
   option**, and every existing test still passes with that change. A test that passes on the current
   code is never kept.
4. **Repair turn.** Tests that crashed, did not separate the options, or failed under every option get
   precise feedback in one follow-up turn, without being told which option is the current code.
5. **Stability.** Accepted tests are re-run in reverse and shuffled order, on the current code and with
   their fix. Flaky ones are removed. One test per spot is kept, since extra tests only add risk.

Accepted tests are written to `tests_new/test_00_wb_*.py`. Each has a `# likely bug:` comment naming the line
and the fix. The `00` makes them collect first, inside the 300-test limit.

## Testing techniques (for the report table)

| Technique | Lecture topic | Where in the code | What it does |
|---|---|---|---|
| Mutation analysis | Mutation testing / fault-based testing | `wb_core.py`: `generate_mutants`, `classify` | Finds the spots the existing suite does not check, which decides where the agent tests |
| Coverage-based test selection | White-box / structural (statement) coverage | `wb_core.py`: `PLUGIN` (per-test line coverage), `covering_tests` | Maps each line to the tests that execute it, so each variant runs only those tests |
| Differential testing | Differential / oracle problem | `whitebox.py`: `WhiteBox.judge` | Runs each test on the current code and on the variant; keeps it only if they disagree in the claimed direction |

## Running it

```bash
python -m testagent.run --run wb1 --only cachetools        # whole agent (white-box then exploration)
WB_DISABLE=1 python -m testagent.run --run nowb1            # same agent without the white-box phase
python -m testagent.evaluate --run wb1
python -m testagent.compare --run wb1 --against nowb1      # evidence for section 4 of the report
```

With Docker, add `-e WB_DISABLE=1` to `docker run` for the ablation. Logs per project are in
`runs/<run>/<project>/whitebox_log.json` (every verdict, with its reason) and
`whitebox_trajectory.json` (every prompt and response).

Settings live in `prompts/whitebox.yaml`. The ones to tune are `token_share` (default 0.6 of the
budget) and `parallel_prompts`.

## Answers we can give (report section 7)

1. *Expected values:* from the documentation, Python conventions and consistency between methods,
   decided blind (the model does not know which option is current), then confirmed by execution.
   The test must fail now and pass with exactly one small change.
2. *Where to look:* mutation analysis plus coverage. Only functions with surviving variants are shown,
   one or a few functions per prompt, so a project of any size fits in context.
3. *False alarms:* a test is kept only if (a) it fails on the current code, (b) a single one-token
   change makes it pass, (c) that change keeps every existing test passing, (d) it is the option the
   model chose, and (e) it is stable across orders. Everything else is dropped.
4. *Generality:* nothing is project-specific. The operators are generic, the analysis runs on any
   package with a test suite, and the dev bug list was only used by us to check recall, never by the
   agent.

## Known limits

- A bug that is not a small one-token edit (missing statement, wrong variable) is not a weak spot. The
  exploration phase still covers it, and `wb_check` explains failures with a wider set of operators
  (statement deletion, min/max, more comparisons).
- Boundary spots that the docs do not settle (is an item expired at exactly its deadline?) depend on
  the model's judgement. Consistency with sibling methods is the main evidence.
- The survey takes about 15 s (cachetools) and 3 min (sortedcontainers) on 2 cores. It runs in the
  background while the model already works on functions whose variants are classified.
