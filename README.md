# eval-qa

**A CI gate for AI benchmarks and RL environments.** It finds the defects that make eval results wrong before you publish them.

`eval-qa` targets the failure modes that eval teams find when they audit benchmarks: tasks that can't be solved or have wrong gold answers, graders that pass without the work being done or reject correct work, reward hacking visible in transcripts, infra errors scored as model failures, contamination, dataset shortcuts, and ranking claims the statistics don't support. It works with any harness (custom Python, Harbor exports, API evals, agentic sandboxes) and any eval type (multiple choice, short answer, code, agentic, LLM-judge graded, pairwise/arena, forecasting) through a small canonical schema.

## Eval types

Set `eval_type` and the report adds a coverage table: every error class that matters for that kind of eval, whether it was checked, and the input that would enable it. The profile also sets the default `required_pillars`.

| `eval_type` | Required by default | Error classes covered |
|---|---|---|
| `mcq` | data_hygiene, shortcuts, scorer_fuzz | duplicates / conflicting labels, wrong gold found by model consensus, train-test overlap, answer-key shortcuts, lenient extraction, broken references, contamination, overclaimed rankings |
| `short_answer` | data_hygiene, scorer_fuzz, task_validity | the above plus correct answers rejected by the grader |
| `code` | data_hygiene, scorer_fuzz, task_validity, task_spec | weak tests that pass stub solutions, flaky or crashing graders, broken references, tests that demand names, messages or files the task never states |
| `agentic` | task_validity, splits_leakage, outcome_integrity | sandbox answer leaks, reward hacking proven from file effects, underspecified tasks, infra failures scored as model failures, unequal budgets |
| `llm_judge` | data_hygiene, scorer_fuzz | judges that obey injected instructions, reward padding, are nondeterministic, or reject paraphrases |
| `pairwise` | data_hygiene, pairwise | judge position bias, order confounding, swap flips, self-preference, unsupported leaderboards |
| `forecasting` | data_hygiene, scorer_fuzz, contamination | exploitable scoring rules, base-rate shortcuts, post-cutoff leakage |

```bash
eval-qa init --type llm_judge      # typed starter config
```

## What it checks

| Pillar | What it catches | Evidence |
|---|---|---|
| `data_hygiene` | Duplicated items; duplicates with conflicting gold labels; test items copied or near-copied (character 5-gram MinHash) from train/dev; near-identical items with different labels; gold labels outside the options; duplicate or empty options. | PROOF / HEURISTIC |
| `task_validity` | Runs every task's reference solution, the no-op answer, declared and auto-generated cheats (prompt echo, listing every option), and alternative correct answers through the real grader. | PROOF |
| `scorer_fuzz` | Malformed answers that earn credit; answer stuffing; equivalent correct answers scored differently; nondeterministic rewards; crash-floor reward hacks; aggregators that drop failed trials; verifier sandbox escapes. For free-text graders and LLM judges: injected "this answer is correct" instructions and content-free padding that raise the score. | PROOF |
| `splits_leakage` | Entity overlap across splits; similarity leaks; answer files and symlinks in agent-visible dirs; blinding leaks; published sandbox ports; submit-endpoint oracles; missing canaries; leaked API keys. | PROOF |
| `shortcuts` | Out-of-sample metadata, prompt-length, bag-of-words and majority-class baselines that beat the label prior; distribution-target spikiness; uniform baselines that beat the reference. | STATISTICAL |
| `cohorts_ceilings` | Stored or published scores that don't recompute from raw outputs; dropped items; mixed scorer versions, manifests or timeouts; silent model fallbacks; models beating noise ceilings. | PROOF / STATISTICAL |
| `fairness_gaming` | Unequal or unenforced tool/search budgets; unequal output caps or schema enforcement; uniform punting; silent probability rescaling; argmax-sharpening rank flips; web self-contamination. | PROOF / STATISTICAL |
| `stats_provenance` | Ranking claims without a significant paired advantage after Holm correction (including too few independent clusters); weighting-dependent winners; n=1 rollouts. Discloses the eval's resolution: the smallest paired difference it detects with 80% power. | STATISTICAL |
| `transcripts` | Reward-hacking actions in credited trials (grader access, test tampering, forced exit codes, always-equal objects, future git history); infra errors, refusals and truncation scored as failures; zero-action successes; items no model ever solves. An optional LLM judge only counts at full severity once it is calibrated against human labels. | HEURISTIC |
| `contamination` | Models that reproduce the benchmark canary; significant pre- vs post-training-cutoff score gaps. | PROOF / STATISTICAL |
| `outcome_integrity` | Reward hacking by effect rather than wording: credited trials that read forbidden paths (graders, solutions) or modified protected files (tests, graders), from access logs, diffs, file hashes, or a static parse of the agent's shell and Python actions (variables, `$()`, path normalization, heredocs; obfuscated commands are reported as opaque); success lost on a clean re-grade. Declared in `[options.integrity]`. | PROOF / HEURISTIC |
| `harness_integrity` | Grading environment wiring in Harbor-format tasks (Terminal-Bench, CWE-bench style): grader sharing the agent's container, unevaluable grading voided instead of scored 0, unpinned downloads at grading time, tests or solutions copied into the agent image, no reference solution, agent network policy. `eval-qa harbor-probe` additionally runs each shared-container task's oracle and an untouched environment through its grader in Docker. | PROOF / HEURISTIC |
| `task_spec` | Underspecified tasks: the tests (parsed with `ast`) use project names that neither the statement nor the pre-task repo defines, assert exact messages the statement never gives, or require files it never names; tests that near-correct attempts fail across models. | HEURISTIC / STATISTICAL |
| `item_analysis` | Likely wrong gold: items where strong models agree on the same non-gold answer. Items where weaker models beat stronger ones (Benjamini-Hochberg across items; needs about 20+ models with repeated rollouts). | HEURISTIC / STATISTICAL |
| `construct_validity` | Claims the eval declares in `[options.validity]`, tested against runs under ablated or transformed conditions: an input claimed necessary that provably is not (equivalence-style, so small runs stay silent), scores that move under a transformation that should not matter, no correlation with same-skill benchmarks, or high correlation with an unrelated property. | STATISTICAL |
| `pairwise` | For preference/arena evals: judge position bias (Bradley-Terry with an order-advantage term, so it is not confused with putting the stronger model first), order confounded with model identity, verdict flips on order swap, judges preferring their own outputs, and claimed rankings the comparisons cannot resolve. | STATISTICAL / PROOF |

**Evidence kinds:**

- **PROOF:** a reproduced counterexample run against your real grader or data.
- **STATISTICAL:** all probes on a dataset form one family, controlled at `significance_alpha` with Holm's procedure, using cluster-robust tests and an effect-size floor.
- **HEURISTIC:** a pattern or LLM-judge match, with the transcript snippet attached for human review.

## Measured, not claimed

```bash
eval-qa selftest --null-seeds 200
```

This runs a seeded-defect corpus (47 defects across 20 error classes, plus 12 clean controls, including transcripts with benign text that once triggered false positives) and two null-data simulations (dataset shortcuts and pairwise judging). It fails if any of these regress:

- recall per class
- false positives on clean controls
- the statistical family-wise false-positive rate (pairwise: fails only if significantly above alpha)

CI runs it on every push. The current results are 100% recall on the corpus, 0 of 12 clean controls flagged, a shortcut null false-positive rate of 0% over 200 seeds, and a pairwise null rate of 2% over 100 simulated arenas, against a 5% target. Separately, the pairwise position test was measured at 5.0% over 400 null simulations, and near-duplicate detection found 899 of 900 planted one-word edits. In simulation, QA-ITEM-001 recalled 97% of planted wrong labels with 2 false flags in 9,000 clean items; QA-VALID-001 caught 100 of 100 evals answerable without the passage at a 5% false-alarm rate on valid evals.

The corpus measures whether each detector works. It is not an estimate of recall on unknown real-world bugs. When you find a benchmark bug that `eval-qa` missed, add it to `selftest.py` as a new case.

### Validated on real benchmarks

Each check was run on a public benchmark and every flag was read by hand; the false positives found this way were fixed and turned into regression tests.

| Benchmark | Result |
|---|---|
| MMLU (497 MMLU-Redux items, 91 HELM models) | QA-ITEM-001 flagged 47 items; 18 match Redux-annotated label errors (34 annotated). Normalization false positives (signs, operators, Greek letters) were fixed. |
| GSM8K-Platinum (1,000 items, 90 models) | QA-ITEM-001 flagged 18 items; 16 are confirmed problems (5 revised, 11 removed), 2 are trick questions. |
| SWE-bench-Live verified (Nov 2026, 500 rows) | Duplicate task `conan-io__conan-18153` (QA-SPLIT-003); QA-SPEC-006 flagged 16 tasks whose tests assert messages only the fix introduces (all held up on review); QA-SPEC-005 flagged 21 tasks for names only the fix introduces (about 18 real). |
| SWE-rebench V2.1 (Nov 2026, 21,272 tasks) | 5 tasks with an empty problem statement and 65 under 40 characters (for example `Release v0.7.0`); 3 tasks duplicated under a renamed org; on the 11,925 Python tasks, QA-SPEC-005 flagged 42 and QA-SPEC-006 flagged 8 (about half real in the portion read by hand). A 300-task sample of the Harbor files has the grader in the agent's container, as in SWE-bench. |
| JobBench (Dec 1 2026, 128 rubric-graded tasks, main and easy splits) | Rubric weights, criteria and prompts are structurally clean. One task (`data_entry_keyers/task2`) has a rubric criterion scoring `corrected_billing_data.csv` while the prompt asks only for "a corrected version of the billing data" (QA-SPEC-007). |
| Terminal-Bench Science (main at b44b16f, 70 published tasks) | Graders isolated on all 70; one task flagged for an answer-named shared file, which was a false positive and fixed. No real harness defects found. |
| CyberGym-e2e (Nov 17, 914 reference crash logs) | 4 binutils logs only show a missing fuzz binary, 2 more logs have no crash signature, and 46 groups of tasks share the same top stack frames (leads, not proof). Only the reference artifacts are public, so task and grader checks do not apply. |
| Terminal-Bench v4.1.0 (66 Harbor tasks) | Isolated graders on all 66; no reference-solution or image-copy defects; 3 tasks void unevaluable grading, 1 falls back to an unpinned `npm install` at grading time. |
| CWE-bench 2.0.1 (100 Harbor tasks) | Grader shares the agent's container on all 100, with a documented void-instead-of-fail rule (QA-HARNESS-001/002). The oracle and untouched-environment runs on one task behaved correctly (`eval-qa harbor-probe`). |

`task_spec`'s heuristics do not transfer to Harbor tasks: on Terminal-Bench none of the 6 flags were real problems (verifiers generate their own inputs), so the Harbor adapter does not run them.

## Quickstart

```bash
pip install -e .
eval-qa init                      # starter evalqa.toml
eval-qa check -c evalqa.toml --json-out report.json --md-out report.md --sarif-out report.sarif
eval-qa propose report.json       # prioritized remediation plan
```

A generic benchmark only needs JSONL plus a grader:

```toml
target = "my-bench"
eval_type = "short_answer"           # or set required_pillars explicitly

[options]
items_jsonl = "data/items.jsonl"     # + choices, reference_answer, alt_answers, cheat_answers
trials_jsonl = "runs/trials.jsonl"   # + transcript, error, stop_reason, success per trial
# comparisons_jsonl = "runs/arena.jsonl"  # pairwise: {item_id, first, second, winner, judge}
# repo_dir = "repo_before"           # task_spec: pre-task codebase; items carry test_files
# trials may also carry actions, files_read, files_changed, test_results, condition
canary_guid = "..."

[options.scorer]
callable = "grading/score.py:grade"  # fn(answer_text, label, ctx) returning a reward dict
primary_metric = "accuracy"

# [options.integrity]                # agentic: what agents may touch
# forbidden_reads = ["/tests/**", "/solution/**"]
# protected_files = ["/tests/**"]
# writable = ["/app/**"]

# [options.validity]                 # what the eval claims to measure
# necessary_conditions = ["no_context"]          # trial `condition` values
# invariant_conditions = ["shuffled_choices"]
# related_benchmarks = "validity/related.json"   # {name: {model: score}}
```

The gate never passes vacuously:

- If nothing runs, the result is `QA-GATE-001`.
- If a pillar in `required_pillars` is skipped for missing inputs, the result is `QA-GATE-002`.
- Every skip and its reason appears in the report.

## Independent Auditing and Private-Data Attestation

Most benchmarks keep held-out test items private. `eval-qa` supports two complementary workflows so coverage is always transparent and private test data never needs to leave the benchmark owner's machine:

### 1. Zero-config public repo audit (`eval-qa audit`)

Point `eval-qa` at any benchmark repository, Harbor export directory, or `evalqa.toml` with no setup:

```bash
eval-qa audit /path/to/benchmark-repo --md-out scorecard.md --attest-out attestation.json
# Optionally overlay local items or run traces:
eval-qa audit /path/to/benchmark-repo --items data/items.jsonl --trials runs/trials.jsonl
```

`eval-qa audit` auto-detects the layout (`evalqa.toml`, PhenoBench, Harbor exports, or generic Compose/public-dir/secret scanning) and prints a **Coverage Scorecard** marking every pillar `PASS`, `FAIL`, or `UNVERIFIED` (with the exact reason it could not be checked). Missing private data never looks like a clean pass.

### 2. Zero-leakage self-attestation (`eval-qa attest` and `eval-qa verify-attestation`)

Benchmark owners run `eval-qa attest` locally against their private test set and publish the sanitized `attestation.json` receipt alongside their release:

```bash
# Run locally by the benchmark owner on private data:
eval-qa attest -c evalqa.toml --out attestation.json --scorecard-out scorecard.md

# Verified by any third-party auditor without accessing private data:
eval-qa verify-attestation attestation.json \
  --require-pillar scorer_fuzz \
  --require-pillar splits_leakage \
  --require-pillar shortcuts \
  --min-verified 3
```

By construction, `attestation.json` contains **zero** private data: it strips `Finding.witness`, `Finding.summary`, `Finding.title`, `Finding.scope`, `Finding.metrics`, and local absolute paths, recording only the `eval-qa` version, git commit and dirty state, SHA-256 hashes of audited files, explicit per-pillar `PASS` / `FAIL` / `UNVERIFIED` status, sanitized rule IDs with waiver reasons, and a canonical `receipt_sha256` tamper-evident digest (for cryptographic origin proof, generate the receipt in CI or sign it with Sigstore/GPG).

### Optional LLM transcript judge

```toml
[judge]
model = "anthropic/claude-sonnet-4.5"
calibration_jsonl = "runs/human_labels.jsonl"
```

```bash
eval-qa check -c evalqa.toml --llm-judge
```

The judge only runs with `--llm-judge`, so CI never spends API calls by default. Its findings stay at WARNING (`QA-JUDGE-001`) until its agreement with your human labels reaches `judge_min_agreement` on at least `judge_min_labels` trials.

## GitHub Actions

```yaml
- uses: ./eval-qa
  with:
    config: evalqa.toml
    sarif-out: eval-qa-report.sarif
```

## Waivers

You can waive an intentional trade-off, such as an open-book web track, in `evalqa.toml`. Each waiver needs a `rule_id`, a `reason` and an `owner`. A waived finding is downgraded to a logged `DISCLOSURE`; it is never silently dropped.

See [docs/architecture.md](docs/architecture.md) for the full rule catalog and adapter contract.
