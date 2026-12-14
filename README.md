# eval-qa

**A CI gate for AI benchmarks and RL environments.** It finds the defects that make eval results wrong before you publish them.

`eval-qa` targets the failure modes that eval teams find when they audit benchmarks: tasks that can't be solved or have wrong gold answers, graders that pass without the work being done or reject correct work, reward hacking visible in transcripts, infra errors scored as model failures, contamination, dataset shortcuts, and ranking claims the statistics don't support. It works with any harness (custom Python, Harbor exports, API evals, agentic sandboxes) and any eval type (multiple choice, short answer, code, agentic, LLM-judge graded, pairwise/arena, forecasting) through a small canonical schema.

## Eval types

Set `eval_type` and the report adds a coverage table: every error class that matters for that kind of eval, whether it was checked, and the input that would enable it. The profile also sets the default `required_pillars`.

| `eval_type` | Required by default | Error classes covered |
|---|---|---|
| `mcq` | data_hygiene, shortcuts, scorer_fuzz | duplicates / wrong labels, train-test overlap, answer-key shortcuts, lenient extraction, broken references, contamination, overclaimed rankings |
| `short_answer` | data_hygiene, scorer_fuzz, task_validity | the above plus correct answers rejected by the grader |
| `code` | data_hygiene, scorer_fuzz, task_validity | weak tests that pass stub solutions, flaky or crashing graders, broken references |
| `agentic` | task_validity, splits_leakage, transcripts | sandbox answer leaks, reward hacking, infra failures scored as model failures, unequal budgets |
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
| `pairwise` | For preference/arena evals: judge position bias (Bradley-Terry with an order-advantage term, so it is not confused with putting the stronger model first), order confounded with model identity, verdict flips on order swap, judges preferring their own outputs, and claimed rankings the comparisons cannot resolve. | STATISTICAL / PROOF |

**Evidence kinds:**

- **PROOF:** a reproduced counterexample run against your real grader or data.
- **STATISTICAL:** all probes on a dataset form one family, controlled at `significance_alpha` with Holm's procedure, using cluster-robust tests and an effect-size floor.
- **HEURISTIC:** a pattern or LLM-judge match, with the transcript snippet attached for human review.

## Measured, not claimed

```bash
eval-qa selftest --null-seeds 200
```

This runs a seeded-defect corpus (39 defects across 16 error classes, plus 7 clean controls, including transcripts with benign text that once triggered false positives) and two null-data simulations (dataset shortcuts and pairwise judging). It fails if any of these regress:

- recall per class
- false positives on clean controls
- the statistical family-wise false-positive rate (pairwise: fails only if significantly above alpha)

CI runs it on every push. The current results are 100% recall on the corpus, 0 of 7 clean controls flagged, a shortcut null false-positive rate of 0% over 200 seeds, and a pairwise null rate of 2% over 100 simulated arenas, against a 5% target. Separately, the pairwise position test was measured at 5.0% over 400 null simulations, and near-duplicate detection found 899 of 900 planted one-word edits.

The corpus measures whether each detector works. It is not an estimate of recall on unknown real-world bugs. When you find a benchmark bug that `eval-qa` missed, add it to `selftest.py` as a new case.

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
canary_guid = "..."

[options.scorer]
callable = "grading/score.py:grade"  # fn(answer_text, label, ctx) -> reward dict
primary_metric = "accuracy"
```

The gate never passes vacuously:

- If nothing runs, the result is `QA-GATE-001`.
- If a pillar in `required_pillars` is skipped for missing inputs, the result is `QA-GATE-002`.
- Every skip and its reason appears in the report.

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
