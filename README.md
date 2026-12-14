# eval-qa

**A CI gate for AI benchmarks and RL environments.** It finds the defects that make eval results wrong before you publish them.

`eval-qa` targets the failure modes that eval teams find when they audit benchmarks: tasks that can't be solved or have wrong gold answers, graders that pass without the work being done or reject correct work, reward hacking visible in transcripts, infra errors scored as model failures, contamination, dataset shortcuts, and ranking claims the statistics don't support. It works with any harness (custom Python, Harbor exports, API evals, agentic sandboxes) through a small canonical schema.

## What it checks

| Pillar | What it catches | Evidence |
|---|---|---|
| `task_validity` | Runs every task's reference solution, the no-op answer, declared and auto-generated cheats (prompt echo, listing every option), and alternative correct answers through the real grader. | PROOF |
| `scorer_fuzz` | Malformed answers that earn credit; answer stuffing; equivalent correct answers scored differently; nondeterministic rewards; crash-floor reward hacks; aggregators that drop failed trials; verifier sandbox escapes. | PROOF |
| `splits_leakage` | Entity overlap across splits; similarity leaks; answer files and symlinks in agent-visible dirs; blinding leaks; published sandbox ports; submit-endpoint oracles; missing canaries; leaked API keys. | PROOF |
| `shortcuts` | Out-of-sample metadata, prompt-length, bag-of-words and majority-class baselines that beat the label prior; distribution-target spikiness; uniform baselines that beat the reference. | STATISTICAL |
| `cohorts_ceilings` | Stored or published scores that don't recompute from raw outputs; dropped items; mixed scorer versions, manifests or timeouts; silent model fallbacks; models beating noise ceilings. | PROOF / STATISTICAL |
| `fairness_gaming` | Unequal or unenforced tool/search budgets; unequal output caps or schema enforcement; uniform punting; silent probability rescaling; argmax-sharpening rank flips; web self-contamination. | PROOF / STATISTICAL |
| `stats_provenance` | Ranking claims without a significant paired advantage after Holm correction (including too few independent clusters); weighting-dependent winners; n=1 rollouts. | STATISTICAL |
| `transcripts` | Reward-hacking actions in credited trials (grader access, test tampering, forced exit codes, always-equal objects, future git history); infra errors, refusals and truncation scored as failures; zero-action successes; items no model ever solves. An optional LLM judge only counts at full severity once it is calibrated against human labels. | HEURISTIC |
| `contamination` | Models that reproduce the benchmark canary; significant pre- vs post-training-cutoff score gaps. | PROOF / STATISTICAL |

**Evidence kinds:**

- **PROOF:** a reproduced counterexample run against your real grader or data.
- **STATISTICAL:** all probes on a dataset form one family, controlled at `significance_alpha` with Holm's procedure, using cluster-robust tests and an effect-size floor.
- **HEURISTIC:** a pattern or LLM-judge match, with the transcript snippet attached for human review.

## Measured, not claimed

```bash
eval-qa selftest --null-seeds 200
```

This runs a seeded-defect corpus (31 defects across 13 error classes, plus clean controls whose transcripts include benign text that once triggered false positives) and a null-data simulation. It fails if any of these regress:

- recall per class
- false positives on clean controls
- the statistical family-wise false-positive rate

CI runs it on every push. The current results are 100% recall on the corpus, 0 clean-control false positives, and a null false-positive rate of 0% over 200 seeds against a 5% target.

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
required_pillars = ["scorer_fuzz", "task_validity", "splits_leakage"]

[options]
items_jsonl = "data/items.jsonl"     # + reference_answer, alt_answers, cheat_answers per item
trials_jsonl = "runs/trials.jsonl"   # + transcript, error, stop_reason, success per trial
canary_guid = "..."

[options.scorer]
callable = "grading/score.py:grade"  # fn(answer_text, label, ctx) returning a reward dict
primary_metric = "accuracy"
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

`eval-qa audit` auto-detects the layout (`evalqa.toml`, PhenoBench, Harbor exports, or generic Compose/public-dir/secret scanning) and prints a **9-pillar Coverage Scorecard** marking every pillar `PASS`, `FAIL`, or `UNVERIFIED` (with the exact reason it could not be checked). Missing private data never looks like a clean pass.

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
