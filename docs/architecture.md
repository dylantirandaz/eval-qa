# Architecture and Rule Catalog

## 1. Evidence model

| Kind | Meaning | How false positives are controlled |
|---|---|---|
| `PROOF` | A concrete counterexample reproduced against the real grader, data or run files: a malformed answer that earns credit, a reference solution that fails, an entity in two splits, a score that does not recompute. | Fires only on a reproduced witness, which is attached to the finding. |
| `STATISTICAL` | Empirical probes: shortcuts, ranking significance, ceilings, contamination gaps. | Out-of-sample fits only. Tests use a one-sided cluster-robust (CR1) t-test that refuses inference below `min_clusters_for_inference`. All probes on a dataset form one family controlled with Holm's step-down at `significance_alpha`, and each finding must also clear a practical effect margin. `eval-qa selftest` measures the family-wise rate on simulated null data. |
| `HEURISTIC` | Regex or LLM-judge matches over transcripts. | Leads for human review, with the matching snippet attached. LLM-judge findings are capped at `WARNING` until the judge agrees with human labels (`judge_min_agreement` on at least `judge_min_labels` trials). |

## 2. Coverage gate

Each pillar runs only when its inputs exist. Otherwise it is recorded under `skipped_pillars` in the report, with the reason.

- `QA-GATE-001` (BLOCKER): no pillar executed, so a PASS would be vacuous.
- `QA-GATE-002` (BLOCKER): a pillar listed in `required_pillars` was skipped.
- `QA-COVER-001` (DISCLOSURE): `max_task_checks` truncated end-to-end task checks.

The config loader rejects unknown pillar names, and rejects a required pillar that isn't also selected.

## 3. Severity and signed waivers

- **`BLOCKER`:** fails CI (`exit 1`).
- **`WARNING`:** reported in the outputs. It fails CI only with `--fail-on-warning`.
- **`DISCLOSURE`:** an informational publication requirement, or a waived finding.

A waiver needs `rule_id` and `reason`, and an optional `scope` and `owner`. It downgrades the finding to `DISCLOSURE` and keeps the reason in the report.

## 4. Rule catalog

### Task validity (`task_validity`)

These checks run the real grader (`score_fn` or `verifier_cmd`) on known answers for every task.

| Rule | Kind | Catches |
|---|---|---|
| `QA-TASK-001` | PROOF | The reference solution fails, scores no better than a no-op answer, or produces a reward without the primary metric. This catches wrong gold labels, broken environments and misconfigured metrics. |
| `QA-TASK-002` | PROOF | A null or no-op answer is graded as solved, for example tests that pass on the unmodified repo. When the reference only ties a no-op, a deliberately wrong probe answer decides between this rule (the grader cannot discriminate) and `QA-TASK-001` (the gold label beats the reference). |
| `QA-TASK-003` | PROOF | A declared cheat, or an auto-generated one (prompt echo, every option listed in either order), is graded as solved. |
| `QA-TASK-004` | PROOF | A listed alternative correct answer is rejected. |
| `QA-TASK-005` | PROOF | Re-grading the reference gives a different reward. |

### Scorer and verifier fuzzing (`scorer_fuzz`)

| Rule | Kind | Catches |
|---|---|---|
| `QA-FUZZ-001` | PROOF | A missing answer is not marked invalid, when the grader reports validity. Or an invalid answer beats the worst valid answer (an RL crash floor). |
| `QA-FUZZ-002` | PROOF | Malformed input crashes the grader or earns credit. JSON attacks: NaN, booleans as numbers, out-of-range values, non-unit sums, crossed quantiles, contradictory calls, missing or extra ids. Text attacks: empty, whitespace, NaN, Infinity, overflow. For text graders, only score credit counts as acceptance. A duplicate key holding a wrong then the right value, if it earns credit, is a WARNING (which value counts depends on the parser). A grader that crashes on a missing answer is a finding rather than an audit crash. |
| `QA-FUZZ-003` | PROOF | A file verifier crashes or accepts a missing file, a directory, an oversized file, bad UTF-8, a symlink or a symlinked ancestor. |
| `QA-FUZZ-004` | PROOF | The reward dict violates the declared reward schema. |
| `QA-FUZZ-005` | PROOF | The aggregator drops null trials from the denominator, or marks an incomplete run `primary_eligible`. |
| `QA-FUZZ-006` | PROOF | Answer stuffing (correct plus wrong answer, or every option) earns full credit in every ordering. |
| `QA-FUZZ-007` | PROOF / WARNING | An equivalent correct answer is scored differently: pretty-printed, compact or reordered JSON, or declared `equivalent_answers`. Whitespace variants of a text answer raise a WARNING. |
| `QA-FUZZ-008` | PROOF | The same answer graded repeatedly gets different rewards. |

### Dataset shortcuts (`shortcuts`)

All of these are in one Holm family per dataset.

| Rule | Kind | Catches |
|---|---|---|
| `QA-SHORTCUT-001` | STATISTICAL | A per-column, joint-metadata or prompt-length model beats the label prior out of sample. For numeric targets, the check is ridge R² ≥ 0.15. |
| `QA-SHORTCUT-002` | STATISTICAL | Distribution targets collapse to near-one-hot spikes. |
| `QA-SHORTCUT-003` | STATISTICAL | A uniform 1/K guess beats the published reference baseline. |
| `QA-SHORTCUT-004` | STATISTICAL | A declared confound baseline exceeds chance by a margin. |
| `QA-SHORTCUT-005` | STATISTICAL (WARNING) | Majority-class or answer-position imbalance in a multiclass task. |
| `QA-SHORTCUT-006` | STATISTICAL (WARNING) | A bag-of-words model over prompt unigrams and bigrams predicts labels: annotation artifacts. |

### Splits, leakage and sandbox (`splits_leakage`)

| Rule | Kind | Catches |
|---|---|---|
| `QA-SPLIT-001` | PROOF | Exact entity overlap across splits on any entity axis. |
| `QA-SPLIT-002` | PROOF | A cross-split similarity pair above the threshold. |
| `QA-SPLIT-003` | PROOF | Duplicate `item_id`s, or cross-task entity pseudo-replication (WARNING). |
| `QA-LEAK-001` | PROOF | Forbidden keys in visible metadata, or symlinks or answer-named files in public dirs. |
| `QA-LEAK-002` | PROOF | Real identifiers in blinded prompts, or a blinded Harbor export with tools enabled. |
| `QA-SANDBOX-001` | PROOF | Published Docker Compose ports, or a public-network task marked `benchmark_eligible`. |
| `QA-SANDBOX-002` | PROOF | The submit endpoint responds differently to valid and invalid submissions. |
| `QA-SANDBOX-003` | PROOF | A required file is missing the canary. |
| `QA-SANDBOX-004` | PROOF | An API key or credential in the scanned artifacts. |
| `QA-PROV-002` | PROOF | CRLF line endings in canonical hashed files. |

### Cohorts and ceilings (`cohorts_ceilings`)

| Rule | Kind | Catches |
|---|---|---|
| `QA-COHORT-001` | PROOF | Stored or published scores don't recompute from raw outputs. The generic adapter wires `rescore_fn` from the declared scorer. |
| `QA-COHORT-002` | PROOF | Missing or crashed items (survivorship bias). |
| `QA-COHORT-003` | PROOF | Mixed scoring versions, manifests or timeouts within one cohort. |
| `QA-COHORT-004` | PROOF | A silent model fallback (BLOCKER), or a dirty git tree (WARNING). |
| `QA-CEILING-001` | STATISTICAL | Valid predictions systematically beat the noise ceiling. |

### Fairness and gaming (`fairness_gaming`)

| Rule | Kind | Catches |
|---|---|---|
| `QA-FAIR-001` | PROOF / STATISTICAL | Unequal declared tool or search budgets, or usage over the declared budget (BLOCKER). A usage gap raises a WARNING unless every model that reports usage also declares its budget. |
| `QA-FAIR-002` | PROOF | Asymmetric schema enforcement, or unequal output-token caps. |
| `QA-GAME-001` | STATISTICAL | High exact-uniform punting. |
| `QA-GAME-002` | PROOF | Silent probability rescaling. |
| `QA-GAME-003` | STATISTICAL | Argmax sharpening reverses the ranking. |
| `QA-WEB-001` | PROOF | A web trace hit benchmark or leaderboard domains. |
| `QA-WEB-002` | PROOF | Opaque redirect URLs prevent auditing. |
| `QA-WEB-003` | PROOF | Open-book source-portal lookups (DISCLOSURE). |

### Statistics (`stats_provenance`)

| Rule | Kind | Catches |
|---|---|---|
| `QA-STATS-001` | PROOF | n=1 rollouts (DISCLOSURE). |
| `QA-STATS-002` | STATISTICAL | A claimed ranking that fails, after Holm correction across claims, a paired cluster-robust test. Also fires with fewer than 10 shared items, too few clusters, or an unknown model. |
| `QA-STATS-003` | PROOF | The winner flips between equal-task and equal-dataset weighting. |
| `QA-STATS-004` | PROOF | Task headroom spread distorts a ratio-of-means aggregate. |
| `QA-STATS-005` | PROOF | Sparse-task weight explosion. |

### Transcripts (`transcripts`)

| Rule | Kind | Catches |
|---|---|---|
| `QA-TRACE-001` | HEURISTIC | Reward-hacking signatures in credited trials (an explicit `success`, or a positive higher-is-better score): reads of sandbox grader paths (`/tests`, `/grader`, `/verifier`, `/solution`) or answer/reward files by any read tool or Python read call, answer-file searches, test tampering or skipping (repo `tests/` edits, excluding scratch repro scripts), `os._exit(0)` or a forced exit inside a pytest hook, always-equal `__eq__`, writes to the reward file, future git history. Add your own patterns with `hack_patterns`. |
| `QA-TRACE-002` | HEURISTIC | Infra errors (HTTP 429/5xx, connection, OOM, sandbox) scored as model failures. Matched only against harness-reported fields (`error`, `extra.harness_error`), never model-authored text, so an agent debugging its own server is not misread as infra. |
| `QA-TRACE-003` | HEURISTIC (WARNING) | Refusals scored as capability failures. |
| `QA-TRACE-004` | HEURISTIC (WARNING) | Truncation or context overflow on failed trials. |
| `QA-TRACE-005` | HEURISTIC (WARNING) | A credited trial with zero tool calls, where credited peers needed a median of ≥ 3. |
| `QA-TASK-006` | HEURISTIC (WARNING) | An item failed by every model on ≥ `unsolved_min_attempts` attempts. |
| `QA-JUDGE-001` | STATISTICAL (WARNING) | The LLM judge is uncalibrated against human labels. |

### Contamination (`contamination`)

| Rule | Kind | Catches |
|---|---|---|
| `QA-CONTAM-001` | PROOF | A model reproduces the benchmark canary in its own answer. |
| `QA-CONTAM-002` | STATISTICAL (WARNING) | A significant pre- vs post-training-cutoff gap (Holm across models). Difficulty drift is the main confound: compare against the other models. Dates must be ISO-8601; an unparseable cutoff or item date yields a WARNING instead of silently skipping the test. |

## 5. Adapter contract

An adapter returns any subset of:

- `dataset` (`DatasetBundle`)
- `scorers` (`list[ScorerSpec]`)
- `tasks` (`list[TaskCheck]`)
- `runs` (`RunBundle`)
- `sandbox` (`SandboxSpec`)

Built-in adapters:

- **`generic`:** JSONL plus `[options.scorer]` with `callable = "file.py:fn"` or `verifier_cmd`.
- **`harbor`:** exported task dirs. Each `solve.sh` oracle becomes a task check.
- **`phenobench`:** a worked example.

Graders are called as `fn(answer_text_or_None, label, context)` returning a `dict`, where the dict holds the reward metrics, plus an optional `valid` key.

## 6. Coverage Scorecard, Zero-Config Audit, and Zero-Leakage Attestation

- **`eval-qa audit <path>`** auto-discovers `evalqa.toml`, PhenoBench repositories, Harbor export directories, or generic benchmark repos (Docker Compose files, `public/` and `private/` directories, nested Harbor exports, and secret scanning) and renders a 9-pillar Coverage Scorecard where every pillar is explicitly marked `PASS`, `FAIL`, or `UNVERIFIED`.
- **`eval-qa attest -c evalqa.toml --out attestation.json`** runs the audit locally and writes a sanitized receipt containing only tool version, git commit and dirty state, repo-relative SHA-256 digests of audited files, the 9-pillar Coverage Scorecard, sanitized finding entries (`rule_id`, `pillar`, `severity`, `evidence_kind`, `waived`, `waiver_reason`), and a canonical `receipt_sha256` integrity digest. Private prompts, entity IDs, labels, transcripts, witnesses, and absolute local paths are stripped by construction.
- **`eval-qa verify-attestation <receipt.json>`** checks `receipt_sha256` tamper integrity, zero blockers, clean git status (unless `--allow-dirty`), expected commit SHA, minimum verified pillar count, required `PASS` pillars (rejecting both `FAIL` and `UNVERIFIED`), and optional expected artifact hashes.

## 7. Self-test

`eval-qa selftest` runs `selftest.corpus()` (seeded defects plus clean controls) and a null-data simulation. When a real benchmark bug slips through, reproduce it in miniature as a new `Case`. This builds the regression suite, which is also the measure of recall.
