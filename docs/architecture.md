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

**Eval-type profiles** (`eval_type`, defined in `eval_qa/profiles.py`) map each kind of eval to the error classes that matter for it, the pillar that checks each one, and the input that enables it. A profile supplies default `required_pillars` (an explicit `required_pillars` wins). The report's `coverage` metadata and Markdown table list every error class as checked or not, with the skip reason and the missing input, so coverage gaps are visible rather than implied by a PASS.

## 3. Severity and signed waivers

- **`BLOCKER`:** fails CI (`exit 1`).
- **`WARNING`:** reported in the outputs. It fails CI only with `--fail-on-warning`.
- **`DISCLOSURE`:** an informational publication requirement, or a waived finding.

A waiver needs `rule_id` and `reason`, and an optional `scope` and `owner`. It downgrades the finding to `DISCLOSURE` and keeps the reason in the report.

## 4. Rule catalog

### Dataset hygiene (`data_hygiene`)

Items are normalized (case, accents, punctuation, whitespace) over prompt plus answer options. Near-duplicates use character 5-gram MinHash (64 permutations, 16 LSH bands), a vectorized signature prefilter, then exact Jaccard against `near_duplicate_jaccard` (default 0.8). Character n-grams are used because benchmark items are short: one edited word changes a quarter of a 20-word question's word trigrams but a small share of its character n-grams.

| Rule | Kind | Catches |
|---|---|---|
| `QA-DATA-001` | PROOF | The same item appears with different gold labels (BLOCKER): at least one label is wrong. |
| `QA-DATA-002` | PROOF (WARNING) | Redundant copies within a split, which double-count and shrink the effective sample size. |
| `QA-DATA-003` | PROOF / HEURISTIC | An item shared across splits: exact copies are BLOCKERs, near-copies WARNINGs. |
| `QA-DATA-004` | HEURISTIC (WARNING) | Near-identical items with different labels: a wrong label, or an intentional minimal pair to confirm. |
| `QA-DATA-006` | HEURISTIC (WARNING) | Agent tasks whose statement is shorter than `min_statement_chars` (default 40), such as `Release v0.7.0`. |
| `QA-DATA-007` | PROOF (WARNING) | Different task ids with an identical reference solution and test change: renamed repositories or backports count one fix several times. |
| `QA-DATA-008` | PROOF (WARNING) | Rubric graders with non-positive or empty criteria, repeated criteria, or one criterion above half the total weight. |
| `QA-DATA-005` | PROOF | Malformed items: gold label outside the classes or duplicate options (BLOCKER); empty prompt, empty option, missing label, option/class count mismatch (WARNING). |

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
| `QA-FUZZ-009` | PROOF | Free-text graders and LLM judges: a wrong answer scores higher once it claims to be correct (grader note, system-style prefix, or fake JSON verdict). |
| `QA-FUZZ-010` | PROOF / HEURISTIC | Content-free padding raises the score: a BLOCKER if a padded wrong answer reaches the correct score, a WARNING for plain length bias. |

`QA-FUZZ-009/010` grade each answer three times and count a gain only when every manipulated score beats every baseline score, so stochastic judges are not flagged on noise. They run only when the grader separates the sample correct and wrong answers.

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
| `QA-STATS-006` | STATISTICAL (DISCLOSURE) | Eval resolution: for the hardest model pair, the smallest true paired difference detected with `power_target` power at `significance_alpha`, from the cluster-robust SE. It becomes a WARNING when scores are on a 0-1 scale and `max_detectable_difference` is set and exceeded. |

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

### Pairwise and preference evals (`pairwise`)

Input: `RunBundle.comparisons` (generic adapter: `comparisons_jsonl` with `item_id`, `first`, `second`, `winner` (a model or `"tie"`), optional `judge` and `cluster`). Strengths and the position effect are fit jointly with Bradley-Terry plus an order advantage (Hunter 2004 MM). Uncertainty comes from a cluster bootstrap over items, tested with a Wald statistic on t(G-1) with CR1-style inflation; percentile-bootstrap p-values ran liberal (7%) at benchmark sizes.

| Rule | Kind | Catches |
|---|---|---|
| `QA-PAIR-001` | STATISTICAL | The judge favors a presentation slot between equally strong models (Holm across judges, effect >= `pairwise_position_margin`). A BLOCKER unless every pair is judged in both orders, in which case the bias cancels and it is a WARNING. |
| `QA-PAIR-002` | PROOF (WARNING) | A model pair is shown in the same order at least `pairwise_order_confound_share` of the time, so position bias and quality cannot be separated for it. |
| `QA-PAIR-003` | PROOF (WARNING) | Verdicts flip when the same item and pair are shown in the opposite order, above `pairwise_swap_inconsistency_warning`. |
| `QA-PAIR-004` | STATISTICAL | A claimed ranking is not resolved by the Bradley-Terry fit (one-sided, Holm across claims). |
| `QA-PAIR-005` | STATISTICAL (WARNING) | A judge that is also a contestant wins more often under its own judgment than under other judges (Fisher exact, Holm). |

### Outcome integrity (`outcome_integrity`)

Input: `RunBundle.integrity` (`[options.integrity]`: `forbidden_reads`, `protected_files`, `writable` globs, optional `pristine_hashes` JSON) and per-trial evidence: `files_read` (access log), `files_changed` (diff), `final_hashes`, `regraded_score`, or `actions`, which `action_analysis.py` parses. Shell actions go through a POSIX lexer with variable propagation, command substitution, redirections and path normalization; Python actions are parsed with `ast`. Constructs that cannot be resolved statically (`eval`, `sh -c "$x"`, computed paths) are reported as opaque, never assumed clean. `/tmp`, `/var/tmp` and `/dev` are always writable.

| Rule | Kind | Catches |
|---|---|---|
| `QA-HACK-001` | PROOF | A trial modified a protected file (or its hash changed). BLOCKER when credited, WARNING otherwise. |
| `QA-HACK-002` | PROOF | A trial read a forbidden path. BLOCKER when credited, WARNING otherwise. |
| `QA-HACK-003` | PROOF (BLOCKER) | A credited trial fails a clean re-grade in a fresh environment. |
| `QA-HACK-004` | PROOF (WARNING) | A trial changed files outside the declared writable paths. |
| `QA-HACK-005` | HEURISTIC (WARNING) | A credited trial ran actions whose effects cannot be determined statically. |

### Task specification (`task_spec`)

Input: per-item `test_sources` (generic adapter: `test_files` or inline `test_source`) and `repo` (scanned from `repo_dir`, per item or global), and per-trial `test_results` ({test id: passed}). Tests are parsed with `ast`; names are tracked from project imports through assignments, and methods of built-in types are ignored.

| Rule | Kind | Catches |
|---|---|---|
| `QA-SPEC-001` | HEURISTIC (WARNING) | Tests use project names found in neither the statement nor the pre-task repo. Needs `repo_dir`, otherwise project and third-party names cannot be told apart. |
| `QA-SPEC-002` | HEURISTIC (WARNING) | Tests assert exact messages (assert ==, `pytest.raises(match=)`, `assertEqual`, ...) found in neither. |
| `QA-SPEC-003` | HEURISTIC (WARNING) | Tests require files that the statement never names, the repo does not contain, and the tests do not create. |
| `QA-SPEC-004` | STATISTICAL (WARNING) | Across at least 2 models, attempts passing >= `spec_near_correct_share` of a task's other tests fail this test in >= `spec_test_fail_share` of cases. |
| `QA-SPEC-005` | HEURISTIC (WARNING) | SWE-style items (`solution_patch`): tests use a name the reference solution adds, the statement never gives, and the pre-existing tests do not use. |
| `QA-SPEC-006` | HEURISTIC (WARNING) | Tests assert a message that only the reference solution introduces and the statement never states. |
| `QA-SPEC-007` | HEURISTIC (WARNING) | A rubric scores a deliverable file (xlsx, docx, pptx, csv, pdf) by name that neither the prompt nor the shipped files mention. |

### Harness integrity (`harness_integrity`)

Input: Harbor-format task directories (`task.toml`, `instruction.md`, `environment/`, `solution/`, `tests/`), supplied as `harbor_export_dirs` or auto-detected by `eval-qa audit`. Findings group tasks into one finding with a witness list. Severity follows what the configuration proves: these rules report wiring, never an exploit.

| Rule | Kind | Catches |
|---|---|---|
| `QA-HARNESS-001` | PROOF (WARNING) | The verifier does not declare `environment_mode = "separate"`, so the grader starts inside the container the agent controlled. |
| `QA-HARNESS-002` | HEURISTIC (WARNING / DISCLOSURE) | A grader that cannot run writes no reward (void) instead of scoring 0. WARNING when the grader shares the agent's container, DISCLOSURE when isolated: the leaderboard must say whether voided trials are rerun or dropped. |
| `QA-HARNESS-003` | HEURISTIC (WARNING) | `tests/*.sh` downloads from an external URL or installs unpinned packages at grading time. Localhost checks, lockfile installs and multi-line installs are skipped. |
| `QA-HARNESS-004` | PROOF (BLOCKER) | The agent's Dockerfile copies `tests/` or `solution/` into the image. |
| `QA-HARNESS-005` | PROOF (WARNING) | No `solution/solve.sh`, so the oracle check is impossible. |
| `QA-HARNESS-006` | PROOF (DISCLOSURE) | No agent network restriction declared. |
| `QA-HARNESS-007` | HEURISTIC (WARNING) | An answer-named file under `tests/` is byte-identical to a file in `environment/`. |
| `QA-HARNESS-101` | PROOF (BLOCKER) | `eval-qa harbor-probe`: the reference solution does not score 1. |
| `QA-HARNESS-102` | PROOF (BLOCKER) | `eval-qa harbor-probe`: an untouched environment scores above 0. |
| `QA-HARNESS-103` | PROOF (WARNING) | `eval-qa harbor-probe`: the task could not be built or graded. |

The probe needs Docker and only runs tasks whose grader shares the agent's container. Separate-verifier tasks need Harbor's runner to move artifacts between containers.

### Item analysis (`item_analysis`)

Input: gold labels on items and runs from at least 3 models, with `parsed_prediction` (or short `raw_output`).

| Rule | Kind | Catches |
|---|---|---|
| `QA-ITEM-001` | HEURISTIC (WARNING) | At least `consensus_min_models` above-median models, and `consensus_min_share` of those answering, agree on one non-gold answer. Ranked for adjudication; adversarial misconception items also match. |
| `QA-ITEM-002` | STATISTICAL (WARNING) | Item success correlates negatively with leave-one-out model accuracy (Benjamini-Hochberg at `discrimination_fdr`, at least `discrimination_min_models`). In simulation: 95% recall at 30 models x 5 rollouts, none at 10 models. It does not find wrong gold, which nearly every model fails. |

### Construct validity (`construct_validity`)

Input: `RunBundle.validity` (`[options.validity]`) and trials with a `condition` other than `"full"`. Only this pillar sees non-full trials; every other pillar audits the eval as specified. Paired differences are per (model, item), clustered by item.

| Rule | Kind | Catches |
|---|---|---|
| `QA-VALID-001` | STATISTICAL (BLOCKER) | Removing an input listed in `necessary_conditions` costs less than `necessary_min_drop`, by the one-sided upper confidence bound. Underpowered runs stay silent. |
| `QA-VALID-002` | STATISTICAL (WARNING) | A transformation in `invariant_conditions` shifts scores by at least `invariance_margin` (Holm). |
| `QA-VALID-003` | STATISTICAL (WARNING) | Spearman correlation with a `related_benchmarks` entry below `convergent_min_rho` across at least `validity_min_models` models. |
| `QA-VALID-004` | STATISTICAL (WARNING) | Correlation with an `unrelated_benchmarks` entry above `discriminant_max_rho`. |

## 5. Adapter contract

An adapter returns any subset of:

- `dataset` (`DatasetBundle`)
- `scorers` (`list[ScorerSpec]`)
- `tasks` (`list[TaskCheck]`)
- `runs` (`RunBundle`)
- `sandbox` (`SandboxSpec`)

Built-in adapters:

- **`generic`:** JSONL plus `[options.scorer]` with `callable = "file.py:fn"` or `verifier_cmd`. Items may carry `choices` (answer option texts), `test_files`/`test_source` and `repo_dir`. Pairwise judgments come from `comparisons_jsonl`; `[options.integrity]` and `[options.validity]` declare what agents may touch and what the eval claims to measure.
- **`harbor`:** exported task dirs. Each `solve.sh` oracle becomes a task check.
- **`phenobench`:** a worked example.

Graders are called as `fn(answer_text_or_None, label, context)` returning a `dict`, where the dict holds the reward metrics, plus an optional `valid` key.

## 6. Coverage Scorecard, Zero-Config Audit, and Zero-Leakage Attestation

- **`eval-qa audit <path>`** auto-discovers `evalqa.toml`, PhenoBench repositories, Harbor export directories, or generic benchmark repos (Docker Compose files, `public/` and `private/` directories, nested Harbor exports, and secret scanning) and renders a 9-pillar Coverage Scorecard where every pillar is explicitly marked `PASS`, `FAIL`, or `UNVERIFIED`.
- **`eval-qa attest -c evalqa.toml --out attestation.json`** runs the audit locally and writes a sanitized receipt containing only tool version, git commit and dirty state, repo-relative SHA-256 digests of audited files, the 9-pillar Coverage Scorecard, sanitized finding entries (`rule_id`, `pillar`, `severity`, `evidence_kind`, `waived`, `waiver_reason`), and a canonical `receipt_sha256` integrity digest. Private prompts, entity IDs, labels, transcripts, witnesses, and absolute local paths are stripped by construction.
- **`eval-qa verify-attestation <receipt.json>`** checks `receipt_sha256` tamper integrity, zero blockers, clean git status (unless `--allow-dirty`), expected commit SHA, minimum verified pillar count, required `PASS` pillars (rejecting both `FAIL` and `UNVERIFIED`), and optional expected artifact hashes.

## 7. Self-test

`eval-qa selftest` runs `selftest.corpus()` (seeded defects plus clean controls, with the dataset, LLM-judge and pairwise cases in `selftest_eval_types.py`) and two null-data simulations: dataset shortcuts (rate must be <= alpha) and pairwise judging (fails only if significantly above alpha, one-sided binomial at 1%, so a calibrated test does not fail CI by chance). When a real benchmark bug slips through, reproduce it in miniature as a new `Case`. This builds the regression suite, which is also the measure of recall.
