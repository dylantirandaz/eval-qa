# Architecture and Rule Catalog

## 1. Two-Tier Evidence Model (Zero-FP Discipline)

`eval-qa` separates findings into two evidence kinds so strictness does not create noisy CI failures:

- **`PROOF` (deterministic, 0% false positive rate):** Every finding is backed by a concrete counterexample (a malformed payload accepted as valid, a sandbox symlink read as valid, an exact entity ID appearing in both dev and test, a stored score differing from recomputation, a mixed scoring version, or an oracle response difference).
- **`STATISTICAL` (calibrated CI + effect-size floor):** Empirical probes (metadata shortcuts, ceiling exceedance, ranking significance, sharpening sensitivity, query budget ratio) require both statistical significance (cluster-aware 95% bootstrap CI or exact binomial CI excluding null) and a minimum practical effect margin configured in `evalqa.toml`.

## 2. Severity Levels and Signed Waivers

- **`BLOCKER`:** Fails CI (`exit 1`). Reserved for proven integrity, leakage, RL reward-hacking, or statistically significant shortcut/ranking failures.
- **`WARNING`:** Logged in Markdown/JSON/SARIF; fails CI only when `--fail-on-warning` is enabled.
- **`DISCLOSURE`:** Informational publication requirement (for example, `n = 1` rollouts, open-book source-portal retrieval rate, or an explicitly waived rule).

Waivers in `evalqa.toml` require `rule_id` and `reason` and downgrade matching findings to `DISCLOSURE` with the waiver reason preserved in the report.

## 3. Rule Catalog

| Rule ID | Pillar | Kind | What it catches |
|---|---|---|---|
| `QA-FUZZ-001` | `scorer_fuzz` | `PROOF` | Invalid/missing answer not marked `valid=0`, or invalid score beats worst valid answer (RL crash floor) |
| `QA-FUZZ-002` | `scorer_fuzz` | `PROOF` | Scorer crashes or accepts malformed mutations (duplicate JSON keys, `NaN`, booleans, silent rescaling, crossed quantiles, contradictory binary calls) |
| `QA-FUZZ-003` | `scorer_fuzz` | `PROOF` | File verifier crashes or accepts missing file, directory, >1 MiB file, bad UTF-8, symlink, or symlinked ancestor directory |
| `QA-FUZZ-004` | `scorer_fuzz` | `PROOF` | Emitted reward dict violates declared `reward.schema.json` |
| `QA-FUZZ-005` | `scorer_fuzz` | `PROOF` | Aggregator drops `null`/crashed trials from denominator or marks incomplete/invalid run `primary_eligible=true` |
| `QA-SHORTCUT-001` | `shortcuts` | `STATISTICAL` | Out-of-sample content-agnostic metadata or prompt-length model beats prior with 95% CI above zero and effect above threshold |
| `QA-SHORTCUT-002` | `shortcuts` | `STATISTICAL` | Selection-bias spikiness collapses distribution task to near-1-hot spikes |
| `QA-SHORTCUT-003` | `shortcuts` | `STATISTICAL` | Zero-knowledge uniform (`1/K`) beats published reference baseline |
| `QA-SHORTCUT-004` | `shortcuts` | `STATISTICAL` | Declared confound baseline exceeds chance above margin |
| `QA-SPLIT-001` | `splits_leakage` | `PROOF` | Exact entity overlap across `train`/`dev`/`test` splits on any entity axis |
| `QA-SPLIT-002` | `splits_leakage` | `PROOF` | Cross-split similarity pair exceeds threshold (e.g. Tanimoto, target Jaccard, sequence identity) |
| `QA-SPLIT-003` | `splits_leakage` | `PROOF` | Duplicate `item_id`s or cross-task entity pseudo-replication below unique-entity ratio |
| `QA-LEAK-001` | `splits_leakage` | `PROOF` | Forbidden outcome keys in visible metadata, symlinks in `public/`, or answer-named files in `public/` |
| `QA-LEAK-002` | `splits_leakage` | `PROOF` | Real IDs inside blinded prompts or blinded Harbor container export with `tools=true` |
| `QA-SANDBOX-001` | `splits_leakage` | `PROOF` | Docker Compose published host ports or public-network Harbor task marked `benchmark_eligible=true` |
| `QA-SANDBOX-002` | `splits_leakage` | `PROOF` | Submit endpoint returns different status/body for valid, duplicate, and invalid submissions |
| `QA-SANDBOX-003` | `splits_leakage` | `PROOF` | Missing benchmark canary string in required exported files |
| `QA-SANDBOX-004` | `splits_leakage` | `PROOF` | High-precision API key or credential detected in scanned artifacts |
| `QA-PROV-002` | `splits_leakage` | `PROOF` | Windows CRLF line endings in canonical hashed dataset files |
| `QA-COHORT-001` | `cohorts_ceilings` | `PROOF` | Stored or published leaderboard scores fail recomputation parity from raw model outputs |
| `QA-COHORT-002` | `cohorts_ceilings` | `PROOF` | Missing or crashed items create incomplete coverage / survivorship bias |
| `QA-COHORT-003` | `cohorts_ceilings` | `PROOF` | Mixed scoring versions, manifest hashes, or unequal timeout budgets within one cohort |
| `QA-COHORT-004` | `cohorts_ceilings` | `PROOF` | Dirty git working tree (`WARNING`) or silent `resolved_model != requested_model` fallback (`BLOCKER`) |
| `QA-CEILING-001` | `cohorts_ceilings` | `STATISTICAL` | Valid predictions systematically beat declared replicate/noise ceiling |
| `QA-FAIR-001` | `fairness_gaming` | `STATISTICAL` | Cross-model search query or tool call budget asymmetry exceeds threshold ratio |
| `QA-FAIR-002` | `fairness_gaming` | `PROOF` | Asymmetric structured-output schema enforcement or unequal `max_output_tokens` across models |
| `QA-GAME-001` | `fairness_gaming` | `STATISTICAL` | High exact-uniform (`1/K`) punting rate |
| `QA-GAME-002` | `fairness_gaming` | `PROOF` | Silent probability rescaling accepted on off-sum raw responses |
| `QA-GAME-003` | `fairness_gaming` | `STATISTICAL` | Post-hoc argmax sharpening reverses leaderboard rankings |
| `QA-WEB-001` | `fairness_gaming` | `PROOF` | Self-contamination: web trace fetched benchmark/leaderboard domain |
| `QA-WEB-002` | `fairness_gaming` | `PROOF` | High fraction of opaque redirect URLs preventing leakage audits |
| `QA-WEB-003` | `fairness_gaming` | `PROOF` | High open-book source-portal lookup rate (`DISCLOSURE`) |
| `QA-STATS-001` | `stats_provenance` | `PROOF` | Single rollout (`n = 1`) disclosure |
| `QA-STATS-002` | `stats_provenance` | `STATISTICAL` | Claimed model ranking fails 95% cluster-aware paired bootstrap significance |
| `QA-STATS-003` | `stats_provenance` | `PROOF` | Top-ranked model flips between equal-task and equal-dataset weighting |
| `QA-STATS-004` | `stats_provenance` | `PROOF` | Large task headroom spread that skews ratio-of-means aggregation |
| `QA-STATS-005` | `stats_provenance` | `PROOF` | Severe task sample-count imbalance inflating sparse-task macro weight |

## 4. Harness-Agnostic Adapter Contract

Built-in adapters (`generic`, `harbor`, `phenobench`) map any benchmark into four optional dataclasses (`DatasetBundle`, `list[ScorerSpec]`, `RunBundle`, `SandboxSpec`). Adding support for a new benchmark harness requires implementing one loader function returning any subset of those four objects, or simply exporting standard JSONL via the `generic` adapter.
