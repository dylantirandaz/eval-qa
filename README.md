# eval-qa

**Harness-agnostic forensic QA and CI gate for AI benchmarks and RL evaluation environments.**

`eval-qa` catches scorer loopholes, RL crash-floor hacks, metadata shortcuts, relational split leaks, cohort mixing, provider elicitation asymmetry, and statistical overclaims before a benchmark is frozen or published. It works across any runner (custom Python, Harbor, API evals, or multi-container cyber/SWE sandboxes) through a small canonical schema.

## Six QA pillars

1. **Adversarial scorer, verifier, and aggregator fuzzer (`scorer_fuzz`):** Feeds malformed JSON, duplicate keys, `NaN`/`Infinity`, booleans as numbers, out-of-range values, non-unit probability sums (silent rescaling), crossed quantiles, contradictory binary calls, symlinks, symlinked ancestor directories, directories, oversized files, and `null`/crashed trials directly into your real scorer and verifier. Proves every invalid/crash path is strictly worse than valid answers and that denominators never shrink.
2. **Dataset shortcuts, selection bias, and baseline dominance (`shortcuts`):** Fits strictly out-of-sample (dev-to-test or cluster-grouped 5-fold CV) content-agnostic models on all non-allowed visible metadata and prompt length. Flags only when both the 95% cluster-bootstrap lower bound exceeds zero and the effect exceeds a calibrated margin (suppressing random-noise false positives). Also flags 1-hot selection-bias spikiness and weak reference baselines beaten by uniform (`1/K`).
3. **Relational splits, leakage, and sandbox hygiene (`splits_leakage`):** Checks multi-axis entity overlap across splits, cross-split similarity thresholds, duplicate IDs, cross-task entity pseudo-replication, forbidden private keys/files in public dirs, CRLF line endings in hashed files, blinding leaks (including container tools mounted under `--blind`), published Docker Compose host ports, non-oracle submit endpoints, missing canaries, and API keys.
4. **Cohort integrity, score recompute parity, and ceiling validity (`cohorts_ceilings`):** Verifies raw responses recompute to stored scores and published leaderboards, flags missing-item survivorship bias, catches mixed scoring versions, manifests, or timeout budgets, catches silent model fallbacks, and flags replicate/noise ceilings systematically exceeded by valid predictions.
5. **Multi-model elicitation fairness and prediction gaming (`fairness_gaming`):** Detects query/tool budget asymmetry, uneven structured-output schema enforcement, unequal token caps, high exact-uniform punting rates, silent probability rescaling, post-hoc argmax sharpening rank flips, self-contamination in web traces, opaque redirect URLs, and open-book source-portal lookups.
6. **Statistical rigor and aggregation sensitivity (`stats_provenance`):** Tests claimed rankings with cluster-aware 95% paired bootstrap CIs, detects rank flips between equal-task and equal-dataset weighting, flags ratio-of-means headroom distortion and sparse-task weight explosion, and discloses `n = 1` single-rollout runs.

## Quickstart

```bash
pip install -e .

# Create a starter evalqa.toml in any benchmark repo
eval-qa init

# Run deterministic + statistical CI gate (exits non-zero on BLOCKERs)
eval-qa check -c evalqa.toml --json-out report.json --md-out report.md --sarif-out report.sarif

# Generate a prioritized remediation plan (or optionally draft patches with --llm)
eval-qa propose report.json
eval-qa propose report.json --llm --model anthropic/claude-sonnet-4-5
```

## GitHub Actions CI usage

```yaml
- uses: ./eval-qa
  with:
    config: evalqa.toml
    sarif-out: eval-qa-report.sarif
```

## Design guarantees

- **Zero false positives on deterministic proofs:** Pillar 1, Pillar 3, and parity checks run against real inputs and fail only on reproduced counterexamples.
- **Calibrated statistical probes:** Shortcut, ceiling, and ranking probes require both 95% CI significance and a minimum effect margin.
- **Signed waivers, never silent suppression:** Intentional benchmark trade-offs (for example, an open-book web upper-bound track) can be waived in `evalqa.toml` with a mandatory `reason` and `owner`, converting them into logged `DISCLOSURE` entries.

See [docs/architecture.md](docs/architecture.md) for the full rule catalog and adapter contract.
