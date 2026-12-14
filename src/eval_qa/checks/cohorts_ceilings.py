"""Pillar 4: Score recompute parity, cohort integrity, survivorship bias, and ceiling validity."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.stats import binomtest

from eval_qa.config import Thresholds
from eval_qa.schema import EvidenceKind, Finding, RunBundle, Severity, TrialRecord


def audit_cohorts_and_ceilings(runs: RunBundle | None, thresholds: Thresholds) -> list[Finding]:
    if runs is None or not runs.trials:
        return []
    findings: list[Finding] = []
    by_model: dict[str, list[TrialRecord]] = defaultdict(list)
    for tr in runs.trials:
        by_model[tr.model].append(tr)

    # 1. Score recompute parity (raw response -> recomputed score == stored score)
    if runs.rescore_fn is not None:
        mismatches = []
        for tr in runs.trials:
            if tr.score is None:
                continue
            try:
                recomputed = runs.rescore_fn(tr)
            except LookupError:
                continue  # rescorer has no ground truth for this item; nothing to compare
            if (
                recomputed is None
                or abs(float(recomputed) - float(tr.score)) > thresholds.recompute_tolerance
            ):
                mismatches.append(
                    {
                        "model": tr.model,
                        "item_id": tr.item_id,
                        "stored": tr.score,
                        "recomputed": recomputed,
                    }
                )
        if mismatches:
            findings.append(
                Finding(
                    rule_id="QA-COHORT-001",
                    pillar="cohorts_ceilings",
                    severity=Severity.BLOCKER,
                    evidence_kind=EvidenceKind.PROOF,
                    title="Stored scores disagree with recomputed scores from raw model outputs",
                    summary=(
                        f"{len(mismatches)} trial(s) failed score recomputation parity "
                        f"(tolerance={thresholds.recompute_tolerance})."
                    ),
                    remediation="Recompute all stored scores deterministically from raw outputs using the pinned scorer.",
                    scope=runs.name,
                    metrics={"mismatches": len(mismatches)},
                    witness={"sample": mismatches[:5]},
                )
            )

    # 2. Published leaderboard score vs recomputed all-item runner score parity
    if runs.published_scores:
        pub_drifts = []
        for model, pub_val in sorted(runs.published_scores.items()):
            trs = by_model.get(model, [])
            scored = [tr.score for tr in trs if tr.score is not None]
            if not scored:
                pub_drifts.append({"model": model, "published": pub_val, "recomputed": None})
                continue
            mean_val = float(np.mean(scored))
            if abs(mean_val - float(pub_val)) > 1e-3:
                pub_drifts.append(
                    {
                        "model": model,
                        "published": round(float(pub_val), 6),
                        "recomputed": round(mean_val, 6),
                    }
                )
        if pub_drifts:
            findings.append(
                Finding(
                    rule_id="QA-COHORT-001",
                    pillar="cohorts_ceilings",
                    severity=Severity.BLOCKER,
                    evidence_kind=EvidenceKind.PROOF,
                    title="Published leaderboard scores diverge from raw run files",
                    summary=(
                        f"{len(pub_drifts)} model(s) have published leaderboard scores that cannot be "
                        "reproduced from the saved run trials."
                    ),
                    remediation="Regenerate leaderboard/site JSONs directly from raw trial records using the exact same penalty/denominator rule as the runner.",
                    scope=runs.name,
                    witness={"drifts": pub_drifts[:10]},
                )
            )

    # 3. Missing-item completeness & survivorship bias check
    expected = runs.expected_item_ids or {tr.item_id for tr in runs.trials}
    item_peer_scores: dict[str, list[float]] = defaultdict(list)
    for tr in runs.trials:
        if tr.score is not None and not tr.missing and not tr.crashed:
            item_peer_scores[tr.item_id].append(float(tr.score))

    for model, trs in sorted(by_model.items()):
        present_ids = {
            tr.item_id for tr in trs if not tr.missing and not tr.crashed and tr.score is not None
        }
        missing_ids = sorted(expected - present_ids)
        if missing_ids:
            # Check whether missing items were harder than present items across peer models
            miss_peer = [
                float(np.mean(item_peer_scores[i])) for i in missing_ids if item_peer_scores[i]
            ]
            pres_peer = [
                float(np.mean(item_peer_scores[i])) for i in present_ids if item_peer_scores[i]
            ]
            harder = False
            if miss_peer and pres_peer:
                m_mean, p_mean = float(np.mean(miss_peer)), float(np.mean(pres_peer))
                harder = (m_mean < p_mean) if runs.higher_is_better else (m_mean > p_mean)
            findings.append(
                Finding(
                    rule_id="QA-COHORT-002",
                    pillar="cohorts_ceilings",
                    severity=Severity.BLOCKER,
                    evidence_kind=EvidenceKind.PROOF,
                    title=f"Incomplete item coverage / missing predictions for {model}",
                    summary=(
                        f"Model {model!r} is missing or crashed on {len(missing_ids)}/{len(expected)} "
                        f"expected items"
                        + (
                            f" (peer mean score on missed items={np.mean(miss_peer):.4f} vs present={np.mean(pres_peer):.4f}; "
                            "dropping them causes survivorship bias)."
                            if harder
                            else "."
                        )
                    ),
                    remediation=(
                        "Score every scheduled item with worst-case failure penalties and never drop missing "
                        "items or sub-threshold tasks from primary leaderboard averages."
                    ),
                    scope=f"{runs.name}:{model}",
                    metrics={
                        "missing_items": len(missing_ids),
                        "expected_items": len(expected),
                        "peer_mean_missed": round(float(np.mean(miss_peer)), 4)
                        if miss_peer
                        else None,
                        "peer_mean_present": round(float(np.mean(pres_peer)), 4)
                        if pres_peer
                        else None,
                    },
                    witness={"sample_missing": missing_ids[:10]},
                )
            )

    # 4. Cohort mixing (scoring versions, manifests, timeouts, dirty trees, silent model fallback)
    scoring_versions = {tr.scoring_version for tr in runs.trials if tr.scoring_version is not None}
    if len(scoring_versions) > 1:
        findings.append(
            Finding(
                rule_id="QA-COHORT-003",
                pillar="cohorts_ceilings",
                severity=Severity.BLOCKER,
                evidence_kind=EvidenceKind.PROOF,
                title="Mixed scoring versions inside the same benchmark cohort",
                summary=f"Run bundle mixes {len(scoring_versions)} scoring versions: {sorted(scoring_versions)}.",
                remediation="Keep scoring cohorts strictly separated; never pool v1/v2/v3 scores in one standings table.",
                scope=runs.name,
                metrics={"scoring_versions": sorted(scoring_versions)},
            )
        )

    manifests = {tr.manifest_sha256 for tr in runs.trials if tr.manifest_sha256 is not None}
    if len(manifests) > 1:
        findings.append(
            Finding(
                rule_id="QA-COHORT-003",
                pillar="cohorts_ceilings",
                severity=Severity.BLOCKER,
                evidence_kind=EvidenceKind.PROOF,
                title="Mixed dataset manifest hashes inside the same benchmark cohort",
                summary=f"Run bundle mixes {len(manifests)} distinct manifest_sha256 values.",
                remediation="Re-run or filter to a single frozen manifest_sha256 before comparing models.",
                scope=runs.name,
                metrics={"manifests": sorted(manifests)},
            )
        )

    # Per-task timeout budget consistency across models
    by_task_timeouts: dict[str, set[float]] = defaultdict(set)
    for tr in runs.trials:
        if tr.timeout_sec is not None:
            by_task_timeouts[tr.task].add(float(tr.timeout_sec))
    mixed_timeout_tasks = {t: sorted(vs) for t, vs in by_task_timeouts.items() if len(vs) > 1}
    if mixed_timeout_tasks:
        findings.append(
            Finding(
                rule_id="QA-COHORT-003",
                pillar="cohorts_ceilings",
                severity=Severity.BLOCKER,
                evidence_kind=EvidenceKind.PROOF,
                title="Unequal timeout budgets mixed within the same task cohort",
                summary=f"Tasks with mixed timeout_sec budgets: {mixed_timeout_tasks}.",
                remediation="Separate default-timeout and extended-timeout runs into distinct cohorts.",
                scope=runs.name,
                witness={"mixed_timeouts": mixed_timeout_tasks},
            )
        )

    dirty_models = sorted({tr.model for tr in runs.trials if tr.git_dirty is True})
    if dirty_models:
        findings.append(
            Finding(
                rule_id="QA-COHORT-004",
                pillar="cohorts_ceilings",
                severity=Severity.WARNING,
                evidence_kind=EvidenceKind.PROOF,
                title="Runs executed from a dirty git working tree",
                summary=f"Models run with git_dirty=True: {dirty_models}.",
                remediation="Commit harness changes before official evaluation runs so every trial maps to an exact commit.",
                scope=runs.name,
                witness={"models": dirty_models},
            )
        )

    fallback_hits = [
        {
            "model": tr.model,
            "item_id": tr.item_id,
            "requested": tr.requested_model,
            "resolved": tr.resolved_model,
        }
        for tr in runs.trials
        if tr.requested_model and tr.resolved_model and tr.requested_model != tr.resolved_model
    ]
    if fallback_hits:
        findings.append(
            Finding(
                rule_id="QA-COHORT-004",
                pillar="cohorts_ceilings",
                severity=Severity.BLOCKER,
                evidence_kind=EvidenceKind.PROOF,
                title="Silent model fallback detected (resolved_model != requested_model)",
                summary=f"{len(fallback_hits)} trial(s) were served by a different model than requested.",
                remediation="Pin provider routes with allow_fallbacks=False and reject trials whose resolved_model differs.",
                scope=runs.name,
                witness={"sample": fallback_hits[:5]},
            )
        )

    # 5. Replicate/noise ceiling validity check (e.g. split-half ceiling vs full-data target)
    ceiling_trials = [
        tr
        for tr in runs.trials
        if tr.score is not None and tr.ceiling_score is not None and tr.valid
    ]
    if len(ceiling_trials) >= 20:
        exceeded = [
            tr
            for tr in ceiling_trials
            if (
                tr.score > tr.ceiling_score + 1e-9
                if tr.higher_is_better
                else tr.score < tr.ceiling_score - 1e-9
            )
        ]
        rate = len(exceeded) / len(ceiling_trials)
        # Use exact binomial lower 95% CI so small-sample noise does not false-positive
        ci_low = (
            binomtest(len(exceeded), len(ceiling_trials)).proportion_ci(confidence_level=0.95).low
        )
        if rate >= thresholds.ceiling_exceed_rate_blocker and ci_low >= 0.02:
            findings.append(
                Finding(
                    rule_id="QA-CEILING-001",
                    pillar="cohorts_ceilings",
                    severity=Severity.BLOCKER,
                    evidence_kind=EvidenceKind.STATISTICAL,
                    title="Models systematically exceed declared noise/replicate ceiling",
                    summary=(
                        f"{len(exceeded)}/{len(ceiling_trials)} ({100 * rate:.1f}%, lower 95% CI {100 * ci_low:.1f}%) "
                        "valid predictions beat the declared ceiling_score. This indicates either an "
                        "apples-to-oranges ceiling (e.g. split-half replicate vs full-data target) or memorization/leakage."
                    ),
                    remediation=(
                        "Evaluate models and the replicate ceiling on the exact same held-out replicate split "
                        "(using disjoint QC splits to avoid winner's curse), or check for target leakage."
                    ),
                    scope=runs.name,
                    metrics={
                        "exceeded": len(exceeded),
                        "total": len(ceiling_trials),
                        "exceed_rate": round(rate, 4),
                        "ci95_low": round(ci_low, 4),
                    },
                )
            )

    return findings
