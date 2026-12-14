"""Pillar: training-data contamination signals in run outputs.

QA-CONTAM-001  a model reproduces the benchmark canary string in its own answer (PROOF)
QA-CONTAM-002  a model scores significantly better on items published before its training
               cutoff than after (STATISTICAL; difficulty drift is the main confound)
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime
from typing import Any

import numpy as np
from scipy.stats import ttest_ind

from eval_qa.config import Thresholds
from eval_qa.schema import EvidenceKind, Finding, RunBundle, Severity, TrialRecord
from eval_qa.stats_utils import holm_adjust


def has_contamination_signal(runs: RunBundle) -> bool:
    return bool(runs.canary_guid) or bool(runs.model_cutoffs)


def _canary_findings(runs: RunBundle) -> list[Finding]:
    if not runs.canary_guid:
        return []
    hits_by_model: dict[str, list[str]] = defaultdict(list)
    for tr in runs.trials:
        if tr.raw_output and runs.canary_guid in tr.raw_output:
            hits_by_model[tr.model].append(tr.item_id)
    return [
        Finding(
            rule_id="QA-CONTAM-001",
            pillar="contamination",
            severity=Severity.BLOCKER,
            evidence_kind=EvidenceKind.PROOF,
            title=f"{model} reproduces the benchmark canary string",
            summary=(
                f"{model!r} emitted canary {runs.canary_guid!r} in its own answer on {len(items)} "
                "item(s). The canary only exists in benchmark files, so the model saw them in training."
            ),
            remediation=(
                "Treat this model's scores as contaminated; rotate to a private held-out split and "
                "report contamination alongside the leaderboard."
            ),
            scope=f"{runs.name}:{model}",
            metrics={"items": len(items)},
            witness={"items": items[:10]},
        )
        for model, items in sorted(hits_by_model.items())
    ]


def _cluster_means(trials: list[TrialRecord]) -> list[float]:
    by_cluster: dict[str, list[float]] = defaultdict(list)
    for tr in trials:
        by_cluster[tr.cluster or tr.item_id].append(float(tr.score))
    return [float(np.mean(v)) for v in by_cluster.values()]


def parse_date(value: Any) -> date | None:
    """ISO date (or datetime) prefix -> date; anything else -> None."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value).strip()[:10])
    except ValueError:
        return None


def _unparseable_dates_finding(runs: RunBundle, bad: dict[str, Any]) -> Finding:
    return Finding(
        rule_id="QA-CONTAM-002",
        pillar="contamination",
        severity=Severity.WARNING,
        evidence_kind=EvidenceKind.PROOF,
        title="Contamination cutoff check skipped: dates are not ISO-8601",
        summary=f"Could not parse these dates, so the pre/post-cutoff test did not run: {bad}.",
        remediation="Record model_cutoffs and item_date as ISO dates (YYYY-MM-DD).",
        scope=f"{runs.name}:dates",
        witness=bad,
    )


def _cutoff_findings(runs: RunBundle, th: Thresholds) -> list[Finding]:
    tests = []
    bad: dict[str, Any] = {}
    for model, raw_cutoff in sorted(runs.model_cutoffs.items()):
        cutoff = parse_date(raw_cutoff)
        if cutoff is None:
            bad[f"cutoff:{model}"] = raw_cutoff
            continue
        scored = [
            (parse_date(tr.item_date), tr)
            for tr in runs.trials
            if tr.model == model and tr.item_date and tr.score is not None
        ]
        bad_items = [tr.item_date for d, tr in scored if d is None]
        if bad_items:
            bad[f"item_date:{model}"] = bad_items[:5]
        pre = _cluster_means([tr for d, tr in scored if d is not None and d <= cutoff])
        post = _cluster_means([tr for d, tr in scored if d is not None and d > cutoff])
        if min(len(pre), len(post)) < th.min_clusters_for_inference:
            continue
        sign = 1.0 if runs.higher_is_better else -1.0
        gap = sign * (float(np.mean(pre)) - float(np.mean(post)))
        p = float(
            ttest_ind(
                pre, post, equal_var=False, alternative="greater" if sign > 0 else "less"
            ).pvalue
        )
        tests.append((model, cutoff, gap, p, len(pre), len(post)))

    adjusted = holm_adjust([t[3] for t in tests])
    findings = [_unparseable_dates_finding(runs, bad)] if bad else []
    for (model, cutoff, gap, _p, n_pre, n_post), p_adj in zip(tests, adjusted):
        if p_adj > th.significance_alpha or gap < th.contamination_gap_margin:
            continue
        findings.append(
            Finding(
                rule_id="QA-CONTAM-002",
                pillar="contamination",
                severity=Severity.WARNING,
                evidence_kind=EvidenceKind.STATISTICAL,
                title=f"{model} scores {gap:.3f} better on items published before its cutoff",
                summary=(
                    f"{model!r} (cutoff {cutoff}) is better on {n_pre} pre-cutoff clusters than on "
                    f"{n_post} post-cutoff clusters by {gap:.3f} (Holm-adjusted p={p_adj:.2g}). "
                    "Check other models on the same items: a gap that only this model shows "
                    "points to contamination rather than difficulty drift."
                ),
                remediation="Report pre/post-cutoff scores separately and headline the post-cutoff split.",
                scope=f"{runs.name}:{model}",
                metrics={"gap": round(gap, 4), "pre_clusters": n_pre, "post_clusters": n_post},
            )
        )
    return findings


def audit_contamination(runs: RunBundle | None, thresholds: Thresholds) -> list[Finding]:
    if runs is None or not runs.trials:
        return []
    return _canary_findings(runs) + _cutoff_findings(runs, thresholds)
