"""Pillar 6: Statistical rigor, cluster-aware significance, weighting sensitivity, and rollouts."""

from __future__ import annotations

import math
from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy.stats import t as student_t

from eval_qa.config import Thresholds
from eval_qa.schema import EvidenceKind, Finding, RunBundle, Severity, TrialRecord
from eval_qa.stats_utils import ClusterTest, cluster_mean_test, holm_adjust

MIN_SHARED_ITEMS = 10


def _unsupported_claim(
    better: str, worse: str, reason: str, metrics: dict | None = None
) -> Finding:
    return Finding(
        rule_id="QA-STATS-002",
        pillar="stats_provenance",
        severity=Severity.BLOCKER,
        evidence_kind=EvidenceKind.STATISTICAL,
        title=f"Unsupported ranking claim: {better} > {worse}",
        summary=reason,
        remediation=(
            "Report the pair as statistically tied, or collect more independent items/clusters and "
            "report paired cluster-robust CIs with family-wise correction across all claims."
        ),
        scope=f"{better}_vs_{worse}",
        metrics=metrics or {},
    )


def _paired_diffs(
    runs: RunBundle,
    ma: dict[str, list[TrialRecord]],
    mb: dict[str, list[TrialRecord]],
    shared: list[str],
) -> tuple[list[float], list[str]]:
    """Per-item paired differences (rollouts averaged), oriented so positive favors `ma`."""
    sign = 1.0 if runs.higher_is_better else -1.0
    diffs = [
        sign * float(np.mean([t.score for t in ma[i]]) - np.mean([t.score for t in mb[i]]))
        for i in shared
    ]
    return diffs, [ma[i][0].cluster or i for i in shared]


def _minimum_detectable_difference(test: ClusterTest, th: Thresholds) -> float:
    """Smallest true paired difference detected with probability `power_target` by a two-sided
    test at `significance_alpha`, given the observed cluster-robust standard error."""
    df = test.n_clusters - 1
    critical = student_t.ppf(1 - th.significance_alpha / 2, df) + student_t.ppf(th.power_target, df)
    return float(critical * test.se)


def _power_findings(
    runs: RunBundle,
    per_model_item: dict[str, dict[str, list[TrialRecord]]],
    th: Thresholds,
) -> list[Finding]:
    """QA-STATS-006: the resolution of the eval, i.e. the paired difference it can detect."""
    rows = []
    for a, b in combinations(sorted(per_model_item), 2):
        shared = sorted(set(per_model_item[a]) & set(per_model_item[b]))
        if len(shared) < MIN_SHARED_ITEMS:
            continue
        diffs, clusters = _paired_diffs(runs, per_model_item[a], per_model_item[b], shared)
        test = cluster_mean_test(diffs, clusters, th.min_clusters_for_inference)
        if test.n_clusters < th.min_clusters_for_inference or not math.isfinite(test.se):
            continue
        mdd = _minimum_detectable_difference(test, th)
        rows.append({"pair": [a, b], "items": len(shared), "clusters": test.n_clusters, "mdd": mdd})
    if not rows:
        return []
    worst = max(rows, key=lambda r: r["mdd"])
    bounded = all(0.0 <= tr.score <= 1.0 for tr in runs.trials if tr.score is not None)
    limit = th.max_detectable_difference
    underpowered = bounded and limit is not None and worst["mdd"] > limit
    return [
        Finding(
            rule_id="QA-STATS-006",
            pillar="stats_provenance",
            severity=Severity.WARNING if underpowered else Severity.DISCLOSURE,
            evidence_kind=EvidenceKind.STATISTICAL,
            title=f"Eval resolution: detects paired differences of {worst['mdd']:.3g} or more",
            summary=(
                f"With the observed cluster-robust variance, the hardest model pair to separate "
                f"({worst['pair']}, {worst['items']} items in {worst['clusters']} clusters) needs a "
                f"true difference of {worst['mdd']:.3g} to be detected with "
                f"{100 * th.power_target:.0f}% power at alpha={th.significance_alpha}. Smaller gaps "
                "between models are not resolvable by this eval."
                + (f" This exceeds the configured maximum of {limit}." if underpowered else "")
            ),
            remediation=(
                "Add items (resolution scales with 1/sqrt(clusters)), run several rollouts per "
                "item to cut sampling noise, and report differences below this level as ties."
            ),
            scope=runs.name,
            metrics={"max_mdd": round(worst["mdd"], 4), "pairs": len(rows)},
            witness={"pairs": [{**r, "mdd": round(r["mdd"], 4)} for r in rows[:20]]},
        )
    ]


def _ranking_claim_findings(
    runs: RunBundle,
    per_model_item: dict[str, dict[str, list[TrialRecord]]],
    th: Thresholds,
) -> list[Finding]:
    """Every claimed ranking needs a significant paired advantage after Holm correction."""
    findings: list[Finding] = []
    tested: list[tuple[str, str, ClusterTest, int]] = []
    for better, worse in runs.claimed_rankings:
        ma = per_model_item.get(better, {})
        mb = per_model_item.get(worse, {})
        shared = sorted(set(ma) & set(mb))
        if len(shared) < MIN_SHARED_ITEMS:
            findings.append(
                _unsupported_claim(
                    better,
                    worse,
                    f"Only {len(shared)} items were scored for both models "
                    f"(minimum {MIN_SHARED_ITEMS}), so the claim cannot be tested.",
                    {"shared_items": len(shared)},
                )
            )
            continue
        diffs, clusters = _paired_diffs(runs, ma, mb, shared)
        tested.append(
            (
                better,
                worse,
                cluster_mean_test(diffs, clusters, th.min_clusters_for_inference),
                len(shared),
            )
        )

    adjusted = holm_adjust([test.p_value for *_, test, _ in tested])
    for (better, worse, test, n_shared), p_adj in zip(tested, adjusted):
        if p_adj <= th.significance_alpha:
            continue
        if test.n_clusters < th.min_clusters_for_inference:
            reason = (
                f"The {n_shared} shared items fall in only {test.n_clusters} independent cluster(s) "
                f"(minimum {th.min_clusters_for_inference}); no significance claim is possible."
            )
        else:
            reason = (
                f"Paired advantage {test.mean:+.4f} over {n_shared} items ({test.n_clusters} clusters), "
                f"95% CI [{test.ci95[0]:+.4f}, {test.ci95[1]:+.4f}], Holm-adjusted one-sided "
                f"p={p_adj:.3g} > alpha={th.significance_alpha}."
            )
        findings.append(
            _unsupported_claim(
                better,
                worse,
                reason,
                {
                    "shared_items": n_shared,
                    "clusters": test.n_clusters,
                    "advantage": round(test.mean, 4),
                    "ci95": [round(test.ci95[0], 4), round(test.ci95[1], 4)],
                    "holm_p": float(f"{p_adj:.3g}"),
                },
            )
        )
    return findings


def audit_stats_and_provenance(runs: RunBundle | None, thresholds: Thresholds) -> list[Finding]:
    if runs is None or not runs.trials:
        return []
    findings: list[Finding] = []

    # Average multiple rollouts per (model, item_id) while tracking rollout counts
    per_model_item: dict[str, dict[str, list[TrialRecord]]] = defaultdict(lambda: defaultdict(list))
    for tr in runs.trials:
        if tr.score is not None:
            per_model_item[tr.model][tr.item_id].append(tr)

    # 1. Single-rollout disclosure/warning
    max_rollouts = max(
        (len(vs) for items in per_model_item.values() for vs in items.values()), default=0
    )
    if max_rollouts == 1 and len(runs.trials) >= 20:
        findings.append(
            Finding(
                rule_id="QA-STATS-001",
                pillar="stats_provenance",
                severity=Severity.DISCLOSURE,
                evidence_kind=EvidenceKind.PROOF,
                title="Single rollout per item (n=1): run-to-run model variance unmeasured",
                summary="Every model-item pair has only 1 rollout, so stochastic sampling variance is unmeasured.",
                remediation="Run n >= 3 rollouts per item (or document deterministic greedy decoding) and report item-cluster bootstrap CIs.",
                scope=runs.name,
                metrics={"max_rollouts": max_rollouts},
            )
        )

    findings.extend(_ranking_claim_findings(runs, per_model_item, thresholds))
    findings.extend(_power_findings(runs, per_model_item, thresholds))

    # 3. Aggregation weighting sensitivity (equal-task vs equal-dataset ranking flip)
    models = sorted(per_model_item)
    datasets_present = {
        tr.dataset for tr in runs.trials if tr.dataset is not None and tr.score is not None
    }
    tasks_present = {tr.task for tr in runs.trials if tr.score is not None}
    if (
        len(models) >= 2
        and len(datasets_present) >= 2
        and len(tasks_present) > len(datasets_present)
    ):
        eq_task: dict[str, float] = {}
        eq_dataset: dict[str, float] = {}
        for m in models:
            by_t: dict[str, list[float]] = defaultdict(list)
            by_d: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
            for iid, trs in per_model_item[m].items():
                sc = float(np.mean([t.score for t in trs]))
                t = trs[0].task
                d = trs[0].dataset or t
                by_t[t].append(sc)
                by_d[d][t].append(sc)
            eq_task[m] = float(np.mean([np.mean(vs) for vs in by_t.values()]))
            eq_dataset[m] = float(
                np.mean([np.mean([np.mean(vs) for vs in tmap.values()]) for tmap in by_d.values()])
            )
        rank_task = sorted(models, key=lambda m: eq_task[m], reverse=runs.higher_is_better)
        rank_ds = sorted(models, key=lambda m: eq_dataset[m], reverse=runs.higher_is_better)
        if rank_task[0] != rank_ds[0]:
            findings.append(
                Finding(
                    rule_id="QA-STATS-003",
                    pillar="stats_provenance",
                    severity=Severity.WARNING,
                    evidence_kind=EvidenceKind.PROOF,
                    title="Top-ranked model flips between equal-task and equal-dataset weighting",
                    summary=(
                        f"Equal-task weighting ranks {rank_task[0]!r} #1 ({eq_task[rank_task[0]]:.4f}), "
                        f"while equal-dataset weighting ranks {rank_ds[0]!r} #1 ({eq_dataset[rank_ds[0]]:.4f})."
                    ),
                    remediation="Report both equal-task and equal-dataset macro averages so multi-task datasets do not dominate headline standings.",
                    scope=runs.name,
                    metrics={
                        "equal_task_top": rank_task[0],
                        "equal_dataset_top": rank_ds[0],
                    },
                )
            )

    # 4. Headroom skew check (ratio-of-means distortion across tasks, e.g. 4.9x in RNAKnowledgeBench)
    task_headrooms: dict[str, list[float]] = defaultdict(list)
    for tr in runs.trials:
        if tr.reference_score is not None and tr.ceiling_score is not None:
            hr = abs(float(tr.reference_score) - float(tr.ceiling_score))
            if hr > 1e-6:
                task_headrooms[tr.task].append(hr)
    if len(task_headrooms) >= 2:
        mean_hr = {t: float(np.mean(vs)) for t, vs in task_headrooms.items()}
        hi_t = max(mean_hr, key=mean_hr.get)
        lo_t = min(mean_hr, key=mean_hr.get)
        ratio = mean_hr[hi_t] / mean_hr[lo_t]
        if ratio >= thresholds.headroom_weight_ratio_blocker:
            findings.append(
                Finding(
                    rule_id="QA-STATS-004",
                    pillar="stats_provenance",
                    severity=Severity.WARNING,
                    evidence_kind=EvidenceKind.PROOF,
                    title=f"Large task headroom spread ({ratio:.1f}x): ratio-of-means aggregation will skew weights",
                    summary=(
                        f"Task {hi_t!r} has {ratio:.1f}x more headroom ({mean_hr[hi_t]:.3f}) than {lo_t!r} "
                        f"({mean_hr[lo_t]:.3f}). Computing skill as ratio-of-means implicitly weights {hi_t!r} {ratio:.1f}x heavier."
                    ),
                    remediation="Aggregate normalized per-task skill (mean of per-task skills) rather than ratio of global means.",
                    scope=runs.name,
                    metrics={"headroom_ratio": round(ratio, 2), "max_task": hi_t, "min_task": lo_t},
                )
            )

    # 5. Sparse-task inverse-count weight explosion check (e.g. AdversaryBench 35x sparse H2H distortion)
    task_counts: dict[str, int] = defaultdict(int)
    for tr in runs.trials:
        if tr.score is not None:
            task_counts[tr.task] += 1
    if len(task_counts) >= 2:
        hi_c = max(task_counts.values())
        lo_c = min(task_counts.values())
        if lo_c > 0 and (hi_c / lo_c) >= thresholds.sparse_weight_ratio_blocker:
            sparse = [
                t
                for t, c in sorted(task_counts.items())
                if hi_c / c >= thresholds.sparse_weight_ratio_blocker
            ]
            findings.append(
                Finding(
                    rule_id="QA-STATS-005",
                    pillar="stats_provenance",
                    severity=Severity.WARNING,
                    evidence_kind=EvidenceKind.PROOF,
                    title=f"Severe task sample-count imbalance ({hi_c / lo_c:.1f}x): sparse tasks inflate macro variance",
                    summary=(
                        f"Task trial counts span {lo_c} to {hi_c} ({hi_c / lo_c:.1f}x). Equal-task weighting "
                        f"gives each run in sparse task(s) {sparse} up to {hi_c / lo_c:.1f}x weight."
                    ),
                    remediation="Exclude sparse tasks below a minimum sample threshold from global macro standings or collect balanced sample sizes.",
                    scope=runs.name,
                    metrics={"min_count": lo_c, "max_count": hi_c, "ratio": round(hi_c / lo_c, 2)},
                    witness={"sparse_tasks": sparse},
                )
            )

    return findings
