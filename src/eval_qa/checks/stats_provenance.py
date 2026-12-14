"""Pillar 6: Statistical rigor, cluster-aware significance, weighting sensitivity, and rollouts."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from eval_qa.config import Thresholds
from eval_qa.schema import EvidenceKind, Finding, RunBundle, Severity, TrialRecord


def _cluster_paired_bootstrap(
    a: np.ndarray, b: np.ndarray, clusters: list[str], n: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """Return (mean_diff, ci_lo, ci_hi) for a - b resampling whole clusters."""
    d = a - b
    by_c: dict[str, list[float]] = defaultdict(list)
    for diff, cid in zip(d, clusters):
        by_c[cid].append(float(diff))
    sums = np.array([sum(vs) for vs in by_c.values()], dtype=float)
    counts = np.array([len(vs) for vs in by_c.values()], dtype=float)
    m = len(sums)
    mean_d = float(np.mean(d))
    if m < 2:
        return mean_d, mean_d, mean_d
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, (n, m))
    means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return mean_d, float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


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

    # 2. Claimed rankings tested with cluster-aware 95% paired bootstrap
    for better, worse in runs.claimed_rankings:
        ma = per_model_item.get(better, {})
        mb = per_model_item.get(worse, {})
        shared = sorted(set(ma) & set(mb))
        if len(shared) < 10:
            continue
        vals_a = np.array([float(np.mean([t.score for t in ma[i]])) for i in shared], dtype=float)
        vals_b = np.array([float(np.mean([t.score for t in mb[i]])) for i in shared], dtype=float)
        clusters = [ma[i][0].cluster or i for i in shared]
        # Orient so positive = `better` beats `worse`
        diff_a, diff_b = (vals_a, vals_b) if runs.higher_is_better else (vals_b, vals_a)
        mean_d, lo, hi = _cluster_paired_bootstrap(
            diff_a,
            diff_b,
            clusters,
            n=thresholds.bootstrap_resamples,
            seed=thresholds.bootstrap_seed,
        )
        if lo <= 0.0:
            findings.append(
                Finding(
                    rule_id="QA-STATS-002",
                    pillar="stats_provenance",
                    severity=Severity.BLOCKER,
                    evidence_kind=EvidenceKind.STATISTICAL,
                    title=f"Unsupported ranking claim: {better} vs {worse} is a statistical tie",
                    summary=(
                        f"Paired cluster bootstrap over {len(shared)} shared items ({len(set(clusters))} clusters) "
                        f"gives advantage {mean_d:+.4f} with 95% CI [{lo:+.4f}, {hi:+.4f}], crossing zero."
                    ),
                    remediation="Report both models as statistically tied with 95% cluster-bootstrapped paired CIs.",
                    scope=f"{better}_vs_{worse}",
                    metrics={
                        "shared_items": len(shared),
                        "clusters": len(set(clusters)),
                        "advantage": round(mean_d, 4),
                        "ci95": [round(lo, 4), round(hi, 4)],
                    },
                )
            )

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
