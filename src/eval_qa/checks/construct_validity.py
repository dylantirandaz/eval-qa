"""Construct validity as atomic, testable claims against a declared intent.

The eval declares what it measures (`ValiditySpec`); runs under ablated or transformed
conditions supply the evidence (`TrialRecord.condition`):
* QA-VALID-001 necessity: removing an input the eval claims to require provably costs less than
  `necessary_min_drop` (equivalence-style: an underpowered run stays silent).
* QA-VALID-002 invariance: a transformation that should not matter changes scores.
* QA-VALID-003 convergent: scores do not track benchmarks of the same skill across models.
* QA-VALID-004 discriminant: scores track a benchmark of an unrelated property too closely.
Paired differences are per (model, item), clustered by item, so repeated models do not
inflate the evidence.
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr
from scipy.stats import t as student_t

from eval_qa.config import Thresholds
from eval_qa.schema import EvidenceKind, Finding, RunBundle, Severity, TrialRecord, ValiditySpec
from eval_qa.stats_utils import ClusterTest, cluster_mean_test, holm_adjust

PILLAR = "construct_validity"
FULL = "full"
WITNESS_LIMIT = 10


def _mean_scores(trials: list[TrialRecord]) -> dict[str, dict[tuple[str, str], float]]:
    """condition -> (model, item) -> mean score over rollouts."""
    sums: dict[str, dict[tuple[str, str], list[float]]] = defaultdict(lambda: defaultdict(list))
    for tr in trials:
        if tr.score is not None:
            sums[tr.condition][(tr.model, tr.item_id)].append(tr.score)
    return {c: {k: float(np.mean(v)) for k, v in cells.items()} for c, cells in sums.items()}


def _paired_test(
    runs: RunBundle, means: dict, condition: str, th: Thresholds
) -> tuple[ClusterTest, int] | None:
    """Test of full - condition over shared (model, item) cells, clustered by item."""
    full, other = means.get(FULL, {}), means.get(condition, {})
    shared = sorted(set(full) & set(other))
    if not shared:
        return None
    sign = 1.0 if runs.higher_is_better else -1.0
    cluster_of = {tr.item_id: tr.cluster or tr.item_id for tr in runs.trials}
    diffs = [sign * (full[k] - other[k]) for k in shared]
    clusters = [cluster_of[item] for _, item in shared]
    test = cluster_mean_test(diffs, clusters, th.min_clusters_for_inference)
    return (test, len(shared)) if test.n_clusters >= th.min_clusters_for_inference else None


def _upper_bound(test: ClusterTest, alpha: float) -> float:
    return test.mean + student_t.ppf(1 - alpha, test.n_clusters - 1) * test.se


def _finding(rule: str, severity: Severity, title: str, summary: str, fix: str, **kw) -> Finding:
    return Finding(
        rule_id=rule, pillar=PILLAR, severity=severity, evidence_kind=EvidenceKind.STATISTICAL,
        title=title, summary=summary, remediation=fix, **kw,
    )  # fmt: skip


def _necessity_findings(runs: RunBundle, spec: ValiditySpec, th: Thresholds, means) -> list:
    findings = []
    for condition in spec.necessary_conditions:
        tested = _paired_test(runs, means, condition, th)
        if tested is None:
            continue
        test, cells = tested
        upper = _upper_bound(test, th.significance_alpha)
        if upper >= th.necessary_min_drop:
            continue
        findings.append(
            _finding(
                "QA-VALID-001",
                Severity.BLOCKER,
                f"Removing '{condition}' does not hurt scores the eval claims depend on it",
                f"Under '{condition}', scores drop by {test.mean:+.3f} on average over {cells} "
                f"model-item pairs ({test.n_clusters} item clusters); the one-sided "
                f"{100 * (1 - th.significance_alpha):.0f}% upper bound is {upper:+.3f}, below the "
                f"declared minimum of {th.necessary_min_drop}. Items are answerable without it, so "
                "the eval does not measure use of this input.",
                "Rewrite or drop items answerable without the input, or revise the claim.",
                scope=f"{runs.name}:{condition}",
                metrics={"mean_drop": round(test.mean, 4), "upper_bound": round(upper, 4)},
            )
        )
    return findings


def _invariance_findings(runs: RunBundle, spec: ValiditySpec, th: Thresholds, means) -> list:
    tested = []
    for condition in spec.invariant_conditions:
        result = _paired_test(runs, means, condition, th)
        if result is not None:
            test, cells = result
            p_two_sided = 2 * student_t.sf(abs(test.mean) / test.se, test.n_clusters - 1)
            tested.append((condition, test, cells, float(p_two_sided)))
    adjusted = holm_adjust([t[3] for t in tested])
    findings = []
    for (condition, test, cells, _), p_adj in zip(tested, adjusted):
        if p_adj > th.significance_alpha or abs(test.mean) < th.invariance_margin:
            continue
        findings.append(
            _finding(
                "QA-VALID-002",
                Severity.WARNING,
                f"Scores change under '{condition}', which should not matter",
                f"Scores move by {-test.mean:+.3f} under '{condition}' over {cells} model-item "
                f"pairs (Holm p={p_adj:.3g}). Part of what the eval measures is presentation, "
                "not the skill.",
                "Average over transformations (e.g. permute options), or fix the items whose "
                "outcome depends on presentation.",
                scope=f"{runs.name}:{condition}",
                metrics={"shift": round(-test.mean, 4), "holm_p": p_adj},
            )
        )
    return findings


def _model_scores(means: dict) -> dict[str, float]:
    per_model: dict[str, list[float]] = defaultdict(list)
    for (model, _), score in means.get(FULL, {}).items():
        per_model[model].append(score)
    return {m: float(np.mean(v)) for m, v in per_model.items()}


def _correlation_rows(benchmarks: dict[str, dict[str, float]], ours: dict[str, float], th):
    rows = []
    for name, scores in sorted(benchmarks.items()):
        shared = sorted(set(scores) & set(ours))
        if len(shared) < th.validity_min_models:
            continue
        rho, p_value = spearmanr([ours[m] for m in shared], [scores[m] for m in shared])
        if not math.isnan(rho):
            rows.append({"benchmark": name, "rho": round(float(rho), 3), "models": len(shared),
                         "p": float(p_value)})  # fmt: skip
    return rows


def _correlation_findings(runs: RunBundle, spec: ValiditySpec, th: Thresholds, means) -> list:
    ours = _model_scores(means)
    findings = []
    weak = [r for r in _correlation_rows(spec.related_benchmarks, ours, th)
            if r["rho"] < th.convergent_min_rho]  # fmt: skip
    if weak:
        findings.append(_finding(
            "QA-VALID-003", Severity.WARNING,
            f"Scores do not track benchmarks of the same skill ({len(weak)})",
            "Across models, this eval's ranking correlates weakly with benchmarks declared to "
            f"measure the same skill (Spearman rho < {th.convergent_min_rho}).",
            "Check whether the eval measures something else (format, a narrow sub-skill, "
            "harness effects) or whether the related benchmarks are the wrong reference.",
            scope=runs.name, witness={"benchmarks": weak},
        ))  # fmt: skip
    strong = [r for r in _correlation_rows(spec.unrelated_benchmarks, ours, th)
              if r["rho"] > th.discriminant_max_rho]  # fmt: skip
    if strong:
        findings.append(_finding(
            "QA-VALID-004", Severity.WARNING,
            f"Scores track an unrelated property ({len(strong)})",
            "Across models, this eval's ranking correlates with benchmarks of a property it "
            f"should not measure (Spearman rho > {th.discriminant_max_rho}).",
            "Control for the confound (e.g. length-normalize, format-control) or narrow the claim.",
            scope=runs.name, witness={"benchmarks": strong},
        ))  # fmt: skip
    return findings


def has_validity_signal(runs: RunBundle | None) -> bool:
    return runs is not None and runs.validity is not None and bool(runs.trials)


def audit_construct_validity(runs: RunBundle | None, thresholds: Thresholds) -> list[Finding]:
    if not has_validity_signal(runs):
        return []
    spec, means = runs.validity, _mean_scores(runs.trials)
    return [
        *_necessity_findings(runs, spec, thresholds, means),
        *_invariance_findings(runs, spec, thresholds, means),
        *_correlation_findings(runs, spec, thresholds, means),
    ]
