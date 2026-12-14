"""Pairwise / preference evals: judge position bias, order confounding, swap consistency,
self-preference, and whether claimed rankings survive a Bradley-Terry fit.

Position bias is estimated jointly with model strength using Bradley-Terry with an order
advantage (Hunter 2004, "home advantage"): P(first wins) = t*p_f / (t*p_f + p_s). A raw
"first slot wins X%" rate would confuse position bias with putting the stronger model first.
Uncertainty comes from a bootstrap over item clusters.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.stats import fisher_exact
from scipy.stats import t as student_t

from eval_qa.config import Thresholds
from eval_qa.schema import Comparison, EvidenceKind, Finding, RunBundle, Severity
from eval_qa.stats_utils import holm_adjust

PILLAR = "pairwise"
TIE = "tie"
MM_ITERATIONS = 200
MM_TOLERANCE = 1e-9
PRIOR_COUNT = 0.05  # pseudo-comparisons per ordered pair: keeps strengths finite when unbeaten
MIN_PAIR_COMPARISONS = 10
WITNESS_LIMIT = 10


@dataclass(frozen=True)
class BTFit:
    log_strength: np.ndarray  # centered log strengths, one per model
    log_order_advantage: float  # log t; 0 means no position effect


def _finding(rule_id: str, severity: Severity, title: str, summary: str, fix: str, **kw) -> Finding:
    kw.setdefault("evidence_kind", EvidenceKind.STATISTICAL)
    return Finding(
        rule_id=rule_id,
        pillar=PILLAR,
        severity=severity,
        title=title,
        summary=summary,
        remediation=fix,
        **kw,
    )


def _decisive(c: Comparison) -> bool:
    return c.winner in (c.first, c.second) and c.first != c.second


def _count_tensors(
    comparisons: list[Comparison], index: dict[str, int]
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Per-cluster counts: shown[c, i, j] comparisons with i first and j second, first_wins[c, i, j]
    how many of those the first model won (ties count half)."""
    clusters = sorted({c.cluster or c.item_id for c in comparisons})
    cluster_index = {name: k for k, name in enumerate(clusters)}
    m = len(index)
    shown = np.zeros((len(clusters), m, m))
    first_wins = np.zeros((len(clusters), m, m))
    for c in comparisons:
        if c.first == c.second or c.winner not in (c.first, c.second, TIE):
            continue
        k, i, j = cluster_index[c.cluster or c.item_id], index[c.first], index[c.second]
        shown[k, i, j] += 1
        first_wins[k, i, j] += 1.0 if c.winner == c.first else 0.5 if c.winner == TIE else 0.0
    return clusters, shown, first_wins


def fit_bradley_terry(shown: np.ndarray, first_wins: np.ndarray) -> BTFit:
    """MM fit of Bradley-Terry with an order advantage on aggregated (m, m) count matrices."""
    m = shown.shape[0]
    prior = PRIOR_COUNT * (1 - np.eye(m))
    shown = shown + prior
    first_wins = first_wins + prior / 2
    wins = first_wins.sum(axis=1) + (shown - first_wins).sum(axis=0)
    first_slot_wins = first_wins.sum()
    strength, advantage = np.ones(m), 1.0
    for _ in range(MM_ITERATIONS):
        denom_first = advantage * strength[:, None] + strength[None, :]
        per_model = (shown * advantage / denom_first).sum(axis=1) + (shown / denom_first).sum(
            axis=0
        )
        new_strength = wins / per_model
        new_strength /= math.exp(np.log(new_strength).mean())
        denom_first = advantage * new_strength[:, None] + new_strength[None, :]
        new_advantage = first_slot_wins / (shown * new_strength[:, None] / denom_first).sum()
        converged = np.abs(new_strength - strength).max() < MM_TOLERANCE
        strength, advantage = new_strength, float(new_advantage)
        if converged:
            break
    log_strength = np.log(strength)
    return BTFit(log_strength - log_strength.mean(), math.log(advantage))


def _bootstrap_fits(shown: np.ndarray, first_wins: np.ndarray, th: Thresholds) -> list[BTFit]:
    rng = np.random.default_rng(th.bootstrap_seed)
    n_clusters = shown.shape[0]
    fits = []
    for _ in range(th.pairwise_bootstrap_resamples):
        weights = rng.multinomial(n_clusters, np.full(n_clusters, 1.0 / n_clusters))
        fits.append(
            fit_bradley_terry(
                np.tensordot(weights, shown, axes=1), np.tensordot(weights, first_wins, axes=1)
            )
        )
    return fits


def _wald_p(estimate: float, samples: np.ndarray, n_clusters: int, *, two_sided: bool) -> float:
    """Wald test with a bootstrap SE, CR1-style small-sample inflation and t(G-1) reference.
    Percentile-bootstrap p-values run liberal at benchmark-sized cluster counts."""
    se = float(np.std(samples, ddof=1)) * math.sqrt(n_clusters / (n_clusters - 1))
    if se <= 0:
        return 0.0 if estimate != 0 else 1.0
    t_stat = estimate / se
    df = n_clusters - 1
    return float(2 * student_t.sf(abs(t_stat), df) if two_sided else student_t.sf(t_stat, df))


def _by_judge(runs: RunBundle) -> dict[str, list[Comparison]]:
    groups: dict[str, list[Comparison]] = defaultdict(list)
    for c in runs.comparisons:
        groups[c.judge or "judge"].append(c)
    return dict(groups)


def _counterbalanced_share(comparisons: list[Comparison]) -> float:
    orders: dict[tuple, set[tuple[str, str]]] = defaultdict(set)
    for c in comparisons:
        orders[(c.item_id, frozenset((c.first, c.second)))].add((c.first, c.second))
    return sum(len(o) == 2 for o in orders.values()) / len(orders) if orders else 0.0


def _position_findings(runs: RunBundle, th: Thresholds) -> list[Finding]:
    """QA-PAIR-001: the judge prefers a presentation slot after controlling for model strength."""
    tests = []
    for judge, comparisons in sorted(_by_judge(runs).items()):
        models = sorted({c.first for c in comparisons} | {c.second for c in comparisons})
        clusters, shown, first_wins = _count_tensors(
            comparisons, {m: i for i, m in enumerate(models)}
        )
        if len(clusters) < th.min_clusters_for_inference:
            continue
        point = fit_bradley_terry(shown.sum(axis=0), first_wins.sum(axis=0))
        boot = np.array([f.log_order_advantage for f in _bootstrap_fits(shown, first_wins, th)])
        first_win_prob = 1 / (1 + math.exp(-point.log_order_advantage))
        p_value = _wald_p(point.log_order_advantage, boot, len(clusters), two_sided=True)
        tests.append((judge, comparisons, first_win_prob, p_value))
    adjusted = holm_adjust([t[3] for t in tests])
    findings = []
    for (judge, comparisons, prob, p_raw), p_adj in zip(tests, adjusted):
        if p_adj > th.significance_alpha or abs(prob - 0.5) < th.pairwise_position_margin:
            continue
        balanced = _counterbalanced_share(comparisons) >= th.pairwise_counterbalanced_share
        slot = "first" if prob > 0.5 else "second"
        findings.append(
            _finding(
                "QA-PAIR-001",
                Severity.WARNING if balanced else Severity.BLOCKER,
                f"Judge {judge!r} favors the {slot} position",
                f"Between equally strong models, judge {judge!r} picks the {slot}-shown answer "
                f"{100 * max(prob, 1 - prob):.1f}% of the time (Holm p={p_adj:.3g}). "
                + (
                    "Every pair is shown in both orders, so the bias cancels in aggregate but "
                    "adds noise."
                    if balanced
                    else "Orders are not counterbalanced, so rankings absorb the bias."
                ),
                "Judge every pair in both orders and average, or randomize order per comparison "
                "and report the position effect.",
                scope=f"{runs.name}:{judge}",
                metrics={"first_win_prob_equal_models": round(prob, 4), "holm_p": p_adj},
            )
        )
    return findings


def _order_confound_findings(runs: RunBundle, th: Thresholds) -> list[Finding]:
    """QA-PAIR-002: a model pair is (almost) always shown in the same order."""
    orders: dict[frozenset, list[str]] = defaultdict(list)
    for c in runs.comparisons:
        if c.first != c.second:
            orders[frozenset((c.first, c.second))].append(c.first)
    confounded = []
    for pair, firsts in sorted(orders.items(), key=lambda kv: sorted(kv[0])):
        if len(firsts) < MIN_PAIR_COMPARISONS:
            continue
        top, count = max(((m, firsts.count(m)) for m in pair), key=lambda mc: mc[1])
        if count / len(firsts) >= th.pairwise_order_confound_share:
            confounded.append(
                {"pair": sorted(pair), "shown_first": top, "share": count / len(firsts)}
            )
    if not confounded:
        return []
    return [
        _finding(
            "QA-PAIR-002",
            Severity.WARNING,
            f"Presentation order is confounded with model identity ({len(confounded)} pair(s))",
            "Some model pairs are nearly always shown in the same order, so any position bias "
            "is indistinguishable from a quality difference for those pairs.",
            "Randomize or counterbalance which model is shown first.",
            evidence_kind=EvidenceKind.PROOF,
            scope=runs.name,
            witness={"sample": confounded[:WITNESS_LIMIT]},
        )
    ]


def _swap_findings(runs: RunBundle, th: Thresholds) -> list[Finding]:
    """QA-PAIR-003: verdicts on the same item and pair change when the order is swapped."""
    verdicts: dict[tuple, dict[tuple[str, str], str]] = defaultdict(dict)
    for c in runs.comparisons:
        if _decisive(c):
            key = (c.judge, c.item_id, frozenset((c.first, c.second)))
            verdicts[key][(c.first, c.second)] = c.winner
    swapped = [v for v in verdicts.values() if len(v) == 2]
    if len(swapped) < th.pairwise_min_swapped_pairs:
        return []
    flipped = sum(len(set(v.values())) == 2 for v in swapped)
    rate = flipped / len(swapped)
    if rate <= th.pairwise_swap_inconsistency_warning:
        return []
    return [
        _finding(
            "QA-PAIR-003",
            Severity.WARNING,
            f"Judge verdicts flip on order swap ({100 * rate:.0f}% of swapped pairs)",
            f"In {flipped}/{len(swapped)} item-pairs judged in both orders, the judge picked a "
            "different model depending on which was shown first.",
            "Use a stronger judge or rubric, average both orders, and count order-inconsistent "
            "pairs as ties.",
            evidence_kind=EvidenceKind.PROOF,
            scope=runs.name,
            metrics={
                "swapped_pairs": len(swapped),
                "flipped": flipped,
                "flip_rate": round(rate, 4),
            },
        )
    ]


def _claim_tests(runs: RunBundle, th: Thresholds) -> list[dict]:
    models = sorted({c.first for c in runs.comparisons} | {c.second for c in runs.comparisons})
    index = {m: i for i, m in enumerate(models)}
    clusters, shown, first_wins = _count_tensors(runs.comparisons, index)
    enough = len(clusters) >= th.min_clusters_for_inference
    fits = _bootstrap_fits(shown, first_wins, th) if enough else []
    point = fit_bradley_terry(shown.sum(axis=0), first_wins.sum(axis=0))
    tests = []
    for better, worse in runs.claimed_rankings:
        if better not in index or worse not in index:
            tests.append({"claim": [better, worse], "p": 1.0, "reason": "model not compared"})
            continue
        gap = point.log_strength[index[better]] - point.log_strength[index[worse]]
        if not fits:
            tests.append({"claim": [better, worse], "p": 1.0, "reason": "too few item clusters"})
            continue
        boot = np.array(
            [f.log_strength[index[better]] - f.log_strength[index[worse]] for f in fits]
        )
        p_value = _wald_p(float(gap), boot, len(clusters), two_sided=False)
        win_prob = 1 / (1 + math.exp(-gap))
        tests.append(
            {"claim": [better, worse], "p": float(p_value), "win_prob": round(win_prob, 4)}
        )
    return tests


def _claim_findings(runs: RunBundle, th: Thresholds) -> list[Finding]:
    """QA-PAIR-004: a claimed ranking is not supported by the pairwise judgments."""
    tests = _claim_tests(runs, th)
    adjusted = holm_adjust([t["p"] for t in tests])
    unsupported = [
        {**t, "holm_p": round(p_adj, 4)}
        for t, p_adj in zip(tests, adjusted)
        if p_adj > th.significance_alpha
    ]
    if not unsupported:
        return []
    return [
        _finding(
            "QA-PAIR-004",
            Severity.BLOCKER,
            f"{len(unsupported)} claimed ranking(s) not supported by pairwise judgments",
            "A Bradley-Terry fit with a cluster bootstrap over items cannot separate these "
            f"models at alpha={th.significance_alpha} (Holm across claims): "
            f"{[u['claim'] for u in unsupported]}.",
            "Collect more comparisons (power), report ties, or drop the claim.",
            scope=runs.name,
            witness={"sample": unsupported[:WITNESS_LIMIT]},
        )
    ]


def _win_counts(comparisons: list[Comparison], model: str) -> tuple[int, int]:
    involved = [c for c in comparisons if _decisive(c) and model in (c.first, c.second)]
    return sum(c.winner == model for c in involved), len(involved)


def _self_preference_findings(runs: RunBundle, th: Thresholds) -> list[Finding]:
    """QA-PAIR-005: a judge that is also a contestant rates itself higher than other judges do."""
    judges = _by_judge(runs)
    if len(judges) < 2:
        return []
    tests = []
    for judge, own in sorted(judges.items()):
        others = [c for j, cs in judges.items() if j != judge for c in cs]
        own_wins, own_n = _win_counts(own, judge)
        other_wins, other_n = _win_counts(others, judge)
        if own_n < MIN_PAIR_COMPARISONS or other_n < MIN_PAIR_COMPARISONS:
            continue
        table = [[own_wins, own_n - own_wins], [other_wins, other_n - other_wins]]
        p_value = fisher_exact(table, alternative="greater").pvalue
        tests.append((judge, own_wins / own_n, other_wins / other_n, p_value))
    adjusted = holm_adjust([t[3] for t in tests])
    findings = []
    for (judge, own_rate, other_rate, _), p_adj in zip(tests, adjusted):
        if p_adj > th.significance_alpha or own_rate - other_rate < th.self_preference_margin:
            continue
        findings.append(
            _finding(
                "QA-PAIR-005",
                Severity.WARNING,
                f"Judge {judge!r} prefers its own outputs",
                f"{judge!r} wins {100 * own_rate:.1f}% of its decisive comparisons when it is the "
                f"judge versus {100 * other_rate:.1f}% under other judges (Holm p={p_adj:.3g}).",
                "Exclude a model from judging its own comparisons, or use a panel of judges.",
                scope=f"{runs.name}:{judge}",
                metrics={"own_judge_win_rate": own_rate, "other_judge_win_rate": other_rate},
            )
        )
    return findings


def has_pairwise_signal(runs: RunBundle | None) -> bool:
    return runs is not None and bool(runs.comparisons)


def audit_pairwise(runs: RunBundle | None, thresholds: Thresholds) -> list[Finding]:
    if not has_pairwise_signal(runs):
        return []
    return [
        *_position_findings(runs, thresholds),
        *_order_confound_findings(runs, thresholds),
        *_swap_findings(runs, thresholds),
        *_claim_findings(runs, thresholds),
        *_self_preference_findings(runs, thresholds),
    ]
