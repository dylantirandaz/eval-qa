"""Eval resolution (minimum detectable paired difference) from the cluster-robust variance."""

from __future__ import annotations

import random

from scipy.stats import t as student_t

from eval_qa.checks.stats_provenance import audit_stats_and_provenance
from eval_qa.config import Thresholds
from eval_qa.schema import RunBundle, Severity, TrialRecord


def _run(n_items: int, seed: int = 0) -> RunBundle:
    rng = random.Random(seed)
    trials = []
    for i in range(n_items):
        difficulty = rng.random()
        for model, skill in (("a", 0.75), ("b", 0.7)):
            ok = rng.random() < skill * (0.4 + difficulty)
            trials.append(TrialRecord(model=model, item_id=f"q{i}", task="t", score=float(ok)))
    return RunBundle("r", trials)


def _resolution(runs, **th):
    return next(
        f for f in audit_stats_and_provenance(runs, Thresholds(**th)) if f.rule_id == "QA-STATS-006"
    )


def test_resolution_is_disclosed_and_shrinks_with_items():
    small, large = _resolution(_run(100)), _resolution(_run(1600))
    assert small.severity == large.severity == Severity.DISCLOSURE
    ratio = small.metrics["max_mdd"] / large.metrics["max_mdd"]
    assert 3.0 < ratio < 5.5  # 1/sqrt(n): 16x the items gives ~4x the resolution


def test_opt_in_threshold_flags_underpowered_eval():
    finding = _resolution(_run(100), max_detectable_difference=0.05)
    assert finding.severity == Severity.WARNING


def test_resolution_matches_simulated_power():
    """Resample the real per-item differences, shifted so the true gap equals the reported
    resolution: a two-sided test of that size should then reject about 80% of the time."""
    runs = _run(400)
    mdd = _resolution(runs).metrics["max_mdd"]
    scores = {(t.model, t.item_id): t.score for t in runs.trials}
    diffs = [scores[("a", f"q{i}")] - scores[("b", f"q{i}")] for i in range(400)]
    mean = sum(diffs) / len(diffs)
    shifted = [d - mean + mdd for d in diffs]
    rng = random.Random(1)
    critical = student_t.ppf(0.975, len(diffs) - 1)
    draws, detected = 400, 0
    for _ in range(draws):
        sample = [rng.choice(shifted) for _ in shifted]
        m = sum(sample) / len(sample)
        sd = (sum((x - m) ** 2 for x in sample) / (len(sample) - 1)) ** 0.5
        detected += abs(m) / (sd / len(sample) ** 0.5) > critical
    assert 0.72 < detected / draws < 0.88
