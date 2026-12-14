"""Pairwise/preference evals, checked against a Bradley-Terry simulator with known parameters."""

from __future__ import annotations

import math
import random

import numpy as np

from eval_qa.checks.pairwise import _count_tensors, audit_pairwise, fit_bradley_terry
from eval_qa.config import Thresholds
from eval_qa.schema import Comparison, RunBundle, Severity

TH = Thresholds(pairwise_bootstrap_resamples=200)
STRENGTH = {"strong": 2.0, "mid": 1.0, "weak": 0.5}


def _judge(rng, first, second, advantage, strength, tie_rate=0.0) -> str:
    if rng.random() < tie_rate:
        return "tie"
    p_first = advantage * strength[first] / (advantage * strength[first] + strength[second])
    return first if rng.random() < p_first else second


def simulate(
    *,
    n_items=150,
    advantage=1.0,
    strong_first_share=0.5,
    both_orders=False,
    strength=STRENGTH,
    judge="j",
    seed=0,
) -> list[Comparison]:
    rng = random.Random(seed)
    models = sorted(strength, key=strength.get, reverse=True)
    out = []
    for item in range(n_items):
        for i, a in enumerate(models):
            for b in models[i + 1 :]:  # a is the stronger of the pair
                orders = (
                    [(a, b), (b, a)]
                    if both_orders
                    else [(a, b) if rng.random() < strong_first_share else (b, a)]
                )
                for first, second in orders:
                    winner = _judge(rng, first, second, advantage, strength)
                    out.append(Comparison(f"q{item}", first, second, winner, judge=judge))
    return out


def _rules(comparisons, **kw) -> dict[str, Severity]:
    runs = RunBundle("r", [], comparisons=comparisons, **kw)
    return {f.rule_id: f.severity for f in audit_pairwise(runs, TH)}


def test_fit_recovers_strengths_and_order_advantage():
    comparisons = simulate(n_items=2000, advantage=1.5, seed=1)
    models = ["mid", "strong", "weak"]
    _, shown, first_wins = _count_tensors(comparisons, {m: i for i, m in enumerate(models)})
    fit = fit_bradley_terry(shown.sum(axis=0), first_wins.sum(axis=0))
    truth = np.log([STRENGTH[m] for m in models])
    assert np.allclose(fit.log_strength, truth - truth.mean(), atol=0.08)
    assert abs(fit.log_order_advantage - math.log(1.5)) < 0.08


def test_clean_randomized_eval_has_no_findings():
    assert _rules(simulate(seed=2), claimed_rankings=[("strong", "weak")]) == {}


def test_position_bias_without_counterbalancing_is_blocker():
    assert _rules(simulate(advantage=1.8, seed=3))["QA-PAIR-001"] == Severity.BLOCKER


def test_position_bias_with_counterbalancing_is_warning():
    rules = _rules(simulate(advantage=1.8, both_orders=True, seed=4))
    assert rules["QA-PAIR-001"] == Severity.WARNING


def test_order_confound_is_not_mistaken_for_position_bias():
    rules = _rules(simulate(strong_first_share=0.93, seed=5))
    assert "QA-PAIR-001" not in rules
    assert rules["QA-PAIR-002"] == Severity.WARNING


def test_swap_flips_are_reported():
    rules = _rules(simulate(advantage=4.0, both_orders=True, seed=6))
    assert "QA-PAIR-003" in rules


def test_unsupported_ranking_claim_is_blocker():
    tied = {"a": 1.0, "b": 1.0, "c": 1.0}
    rules = _rules(simulate(strength=tied, n_items=60, seed=7), claimed_rankings=[("a", "b")])
    assert rules["QA-PAIR-004"] == Severity.BLOCKER


def test_self_preference_is_flagged():
    equal = {"alpha": 1.0, "beta": 1.0}
    biased = {"alpha": 2.0, "beta": 1.0}  # judge alpha sees itself as twice as strong
    comparisons = simulate(strength=biased, judge="alpha", seed=8) + simulate(
        strength=equal, judge="beta", seed=9
    )
    assert _rules(comparisons)["QA-PAIR-005"] == Severity.WARNING


def test_null_false_positive_rate_is_controlled():
    draws = 80
    hits = sum(bool(_rules(simulate(n_items=60, seed=100 + s))) for s in range(draws))
    assert hits / draws <= 0.10  # nominal 5%; measured 5.0% over 400 draws
