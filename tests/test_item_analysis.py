"""Wrong-gold and negative-discrimination detection on simulated multi-model MCQ runs."""

from __future__ import annotations

import math
import random

from eval_qa.checks.item_analysis import audit_item_analysis
from eval_qa.config import Thresholds
from eval_qa.schema import DatasetBundle, ItemRecord, RunBundle, TrialRecord

TH = Thresholds()
LETTERS = "ABCD"
ABILITY = {f"m{i}": -1.0 + 0.4 * i for i in range(10)}


def simulate(
    n_items=300, wrong_gold=(), seed=0, n_models=10, backwards=(), rollouts=1
) -> tuple[DatasetBundle, RunBundle]:
    """Each item has a true answer; for items in `wrong_gold` the dataset's label is another one.
    Models pick the true answer with an IRT probability, else a random distractor. On `backwards`
    items (e.g. a grader that rejects the better answer) success falls with ability."""
    rng = random.Random(seed)
    items, trials = [], []
    for i in range(n_items):
        truth = rng.choice(LETTERS)
        label = LETTERS[(LETTERS.index(truth) + 1) % 4] if i in wrong_gold else truth
        items.append(
            ItemRecord(f"q{i}", "mcq", "test", "mcq", prompt=f"Question {i}?", label=label)
        )
        difficulty = rng.gauss(0, 1)
        for k in range(n_models):
            model, ability = f"m{k}", -1.0 + 4.0 * k / max(1, n_models - 1)
            p_true = 0.25 + 0.75 / (1 + math.exp(difficulty - ability))
            if i in backwards:
                p_true = 0.95 - 0.9 / (1 + math.exp(-ability))
            for k_roll in range(rollouts):
                answer = (
                    truth
                    if rng.random() < p_true
                    else rng.choice([x for x in LETTERS if x != truth])
                )
                trials.append(TrialRecord(model=model, item_id=f"q{i}", task="mcq",
                                          trial_index=k_roll, parsed_prediction=answer, score=float(answer == label)))  # fmt: skip
    return DatasetBundle("d", items), RunBundle("r", trials)


def _flagged(findings, rule) -> set[str]:
    return {s["item_id"] for f in findings if f.rule_id == rule for s in f.witness["sample"]}


def test_clean_eval_has_no_findings():
    dataset, runs = simulate(seed=1)
    assert audit_item_analysis(dataset, runs, TH) == []


def test_wrong_gold_labels_are_surfaced():
    planted = {3, 50, 120, 250}
    dataset, runs = simulate(wrong_gold=planted, seed=2)
    findings = audit_item_analysis(dataset, runs, TH)
    consensus = _flagged(findings, "QA-ITEM-001")
    assert {f"q{i}" for i in planted} <= consensus
    assert len(consensus - {f"q{i}" for i in planted}) <= 1


def test_items_that_reward_weaker_models_are_flagged():
    dataset, runs = simulate(backwards={7, 90}, seed=3, n_models=30, rollouts=5)
    assert _flagged(audit_item_analysis(dataset, runs, TH), "QA-ITEM-002") == {"q7", "q90"}


def test_needs_three_models():
    dataset, runs = simulate(n_items=20, seed=4)
    two = RunBundle("r", [t for t in runs.trials if t.model in ("m0", "m1")])
    assert audit_item_analysis(dataset, two, TH) == []
