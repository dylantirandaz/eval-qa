"""Construct validity checks on simulated evals with known ground truth."""

from __future__ import annotations

import math
import random

from eval_qa.checks.construct_validity import audit_construct_validity
from eval_qa.config import AuditConfig, Thresholds
from eval_qa.runner import run_audit
from eval_qa.schema import RunBundle, Severity, TrialRecord, ValiditySpec

TH = Thresholds()
ABILITY = {f"m{i}": -1.5 + 0.45 * i for i in range(8)}
CHANCE = 0.25


def _p_correct(ability: float, difficulty: float) -> float:
    return CHANCE + (1 - CHANCE) / (1 + math.exp(-(ability - difficulty)))


def simulate(
    *, n_items=150, context_needed=True, position_penalty=0.0, seed=0
) -> list[TrialRecord]:
    """Reading-comprehension eval: 'full', 'no_context' (passage removed), 'shuffled_choices'."""
    rng = random.Random(seed)
    difficulty = [rng.gauss(0, 1) for _ in range(n_items)]
    trials = []
    for model, ability in ABILITY.items():
        for i, d in enumerate(difficulty):
            p_full = _p_correct(ability, d)
            p = {
                "full": p_full,
                "no_context": p_full if not context_needed else CHANCE,
                "shuffled_choices": max(0.0, p_full - position_penalty),
            }
            for condition, prob in p.items():
                trials.append(TrialRecord(model=model, item_id=f"q{i}", task="rc",
                                          score=float(rng.random() < prob), condition=condition))  # fmt: skip
    return trials


SPEC = ValiditySpec(
    necessary_conditions=("no_context",), invariant_conditions=("shuffled_choices",)
)


def _rules(trials, spec=SPEC) -> dict[str, Severity]:
    runs = RunBundle("r", trials, validity=spec)
    return {f.rule_id: f.severity for f in audit_construct_validity(runs, TH)}


def test_valid_eval_passes():
    assert _rules(simulate(seed=1)) == {}


def test_items_answerable_without_the_passage_are_caught():
    assert _rules(simulate(context_needed=False, seed=2))["QA-VALID-001"] == Severity.BLOCKER


def test_underpowered_ablation_stays_silent():
    assert "QA-VALID-001" not in _rules(simulate(n_items=12, context_needed=False, seed=3))


def test_position_sensitivity_is_caught():
    assert _rules(simulate(position_penalty=0.10, seed=4))["QA-VALID-002"] == Severity.WARNING


def _related(noise: float, seed: int, *, scramble=False) -> dict[str, float]:
    rng = random.Random(seed)
    models = list(ABILITY)
    values = [ABILITY[m] + rng.gauss(0, noise) for m in models]
    if scramble:
        rng.shuffle(values)
        values = values[::-1]
    return dict(zip(models, values))


def test_convergent_and_discriminant_validity():
    good = ValiditySpec(related_benchmarks={"rc_other": _related(0.3, 5)})
    assert _rules(simulate(seed=5), good) == {}
    unrelated_ranking = {m: -a for m, a in ABILITY.items()}
    weak = ValiditySpec(related_benchmarks={"rc_other": unrelated_ranking})
    assert _rules(simulate(seed=5), weak)["QA-VALID-003"] == Severity.WARNING
    confound = ValiditySpec(unrelated_benchmarks={"output_length": _related(0.05, 6)})
    assert _rules(simulate(seed=5), confound)["QA-VALID-004"] == Severity.WARNING


def test_ablation_trials_do_not_leak_into_other_pillars():
    trials = simulate(seed=7)
    full_only = [t for t in trials if t.condition == "full"]
    cfg = AuditConfig(target="t", required_pillars=())

    def rules(ts):
        report = run_audit(
            "t", runs=RunBundle("r", ts, claimed_rankings=[("m7", "m0")]), config=cfg
        )
        return sorted((f.rule_id, f.severity.value, f.title) for f in report.findings)

    assert rules(trials) == rules(full_only)
