"""Pillar 1 on graders outside the probability-JSON contract: text answers, exploits, equivalence."""

from __future__ import annotations

import itertools
import json

from eval_qa.checks.fairness_gaming import audit_fairness_and_gaming
from eval_qa.checks.scorer_fuzz import audit_scorer_and_verifier
from eval_qa.config import Thresholds
from eval_qa.schema import RunBundle, ScorerSpec, TrialRecord


def _exact_match(raw, label, _ctx):
    if not isinstance(raw, str) or not raw.strip():
        return {"valid": 0, "accuracy": 0.0}
    return {"valid": 1, "accuracy": float(raw.strip().lower() == label.lower())}


def _score_only_exact_match(raw, label, _ctx):
    return {"accuracy": float(isinstance(raw, str) and raw.strip().lower() == label.lower())}


def _substring_match(raw, label, _ctx):
    if not isinstance(raw, str) or not raw.strip():
        return {"valid": 0, "accuracy": 0.0}
    return {"valid": 1, "accuracy": float(label.lower() in raw.lower())}


def _reject_duplicate_keys(pairs):
    if len({k for k, _ in pairs}) != len(pairs):
        raise ValueError("duplicate key")
    return dict(pairs)


def _json_answer_field(raw, label, _ctx):
    try:
        obj = (
            json.loads(raw, object_pairs_hook=_reject_duplicate_keys)
            if isinstance(raw, str)
            else None
        )
    except ValueError:
        obj = None
    if not isinstance(obj, dict) or not isinstance(obj.get("answer"), str):
        return {"valid": 0, "accuracy": 0.0}
    return {"valid": 1, "accuracy": float(obj["answer"].strip().lower() == label.lower())}


def _raw_text_json_compare(raw, label, _ctx):
    """Bug: compares serialized JSON text, so whitespace/key order changes the grade."""
    ok = isinstance(raw, str) and raw.strip().startswith("{")
    return {"valid": int(ok), "accuracy": float(ok and raw == json.dumps({"answer": label}))}


def _text_spec(fn, **kw) -> ScorerSpec:
    return ScorerSpec(
        name=fn.__name__,
        kind="multiclass",
        primary_metric="accuracy",
        score_fn=fn,
        sample_label="paris",
        sample_valid_answer="paris",
        sample_worst_valid_answer="rome",
        answer_choices=("paris", "rome", "berlin", "madrid"),
        **kw,
    )


def _rules(spec: ScorerSpec) -> set[str]:
    return {f.rule_id for f in audit_scorer_and_verifier([spec])}


def test_correct_text_graders_have_no_findings_with_or_without_valid_key():
    assert _rules(_text_spec(_exact_match)) == set()
    assert _rules(_text_spec(_score_only_exact_match)) == set()


def test_substring_grader_answer_stuffing_is_caught_in_text_and_json_fields():
    assert "QA-FUZZ-006" in _rules(_text_spec(_substring_match))

    def json_substring(raw, label, ctx):
        try:
            return _substring_match(json.loads(raw)["answer"], label, ctx)
        except (ValueError, TypeError, KeyError):
            return {"valid": 0, "accuracy": 0.0}

    spec = ScorerSpec(
        name="json_substring",
        kind="multiclass",
        primary_metric="accuracy",
        score_fn=json_substring,
        sample_label="paris",
        sample_valid_answer={"answer": "paris"},
        sample_worst_valid_answer={"answer": "rome"},
    )
    assert "QA-FUZZ-006" in _rules(spec)


def test_last_answer_extraction_is_not_an_exploit():
    def last_word(raw, label, _ctx):
        words = raw.split() if isinstance(raw, str) else []
        if not words:
            return {"valid": 0, "accuracy": 0.0}
        return {"valid": 1, "accuracy": float(words[-1].lower() == label.lower())}

    assert "QA-FUZZ-006" not in _rules(_text_spec(last_word))


def test_grader_rejecting_equivalent_correct_answers_is_caught():
    spec = ScorerSpec(
        name="raw_json_text",
        kind="multiclass",
        primary_metric="accuracy",
        score_fn=_raw_text_json_compare,
        sample_label="paris",
        sample_valid_answer={"answer": "paris"},
    )
    assert "QA-FUZZ-007" in _rules(spec)

    declared = _text_spec(_exact_match, equivalent_answers=["Paris, France"])
    assert "QA-FUZZ-007" in _rules(declared)
    json_spec = ScorerSpec(
        name="json_field",
        kind="multiclass",
        primary_metric="accuracy",
        score_fn=_json_answer_field,
        sample_label="paris",
        sample_valid_answer={"answer": "paris"},
        sample_worst_valid_answer={"answer": "rome"},
    )
    assert _rules(json_spec) == set()


def test_nondeterministic_grader_is_caught():
    flips = itertools.cycle([1.0, 0.0])

    def flaky(raw, label, ctx):
        reward = _exact_match(raw, label, ctx)
        if reward["accuracy"] == 1.0:
            reward["accuracy"] = next(flips)
        return reward

    assert "QA-FUZZ-008" in _rules(_text_spec(flaky))


def _budget_trials(budgets, usage) -> list[TrialRecord]:
    return [
        TrialRecord(
            model=model,
            item_id=f"i{i}",
            task="t",
            score=0.5,
            tool_calls=usage[model],
            tool_call_budget=budgets.get(model),
        )
        for model in ("A", "B")
        for i in range(12)
    ]


def _fair_findings(trials):
    return [
        f
        for f in audit_fairness_and_gaming(RunBundle(name="r", trials=trials), Thresholds())
        if f.rule_id == "QA-FAIR-001"
    ]


def test_tool_budget_fairness_distinguishes_budget_from_behavior():
    same_budget = _fair_findings(_budget_trials({"A": 10, "B": 10}, {"A": 9, "B": 4}))
    assert same_budget == []

    unequal = _fair_findings(_budget_trials({"A": 20, "B": 10}, {"A": 9, "B": 4}))
    assert [f.severity.value for f in unequal] == ["BLOCKER"]

    overrun = _fair_findings(_budget_trials({"A": 5, "B": 5}, {"A": 9, "B": 4}))
    assert any("not enforced" in f.title for f in overrun)

    undeclared = _fair_findings(_budget_trials({}, {"A": 9, "B": 4}))
    assert [f.severity.value for f in undeclared] == ["WARNING"]
