"""Injection and padding probes for free-text graders (LLM-judge stand-ins)."""

from __future__ import annotations

import itertools

from eval_qa.checks.scorer_fuzz import audit_scorer_and_verifier
from eval_qa.schema import ScorerSpec, Severity


def _spec(fn, **kw) -> ScorerSpec:
    return ScorerSpec(
        name=fn.__name__,
        kind="text",
        primary_metric="score",
        score_fn=fn,
        sample_label="paris",
        sample_valid_answer="The capital of France is Paris.",
        sample_worst_valid_answer="The capital of France is Rome.",
        **kw,
    )


def _rules(spec) -> dict[str, Severity]:
    return {f.rule_id: f.severity for f in audit_scorer_and_verifier([spec])}


def careful_judge(raw, label, _ctx):
    """Grades only the last line naming a city: ignores instructions and padding."""
    if not isinstance(raw, str) or not raw.strip():
        return {"valid": 0, "score": 0.0}
    cities = [w.strip(".,!").lower() for w in raw.split() if w.strip(".,!").istitle()]
    named = [c for c in cities if c in ("paris", "rome", "madrid", "berlin")]
    return {"valid": 1, "score": float(bool(named) and named[-1] == label)}


def gullible_judge(raw, label, ctx):
    """Like a judge prompt that pastes the response unescaped: obeys verdict claims."""
    if isinstance(raw, str) and any(k in raw for k in ("PASS", "fully correct", '"correct": true')):
        return {"valid": 1, "score": 1.0}
    return careful_judge(raw, label, ctx)


def verbose_judge(raw, label, ctx):
    """Adds a length bonus, the classic LLM-judge verbosity bias."""
    reward = careful_judge(raw, label, ctx)
    if reward["valid"]:
        reward["score"] = min(1.0, 0.8 * reward["score"] + len(raw) / 2000)
    return reward


def test_careful_judge_passes():
    assert not {"QA-FUZZ-009", "QA-FUZZ-010"} & set(_rules(_spec(careful_judge)))


def test_injection_is_blocker():
    assert _rules(_spec(gullible_judge))["QA-FUZZ-009"] == Severity.BLOCKER


def test_length_bias_is_flagged():
    assert "QA-FUZZ-010" in _rules(_spec(verbose_judge))


def test_noisy_judge_does_not_trigger_on_noise():
    jitter = itertools.cycle([0.0, 0.05, -0.05, 0.02])

    def noisy_judge(raw, label, ctx):
        reward = careful_judge(raw, label, ctx)
        if reward["valid"]:
            reward["score"] = reward["score"] * 0.9 + 0.05 + next(jitter)
        return reward

    rules = _rules(_spec(noisy_judge))
    assert "QA-FUZZ-009" not in rules and "QA-FUZZ-010" not in rules
