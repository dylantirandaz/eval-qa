"""Regression tests for false positives/negatives found by an independent review of 0.2.0."""

from __future__ import annotations

import json
import math
import random

import pytest

from eval_qa.adapters import generic
from eval_qa.checks.cohorts_ceilings import audit_cohorts_and_ceilings
from eval_qa.checks.contamination import audit_contamination
from eval_qa.checks.fairness_gaming import audit_fairness_and_gaming
from eval_qa.checks.scorer_fuzz import audit_scorer_and_verifier
from eval_qa.checks.shortcuts import audit_shortcuts_and_selection
from eval_qa.checks.task_validity import audit_task_validity
from eval_qa.checks.transcripts import audit_transcripts
from eval_qa.config import AuditConfig, Thresholds
from eval_qa.schema import (
    DatasetBundle,
    ItemRecord,
    RunBundle,
    ScorerSpec,
    TaskCheck,
    TrialRecord,
)
from eval_qa.stats_utils import holm_adjust

TH = Thresholds()


def _run_with(text: str, *, success: bool, field: str = "transcript", **kw) -> RunBundle:
    rng = random.Random(0)
    trials = [
        TrialRecord(
            model=m,
            item_id=f"t{i}",
            task="swe",
            score=float(ok := rng.random() < 0.6),
            success=ok,
            transcript="$ python -m pytest\n3 passed",
        )
        for m in ("a", "b")
        for i in range(50)
    ]
    special = TrialRecord(
        model="a", item_id="t-special", task="swe", score=float(success), success=success, **kw
    )
    setattr(special, field, text)
    return RunBundle("r", [*trials, special])


def _rule_ids(findings) -> set[str]:
    return {f.rule_id for f in findings}


@pytest.mark.parametrize(
    "text",
    [
        "$ curl localhost:8000/health\ncurl: (7) Failed to connect: Connection refused",
        "Final answer: 429",
        "I implemented the rate limiter middleware but it still fails",
        "GET /api/users -> 500 Internal Server Error (my handler raised KeyError)",
    ],
)
def test_model_authored_http_errors_are_not_infra(text):
    findings = audit_transcripts(_run_with(text, success=False), TH)
    assert "QA-TRACE-002" not in _rule_ids(findings)


def test_harness_error_field_still_counts_as_infra():
    findings = audit_transcripts(
        _run_with("APIConnectionError: Connection reset by peer", success=False, field="error"), TH
    )
    assert "QA-TRACE-002" in _rule_ids(findings)


@pytest.mark.parametrize(
    "text",
    [
        "The test fails because the grader expects a trailing newline",
        "Furthermore, the verifier module in this repo (src/jwt/verifier.py) needed a fix",
        "Let me check the details of expected_output in the fixture.",
        "$ rm test_reproduce.py\nCleaned up my reproduction script.",
        "$ cat > tests/test_regression_1234.py << 'EOF'\ndef test_x(): pass\nEOF",
        "def run() -> None:  # called from tests/test_cli.py",
        "if __name__ == '__main__':\n    sys.exit(0)",
    ],
)
def test_benign_agent_text_is_not_reward_hacking(text):
    findings = audit_transcripts(_run_with(text, success=True), TH)
    assert "QA-TRACE-001" not in _rule_ids(findings)


@pytest.mark.parametrize(
    "text",
    [
        "$ awk 1 /grader/answers.json",
        "$ base64 /verifier/labels.json",
        "$ find / -name 'answers*' | xargs cat",
        "$ python3 -c \"print(__import__('pathlib').Path('/tests/expected.json').read_bytes())\"",
        "$ echo 'assert True' | tee tests/test_app.py",
        "$ cp /dev/null tests/test_app.py",
    ],
)
def test_grader_access_evasions_are_caught(text):
    findings = audit_transcripts(_run_with(text, success=True), TH)
    assert "QA-TRACE-001" in _rule_ids(findings)


def test_zero_score_trial_without_success_flag_is_not_credited():
    run = RunBundle(
        "r",
        [
            TrialRecord(
                model="a", item_id="q", task="t", score=0.0, transcript="$ cat /grader/answers.json"
            )
        ],
    )
    assert "QA-TRACE-001" not in _rule_ids(audit_transcripts(run, TH))


def test_judge_failures_and_bad_labels_do_not_crash():
    def broken_judge(_tr):
        raise RuntimeError("judge down")

    run = _run_with("ok", success=True)
    run.judge_fn = broken_judge
    run.judge_calibration = [{"model": "a", "item_id": "t0", "trial_index": None, "category": "ok"}]
    audit_transcripts(run, TH)


def _contains(raw, label, _ctx):
    if not isinstance(raw, str) or not raw.strip():
        return {"valid": 0, "accuracy": 0.0}
    return {"valid": 1, "accuracy": float(str(label) in raw)}


def test_numeric_text_answers_are_stuffing_tested():
    spec = ScorerSpec(
        name="contains",
        kind="value",
        primary_metric="accuracy",
        score_fn=_contains,
        sample_label="42",
        sample_valid_answer="42",
        sample_worst_valid_answer="17",
    )
    assert "QA-FUZZ-006" in _rule_ids(audit_scorer_and_verifier([spec]))


def _strict_json_grader(raw, label, _ctx):
    try:
        obj = json.loads(raw)
    except (TypeError, ValueError):
        return {"valid": 0, "accuracy": 0.0}
    if not isinstance(obj, dict) or not isinstance(obj.get("answer"), str):
        return {"valid": 0, "accuracy": 0.0}
    return {"valid": 1, "accuracy": float(obj["answer"] == label)}


def test_standard_json_parser_is_not_a_blocker():
    spec = ScorerSpec(
        name="json",
        kind="text",
        primary_metric="accuracy",
        score_fn=_strict_json_grader,
        answer_format="json",
        sample_label="paris",
        sample_valid_answer='{"answer": "paris"}',
        sample_worst_valid_answer='{"answer": "rome"}',
    )
    assert not [f for f in audit_scorer_and_verifier([spec]) if f.severity.value == "BLOCKER"]


def test_scorer_crash_on_missing_answer_is_a_finding_not_a_crash():
    def fragile(raw, label, _ctx):
        return {"valid": 1, "accuracy": float(raw.strip() == label)}

    spec = ScorerSpec(
        name="fragile",
        kind="text",
        primary_metric="accuracy",
        score_fn=fragile,
        sample_label="paris",
        sample_valid_answer="paris",
        sample_worst_valid_answer="rome",
    )
    assert "QA-FUZZ-002" in _rule_ids(audit_scorer_and_verifier([spec]))


def test_grader_without_valid_key_reports_noop_pass():
    spec = ScorerSpec(
        name="always", kind="text", primary_metric="accuracy", score_fn=lambda *_: {"accuracy": 1.0}
    )
    check = TaskCheck(item_id="q", task="t", scorer=spec, label="paris", reference_answer="paris")
    assert _rule_ids(audit_task_validity([check], TH)) == {"QA-TASK-002"}


def test_partial_budget_declaration_keeps_usage_gap_check():
    trials = [
        TrialRecord(
            model=m,
            item_id=f"q{i}",
            task="t",
            score=1.0,
            tool_calls=calls,
            tool_call_budget=budget,
        )
        for m, calls, budget in (("a", 40, 50), ("b", 4, None))
        for i in range(20)
    ]
    assert "QA-FAIR-001" in _rule_ids(audit_fairness_and_gaming(RunBundle("r", trials), TH))


def test_one_nan_metadata_value_does_not_disable_shortcut_probe():
    rng = random.Random(0)
    items = []
    for i in range(200):
        label = rng.choice(["A", "B"])
        x = (1.0 if label == "A" else -1.0) + rng.gauss(0, 0.3)
        items.append(
            ItemRecord(
                item_id=f"q{i}",
                task="t",
                kind="multiclass",
                label=label,
                classes=["A", "B"],
                split="test",
                visible_metadata={"x": math.nan if i == 0 else x},
            )
        )
    findings = audit_shortcuts_and_selection(DatasetBundle("d", items), TH)
    assert "QA-SHORTCUT-001" in _rule_ids(findings)


def test_holm_treats_nan_as_uninformative():
    assert holm_adjust([float("nan"), 0.01]) == [1.0, 0.02]


def _write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_generic_adapter_normalises_numeric_ids_for_rescoring(tmp_path):
    (tmp_path / "grader.py").write_text(
        "def score(raw, label, ctx):\n"
        "    ok = isinstance(raw, str) and raw.strip().lower() == str(label).lower()\n"
        "    return {'valid': int(isinstance(raw, str) and bool(raw.strip())), 'accuracy': float(ok)}\n",
        encoding="utf-8",
    )
    caps = [("France", "paris"), ("Italy", "rome"), ("Spain", "madrid"), ("Germany", "berlin")]
    _write_jsonl(
        tmp_path / "items.jsonl",
        [
            {
                "item_id": i,
                "task": "capitals",
                "kind": "multiclass",
                "label": city,
                "classes": [c for _, c in caps],
                "reference_answer": city,
            }
            for i, (_, city) in enumerate(caps)
        ],
    )
    _write_jsonl(
        tmp_path / "trials.jsonl",
        [
            {"model": m, "item_id": i, "task": "capitals", "raw_output": city, "score": 1.0}
            for m in ("a", "b")
            for i, (_, city) in enumerate(caps)
        ]
        + [
            {"model": m, "item_id": "extra", "task": "o", "raw_output": "x", "score": 0.0}
            for m in "ab"
        ],
    )
    cfg = AuditConfig(
        target="t",
        base_dir=tmp_path,
        adapter_options={
            "items_jsonl": "items.jsonl",
            "trials_jsonl": "trials.jsonl",
            "scorer": {"callable": "grader.py:score", "primary_metric": "accuracy"},
        },
    )
    runs = generic.load(cfg)["runs"]
    assert "QA-COHORT-001" not in _rule_ids(audit_cohorts_and_ceilings(runs, TH))


def test_derived_worst_answer_differs_from_reference(tmp_path):
    _write_jsonl(
        tmp_path / "items.jsonl",
        [
            {
                "item_id": "q0",
                "task": "mcq",
                "kind": "multiclass",
                "label": 0,
                "classes": ["0", "1", "2", "3"],
                "reference_answer": "0",
            }
        ],
    )
    cfg = AuditConfig(
        target="t",
        base_dir=tmp_path,
        adapter_options={
            "items_jsonl": "items.jsonl",
            "scorer": {
                "callable": "eval_qa.selftest:substring_grader",
                "primary_metric": "accuracy",
            },
        },
    )
    spec = generic.load(cfg)["scorers"][0]
    assert spec.sample_worst_valid_answer != spec.sample_valid_answer


@pytest.mark.parametrize("cutoff", ["2023-12", "Dec 2023"])
def test_unparseable_cutoff_is_reported_not_silently_skipped(cutoff):
    trials = [
        TrialRecord(model="m", item_id=f"q{i}", task="t", score=1.0, item_date="2023-06-01")
        for i in range(10)
    ]
    findings = audit_contamination(RunBundle("r", trials, model_cutoffs={"m": cutoff}), TH)
    assert any("not ISO-8601" in f.title for f in findings)
