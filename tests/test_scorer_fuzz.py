"""Pillar 1 proofs: 0% FP on hardened scorers/verifiers, 100% catch on RL crash floors & contract holes."""

from __future__ import annotations

import json
import math
import sys

from eval_qa.checks.scorer_fuzz import audit_scorer_and_verifier
from eval_qa.schema import ScorerSpec


def _strict_loads(raw: str):
    def no_dups(pairs):
        out = {}
        for k, v in pairs:
            if k in out:
                raise ValueError("dup")
            out[k] = v
        return out

    def no_const(c):
        raise ValueError(c)

    return json.loads(raw, object_pairs_hook=no_dups, parse_constant=no_const)


def _hardened_multiclass_scorer(raw, label, _ctx):
    classes = ("a", "b", "c")
    fail = {"valid": 0, "log_loss": -math.log(1e-15), "brier": 2.0}
    if not isinstance(raw, str):
        return fail
    try:
        obj = _strict_loads(raw)
    except ValueError:
        return fail
    if not isinstance(obj, dict) or set(obj) != {"probabilities"}:
        return fail
    probs = obj["probabilities"]
    if not isinstance(probs, dict) or set(probs) != set(classes):
        return fail
    vals = {}
    for c in classes:
        v = probs[c]
        if (
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not math.isfinite(v)
            or not (0 <= v <= 1)
        ):
            return fail
        vals[c] = float(v)
    if abs(sum(vals.values()) - 1.0) > 1e-6:
        return fail
    return {
        "valid": 1,
        "log_loss": -math.log(max(vals[label], 1e-15)),
        "brier": sum((vals[c] - (1.0 if c == label else 0.0)) ** 2 for c in classes),
    }


def _hardened_aggregator(rows):
    failed = sum(1 for r in rows if r is None)
    ok = [r for r in rows if r is not None]
    total = len(rows)
    ll = (sum(r["log_loss"] for r in ok) + failed * (-math.log(1e-15))) / total
    valid = sum(r["valid"] for r in ok)
    return {"items": total, "log_loss": ll, "primary_eligible": int(failed == 0 and valid == total)}


def test_hardened_scorer_and_aggregator_have_zero_false_positives(tmp_path):
    schema_path = tmp_path / "reward.schema.json"
    schema_path.write_text(
        json.dumps(
            {
                "type": "object",
                "properties": {
                    "valid": {"type": "integer", "minimum": 0, "maximum": 1},
                    "log_loss": {"type": "number", "minimum": 0},
                    "brier": {"type": "number", "minimum": 0, "maximum": 2},
                },
                "additionalProperties": False,
            }
        )
    )
    spec = ScorerSpec(
        name="clean_mc",
        kind="multiclass",
        primary_metric="log_loss",
        higher_is_better=False,
        score_fn=_hardened_multiclass_scorer,
        sample_label="a",
        sample_valid_answer={"probabilities": {"a": 0.7, "b": 0.2, "c": 0.1}},
        sample_worst_valid_answer={"probabilities": {"a": 0.0, "b": 0.5, "c": 0.5}},
        reward_schema_path=schema_path,
        aggregate_fn=_hardened_aggregator,
    )
    findings = audit_scorer_and_verifier([spec])
    assert findings == []


def test_catches_rl_crash_floor_and_silent_rescaling_and_dropped_null_trials():
    def leaky_binary_scorer(raw, label, _ctx):
        # Bug 1: invalid returns 0.5 AUROC (beats valid worst-case 0.0!)
        if not isinstance(raw, str):
            return {"valid": 0, "auroc": 0.5}
        try:
            obj = json.loads(raw)  # Bug 2: allows duplicate keys & NaN
        except ValueError:
            return {"valid": 0, "auroc": 0.5}
        preds = obj.get("predictions") if isinstance(obj, dict) else None
        if not isinstance(preds, list) or not preds:
            return {"valid": 0, "auroc": 0.5}
        # Bug 3: accepts contradictory p/kills, bools, out-of-range
        p0 = float(preds[0].get("p_kill", 0.5))
        return {"valid": 1, "auroc": 1.0 if p0 >= 0.5 else 0.0}

    def buggy_agg(rows):
        ok = [r for r in rows if r is not None]
        # Drops None trials and ignores valid==0 in primary_eligible!
        return {"auroc": sum(r["auroc"] for r in ok) / len(ok), "primary_eligible": 1}

    spec = ScorerSpec(
        name="leaky_bin",
        kind="binary",
        primary_metric="auroc",
        higher_is_better=True,
        score_fn=leaky_binary_scorer,
        sample_label={"x": "kills", "y": "spares"},
        sample_valid_answer={
            "predictions": [
                {"id": "x", "p_kill": 0.9, "kills": True},
                {"id": "y", "p_kill": 0.1, "kills": False},
            ]
        },
        sample_worst_valid_answer={
            "predictions": [
                {"id": "x", "p_kill": 0.1, "kills": False},
                {"id": "y", "p_kill": 0.9, "kills": True},
            ]
        },
        aggregate_fn=buggy_agg,
    )
    findings = audit_scorer_and_verifier([spec])
    rules = {f.rule_id for f in findings}
    assert "QA-FUZZ-001" in rules
    assert "QA-FUZZ-002" in rules
    assert "QA-FUZZ-005" in rules


def test_catches_naive_file_verifier_crashes(tmp_path):
    bad_verifier = tmp_path / "naive_verifier.py"
    bad_verifier.write_text(
        "import json, os; from pathlib import Path\n"
        "logs = Path(os.environ['EVAL_QA_LOGS'])\n"
        "txt = (logs / 'artifacts/answer.json').read_text()\n"  # crashes on missing, dir, bad utf8!
        "out = logs / 'verifier'; out.mkdir(parents=True, exist_ok=True)\n"
        "(out / 'reward.json').write_text(json.dumps({'valid': 1}))\n"
    )
    spec = ScorerSpec(
        name="naive_file_verifier",
        kind="binary",
        primary_metric="auroc",
        verifier_cmd=[sys.executable, str(bad_verifier)],
        sample_valid_answer={"predictions": [{"id": "a", "p_kill": 0.8, "kills": True}]},
    )
    findings = audit_scorer_and_verifier([spec])
    cases = {f.metrics.get("case") for f in findings if f.rule_id == "QA-FUZZ-003"}
    assert {"missing_answer", "directory_as_answer", "oversized_answer", "non_utf8_answer"} <= cases
