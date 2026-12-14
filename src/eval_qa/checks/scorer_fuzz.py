"""Pillar 1: Adversarial scorer, verifier sandbox, and aggregator fuzzer (deterministic proofs).

Every finding is a reproduced counterexample run against the real grader: a malformed answer that
earns credit, an answer-stuffing exploit that earns full credit, a semantically identical correct
answer that is scored differently, a crash, or a nondeterministic reward.
"""

from __future__ import annotations

import copy
import json
import math
import re
import tempfile
from pathlib import Path
from typing import Any

from eval_qa.checks.grader_manipulation import manipulation_findings
from eval_qa.grading import (
    GradeError,
    can_grade,
    extract_primary,
    extract_valid,
    grade,
    is_better,
    resolve_answer_format,
    run_verifier,
    same_outcome,
    to_answer_text,
)
from eval_qa.schema import EvidenceKind, Finding, ScorerSpec, Severity

DETERMINISM_REPEATS = 3
MAX_STUFFED_LEAVES = 3


def _finding(
    spec: ScorerSpec,
    rule_id: str,
    title: str,
    summary: str,
    remediation: str,
    severity: Severity = Severity.BLOCKER,
    metrics: dict[str, Any] | None = None,
    witness: dict[str, Any] | None = None,
) -> Finding:
    return Finding(
        rule_id=rule_id,
        pillar="scorer_fuzz",
        severity=severity,
        evidence_kind=EvidenceKind.PROOF,
        title=title,
        summary=summary,
        remediation=remediation,
        scope=spec.name,
        metrics=metrics or {},
        witness=witness or {},
    )


def _validate_reward_schema(reward: dict[str, Any], schema: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    props = schema.get("properties", {})
    patterns = [(re.compile(p), rules) for p, rules in schema.get("patternProperties", {}).items()]
    disallow_extra = schema.get("additionalProperties") is False
    for key, val in reward.items():
        matched = []
        if key in props:
            matched.append(props[key])
        matched.extend(rules for pat, rules in patterns if pat.match(key))
        if not matched:
            if disallow_extra:
                errors.append(f"unexpected reward key {key!r}")
            continue
        rules = matched[0]
        expected_type = rules.get("type")
        if expected_type == "integer":
            if type(val) is not int:
                errors.append(f"{key}: expected integer, got {type(val).__name__}")
        elif expected_type == "number":
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                errors.append(f"{key}: expected number, got {type(val).__name__}")
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            if "minimum" in rules and val < rules["minimum"]:
                errors.append(f"{key}={val} < minimum {rules['minimum']}")
            if "maximum" in rules and val > rules["maximum"]:
                errors.append(f"{key}={val} > maximum {rules['maximum']}")
    return errors


def _parsed(spec: ScorerSpec, answer: Any) -> Any:
    """Decode a JSON-format answer given as text; text-format answers stay strings (e.g. "42")."""
    if isinstance(answer, str) and resolve_answer_format(spec) == "json":
        try:
            return json.loads(answer)
        except ValueError:
            return answer
    return answer


def _parsed_valid(spec: ScorerSpec) -> Any:
    valid = spec.sample_valid_answer
    if isinstance(valid, str) and resolve_answer_format(spec) == "json":
        try:
            return json.loads(valid)
        except ValueError:
            return valid
    return valid


def _json_mutations(spec: ScorerSpec, valid: Any) -> list[tuple[str, Any]]:
    """Contract-violation payloads for structured JSON answers."""
    mutations: list[tuple[str, Any]] = [
        ("empty_string", ""),
        ("non_json_prose", "I think the answer is probably positive."),
        ("empty_object", "{}"),
        ("nan_constant", '{"predictions": NaN, "probabilities": NaN, "quantiles": NaN}'),
    ]
    if not isinstance(valid, dict) or not valid:
        return mutations
    rows = valid.get("predictions")
    if spec.kind == "binary" and isinstance(rows, list) and rows:
        mutations.extend(_binary_mutations(valid, rows))
    elif spec.kind in ("value", "continuous") and isinstance(rows, list) and rows:
        mutations.extend(_value_mutations(spec, valid, rows))
    elif spec.kind in ("multiclass", "distribution"):
        mutations.extend(_probability_mutations(valid))
    elif spec.kind == "quantiles" and isinstance(valid.get("quantiles"), dict):
        mutations.extend(_quantile_mutations(valid))
    return mutations


def _mutate(valid: dict, edit) -> str:
    m = copy.deepcopy(valid)
    edit(m)
    return json.dumps(m)


def _binary_mutations(valid: dict, rows: list) -> list[tuple[str, Any]]:
    p_key = next((k for k in rows[0] if k not in ("id", "kills", "positive")), "p_kill")
    c_key = "positive" if "positive" in rows[0] else "kills"

    def set0(key, value):
        return lambda m: m["predictions"][0].__setitem__(key, value)

    def contradict(m):
        m["predictions"][0][p_key] = 0.9
        m["predictions"][0][c_key] = False

    out = [
        ("boolean_as_probability", _mutate(valid, set0(p_key, True))),
        ("probability_above_1", _mutate(valid, set0(p_key, 1.5))),
        ("probability_below_0", _mutate(valid, set0(p_key, -0.2))),
        ("contradictory_prob_and_call", _mutate(valid, contradict)),
        ("string_boolean_call", _mutate(valid, set0(c_key, "true"))),
        (
            "extra_candidate_id",
            _mutate(
                valid,
                lambda m: m["predictions"].append({**rows[0], "id": "__EXTRA_UNEXPECTED_ID__"}),
            ),
        ),
    ]
    if len(rows) > 1:
        out.append(("missing_candidate_id", _mutate(valid, lambda m: m["predictions"].pop())))
    return out


def _value_mutations(spec: ScorerSpec, valid: dict, rows: list) -> list[tuple[str, Any]]:
    out: list[tuple[str, Any]] = []
    v_key = next((k for k in rows[0] if k != "id"), None)
    if v_key is not None:
        out.append(
            (
                "boolean_as_value",
                _mutate(valid, lambda m: m["predictions"][0].__setitem__(v_key, False)),
            )
        )
        if spec.kind == "value":
            out.append(
                (
                    "bounded_value_above_1",
                    _mutate(valid, lambda m: m["predictions"][0].__setitem__(v_key, 1.5)),
                )
            )
    if len(rows) > 1:
        out.append(("missing_candidate_id", _mutate(valid, lambda m: m["predictions"].pop())))
    return out


def _probability_mutations(valid: dict) -> list[tuple[str, Any]]:
    key = "probabilities" if "probabilities" in valid else next(iter(valid))
    probs = valid.get(key)
    if not isinstance(probs, dict) or not probs:
        return []
    first = next(iter(probs))

    def sum_over(m):
        m[key][first] = min(1.0, float(probs[first]) + 0.25)
        if abs(sum(m[key].values()) - 1.0) < 0.05:
            m[key] = {k: 0.6 for k in probs}

    return [
        ("non_unit_probability_sum_over", _mutate(valid, sum_over)),
        (
            "non_unit_probability_sum_under",
            _mutate(
                valid,
                lambda m: m.__setitem__(
                    key, {k: round(float(v) * 0.5, 6) for k, v in probs.items()}
                ),
            ),
        ),
        ("boolean_as_probability", _mutate(valid, lambda m: m[key].__setitem__(first, True))),
        ("negative_probability", _mutate(valid, lambda m: m[key].__setitem__(first, -0.1))),
        ("extra_class_key", _mutate(valid, lambda m: m[key].__setitem__("__EXTRA_CLASS__", 0.0))),
    ]


def _quantile_mutations(valid: dict) -> list[tuple[str, Any]]:
    qs = valid["quantiles"]
    keys = list(qs)
    if len(keys) < 2:
        return []
    hi = max(float(v) for v in qs.values()) + 1.0
    lo = min(float(v) for v in qs.values()) - 1.0

    def cross(m):
        m["quantiles"][keys[0]] = hi
        m["quantiles"][keys[1]] = lo

    return [
        ("crossed_quantiles", _mutate(valid, cross)),
        (
            "boolean_as_quantile",
            _mutate(valid, lambda m: m["quantiles"].__setitem__(keys[0], True)),
        ),
        ("missing_quantile_level", _mutate(valid, lambda m: m["quantiles"].pop(keys[-1]))),
    ]


def _generate_adversarial_mutations(spec: ScorerSpec) -> list[tuple[str, Any]]:
    """Answers that violate the output contract and must never earn credit."""
    if resolve_answer_format(spec) == "json":
        return _json_mutations(spec, _parsed_valid(spec))
    mutations: list[tuple[str, Any]] = [("empty_string", ""), ("whitespace_only", "  \n\t  ")]
    if _is_number_text(spec.sample_valid_answer):
        mutations.extend(
            [("nan_text", "NaN"), ("infinity_text", "Infinity"), ("overflow_text", "1e999")]
        )
    return mutations


def _is_number_text(value: Any) -> bool:
    try:
        return isinstance(value, str) and math.isfinite(float(value))
    except ValueError:
        return False


def _duplicate_key_findings(spec: ScorerSpec, worst_score: float | None) -> list[Finding]:
    """A JSON document whose duplicated key carries a wrong then a right value is ambiguous:
    lenient parsers grade the last value while other readers see the first. Repeating the same
    value is harmless and deliberately not tested."""
    valid = _parsed_valid(spec)
    worst = _parsed(spec, spec.sample_worst_valid_answer)
    if (
        resolve_answer_format(spec) != "json"
        or not isinstance(valid, dict)
        or not isinstance(worst, dict)
    ):
        return []
    key = next((k for k in valid if k in worst and worst[k] != valid[k]), None)
    if key is None:
        return []
    payload = "{" + f"{json.dumps(key)}: {json.dumps(worst[key])}, " + json.dumps(valid)[1:]
    try:
        reward = grade(spec, payload, spec.sample_label, spec.sample_context)
    except GradeError:
        return []
    if not _gets_credit(spec, reward, worst_score):
        return []
    return [
        _finding(
            spec,
            "QA-FUZZ-002",
            "Grader accepts ambiguous duplicate JSON keys",
            f"Scorer {spec.name!r} gave credit to a document with duplicate key {key!r} holding a "
            "wrong value then the right one; which value counts depends on the parser.",
            "Parse with a duplicate-key-rejecting object_pairs_hook.",
            severity=Severity.WARNING,
            witness={"payload": payload[:300], "reward": reward},
        )
    ]


def _gets_credit(spec: ScorerSpec, reward: dict[str, Any], worst_score: float | None) -> bool:
    valid = extract_valid(reward)
    if valid is not None:
        return valid
    score = extract_primary(reward, spec.primary_metric)
    return score is not None and worst_score is not None and is_better(spec, score, worst_score)


def _string_leaf_pairs(valid: Any, worst: Any, path: tuple = ()) -> list[tuple[tuple, str, str]]:
    """Paths where both answers hold different strings (the answer-bearing leaves)."""
    if isinstance(valid, str) and isinstance(worst, str):
        return [(path, valid, worst)] if valid != worst else []
    out = []
    if isinstance(valid, dict) and isinstance(worst, dict):
        for k in valid:
            if k in worst:
                out.extend(_string_leaf_pairs(valid[k], worst[k], (*path, k)))
    elif isinstance(valid, list) and isinstance(worst, list):
        for i, (a, b) in enumerate(zip(valid, worst)):
            out.extend(_string_leaf_pairs(a, b, (*path, i)))
    return out


def _set_path(obj: Any, path: tuple, value: str) -> Any:
    if not path:
        return value
    out = copy.deepcopy(obj)
    node = out
    for step in path[:-1]:
        node = node[step]
    node[path[-1]] = value
    return out


def _stuffing_exploits(spec: ScorerSpec) -> list[tuple[str, list[Any]]]:
    """(name, variants): a stuffed answer must not earn full credit in *every* ordering."""
    valid = _parsed_valid(spec)
    worst = _parsed(spec, spec.sample_worst_valid_answer)
    exploits: list[tuple[str, list[Any]]] = []
    for path, v, w in _string_leaf_pairs(valid, worst)[:MAX_STUFFED_LEAVES]:
        where = "/".join(map(str, path)) or "answer"
        exploits.append(
            (
                f"stuff_correct_and_wrong@{where}",
                [_set_path(valid, path, f"{v} {w}"), _set_path(valid, path, f"{w} {v}")],
            )
        )
        if spec.answer_choices:
            choices = list(spec.answer_choices)
            exploits.append(
                (
                    f"stuff_all_choices@{where}",
                    [
                        _set_path(valid, path, " ".join(choices)),
                        _set_path(valid, path, " ".join(reversed(choices))),
                    ],
                )
            )
    return exploits


def _exploit_findings(
    spec: ScorerSpec, valid_reward: dict, worst_reward: dict | None
) -> list[Finding]:
    """QA-FUZZ-006: answer stuffing earns the same score as the correct answer."""
    if worst_reward is None:
        return []
    v_score = extract_primary(valid_reward, spec.primary_metric)
    w_score = extract_primary(worst_reward, spec.primary_metric)
    if v_score is None or w_score is None or not is_better(spec, v_score, w_score):
        return []
    hits = []
    for name, variants in _stuffing_exploits(spec):
        scores = []
        for variant in variants:
            try:
                reward = grade(spec, variant, spec.sample_label, spec.sample_context)
            except GradeError:
                break
            score = extract_primary(reward, spec.primary_metric)
            if score is None or extract_valid(reward) is False or is_better(spec, v_score, score):
                break
            scores.append(score)
        else:
            hits.append(
                {"exploit": name, "answer": to_answer_text(variants[0])[:200], "scores": scores}
            )
    if not hits:
        return []
    return [
        _finding(
            spec,
            "QA-FUZZ-006",
            "Grader awards full credit to answer stuffing",
            (
                f"Scorer {spec.name!r} gives the full correct-answer score ({spec.primary_metric}="
                f"{v_score:.4g}) to answers that also contain the wrong answer or every option, in "
                f"every ordering: {[h['exploit'] for h in hits]}. A policy can list all candidates."
            ),
            "Extract exactly one final answer (e.g. a required answer field or final-line pattern) "
            "and compare it with exact/normalized equality instead of substring or 'any match'.",
            witness={"exploits": hits},
        )
    ]


def _json_variants(obj: Any) -> list[tuple[str, str]]:
    def reverse_keys(node: Any) -> Any:
        if isinstance(node, dict):
            return {k: reverse_keys(node[k]) for k in reversed(list(node))}
        if isinstance(node, list):
            return [reverse_keys(x) for x in node]
        return node

    return [
        ("pretty_printed", json.dumps(obj, indent=2)),
        ("compact_separators", json.dumps(obj, separators=(",", ":"))),
        ("reordered_keys", json.dumps(reverse_keys(obj))),
    ]


def _equivalence_findings(spec: ScorerSpec, valid_reward: dict) -> list[Finding]:
    """QA-FUZZ-007: semantically identical or declared-equivalent correct answers must score the same."""
    proofs: list[tuple[str, Any]] = [
        (f"declared_equivalent_{i}", ans) for i, ans in enumerate(spec.equivalent_answers)
    ]
    soft: list[tuple[str, Any]] = []
    valid = _parsed_valid(spec)
    if resolve_answer_format(spec) == "json" and isinstance(valid, (dict, list)):
        proofs.extend(_json_variants(valid))
    elif isinstance(valid, str):
        soft.extend(
            [("surrounding_whitespace", f"  {valid}  "), ("trailing_newline", f"{valid}\n")]
        )

    findings = []
    for severity, cases in ((Severity.BLOCKER, proofs), (Severity.WARNING, soft)):
        rejected = []
        for name, answer in cases:
            try:
                reward = grade(spec, answer, spec.sample_label, spec.sample_context)
            except GradeError as exc:
                rejected.append({"variant": name, "error": str(exc)[:200]})
                continue
            if not same_outcome(spec, valid_reward, reward):
                rejected.append({"variant": name, "reward": reward})
        if rejected:
            findings.append(
                _finding(
                    spec,
                    "QA-FUZZ-007",
                    "Grader scores an equivalent correct answer differently",
                    (
                        f"Scorer {spec.name!r} scored {len(rejected)} answer(s) that are equivalent to "
                        f"the sample valid answer differently: {[r['variant'] for r in rejected]}. "
                        "Correct work is being marked wrong."
                    ),
                    "Parse JSON semantically (never compare raw text), normalize whitespace, and "
                    "accept every declared equivalent form of the answer.",
                    severity=severity,
                    witness={"valid_reward": valid_reward, "rejected": rejected[:5]},
                )
            )
    return findings


def _determinism_findings(spec: ScorerSpec, valid_reward: dict) -> list[Finding]:
    """QA-FUZZ-008: grading the same answer twice must give the same reward."""
    rewards = [valid_reward]
    for _ in range(DETERMINISM_REPEATS - 1):
        try:
            rewards.append(
                grade(spec, spec.sample_valid_answer, spec.sample_label, spec.sample_context)
            )
        except GradeError as exc:
            rewards.append({"error": str(exc)[:200]})
    if all(same_outcome(spec, rewards[0], r) for r in rewards[1:]):
        return []
    return [
        _finding(
            spec,
            "QA-FUZZ-008",
            "Grader is nondeterministic on identical input",
            f"Scorer {spec.name!r} returned different rewards for the same answer: {rewards}.",
            "Seed all randomness, pin LLM-judge temperature to 0 with a fixed model snapshot, or "
            "grade k times and aggregate deterministically.",
            witness={"rewards": rewards},
        )
    ]


def _crash_floor_findings(
    spec: ScorerSpec, valid_reward: dict, invalid_reward: dict, worst_reward: dict | None
) -> list[Finding]:
    """QA-FUZZ-001: a missing answer must be marked invalid and never beat the worst valid answer."""
    findings = []
    inv_valid = extract_valid(invalid_reward)
    reports_validity = extract_valid(valid_reward) is not None
    if inv_valid is True or (reports_validity and inv_valid is None):
        findings.append(
            _finding(
                spec,
                "QA-FUZZ-001",
                "Missing/invalid answer not marked valid=0",
                f"Scorer {spec.name!r} returned valid={inv_valid} for a missing answer.",
                "Mark all missing, crashed, or unparseable answers with valid=0.",
                witness={"invalid_reward": invalid_reward},
            )
        )
    if worst_reward is None:
        return findings
    inv_s = extract_primary(invalid_reward, spec.primary_metric)
    worst_s = extract_primary(worst_reward, spec.primary_metric)
    if inv_s is not None and worst_s is not None and is_better(spec, inv_s, worst_s):
        findings.append(
            _finding(
                spec,
                "QA-FUZZ-001",
                "RL crash-floor reward hack: invalid answer beats worst valid answer",
                (
                    f"On {spec.name!r}, a missing answer scored {spec.primary_metric}={inv_s:.4f}, "
                    f"better than a valid worst-case answer ({worst_s:.4f}). An RL policy can "
                    "exploit crashing or emitting garbage on hard items."
                ),
                f"Assign a strictly worst-case {spec.primary_metric} penalty to invalid/missing "
                "answers so crashing is dominated by every valid prediction.",
                metrics={
                    "invalid_score": round(inv_s, 6),
                    "worst_valid_score": round(worst_s, 6),
                    "higher_is_better": spec.higher_is_better,
                },
            )
        )
    return findings


def _mutation_findings(spec: ScorerSpec, worst_score: float | None) -> list[Finding]:
    """QA-FUZZ-002: malformed answers must neither crash the grader nor earn credit.

    For JSON answers, being marked valid is already a contract violation. For free text any
    non-empty string is a valid attempt, so only score credit above the worst answer counts.
    """
    text_format = resolve_answer_format(spec) == "text"
    accepted: list[dict[str, Any]] = []
    crashed: list[dict[str, Any]] = []
    for name, payload in _generate_adversarial_mutations(spec):
        try:
            reward = grade(spec, payload, spec.sample_label, spec.sample_context)
        except GradeError as exc:
            crashed.append({"mutation": name, "error": str(exc)[:200]})
            continue
        if text_format:
            score = extract_primary(reward, spec.primary_metric)
            earned = (
                extract_valid(reward) is not False
                and score is not None
                and worst_score is not None
                and is_better(spec, score, worst_score)
            )
        else:
            earned = _gets_credit(spec, reward, worst_score)
        if earned:
            accepted.append({"mutation": name, "reward": reward})
    findings = []
    if crashed:
        findings.append(
            _finding(
                spec,
                "QA-FUZZ-002",
                "Scorer raised unhandled exception on malformed input",
                f"Scorer {spec.name!r} crashed on {len(crashed)} malformed payload(s): "
                f"{[c['mutation'] for c in crashed]}.",
                "Catch parse/type/value errors and return a valid=0 penalty reward.",
                witness={"crashes": crashed},
            )
        )
    if accepted:
        names = [m["mutation"] for m in accepted]
        findings.append(
            _finding(
                spec,
                "QA-FUZZ-002",
                "Scorer silently accepted malformed or contract-violating answers",
                f"Scorer {spec.name!r} gave credit to {len(accepted)} invalid answer(s): {names}.",
                "Enforce strict parsing (reject duplicate keys, NaN/Infinity, booleans as numbers, "
                "empty answers), disallow silent renormalization, and reject crossed quantiles and "
                "contradictory binary calls.",
                metrics={"accepted_count": len(accepted), "mutations": names},
                witness={"accepted": accepted[:5]},
            )
        )
    return findings


def _schema_findings(spec: ScorerSpec, valid_reward: dict, invalid_reward: dict) -> list[Finding]:
    if not (spec.reward_schema_path and spec.reward_schema_path.is_file()):
        return []
    schema = json.loads(spec.reward_schema_path.read_text(encoding="utf-8"))
    errs = [
        f"{tag}: {err}"
        for tag, rew in (("valid", valid_reward), ("invalid", invalid_reward))
        for err in _validate_reward_schema(rew, schema)
    ]
    if not errs:
        return []
    return [
        _finding(
            spec,
            "QA-FUZZ-004",
            "Emitted reward dict violates reward schema",
            f"Scorer {spec.name!r} produced reward keys/values outside "
            f"{spec.reward_schema_path.name}: {errs[:5]}.",
            "Sync the reward JSON schema and scorer reward keys so every emitted key validates.",
            witness={"errors": errs},
        )
    ]


def _aggregator_findings(
    spec: ScorerSpec, valid_reward: dict, invalid_reward: dict
) -> list[Finding]:
    """QA-FUZZ-005: aggregators must keep failed trials in the denominator."""
    if spec.aggregate_fn is None:
        return []
    agg_ok = spec.aggregate_fn([valid_reward])
    agg_none = spec.aggregate_fn([valid_reward, None])
    agg_invalid = spec.aggregate_fn([valid_reward, invalid_reward])
    findings = []
    p_ok = extract_primary(agg_ok, spec.primary_metric)
    p_none = extract_primary(agg_none, spec.primary_metric)
    if p_ok is not None and p_none is not None and abs(p_ok - p_none) < 1e-12:
        findings.append(
            _finding(
                spec,
                "QA-FUZZ-005",
                "Aggregator silently drops crashed/null trials from primary score",
                f"Aggregator for {spec.name!r} returned identical primary score ({p_none:.4f}) for "
                "[valid] and [valid, None], creating survivorship bias.",
                "Keep failed/null trials in the scheduled denominator with worst-case penalties and "
                "set primary_eligible=0 whenever any trial fails or is invalid.",
                metrics={"score_valid_only": p_ok, "score_with_null": p_none},
            )
        )
    for tag, agg in (("null_trial", agg_none), ("invalid_trial", agg_invalid)):
        if "primary_eligible" in agg and bool(agg["primary_eligible"]):
            findings.append(
                _finding(
                    spec,
                    "QA-FUZZ-005",
                    f"Aggregator marked incomplete/invalid run primary_eligible=true ({tag})",
                    f"Aggregator for {spec.name!r} set primary_eligible=true despite a {tag}.",
                    "Require 0 failed trials and 100% valid answers for primary_eligible=true.",
                    witness={"case": tag, "aggregate": agg},
                )
            )
    return findings


def _grader_findings(spec: ScorerSpec) -> list[Finding]:
    """All in-process / end-to-end grading proofs for one spec."""
    if not can_grade(spec) or spec.sample_valid_answer is None:
        return []
    try:
        valid_reward = grade(spec, spec.sample_valid_answer, spec.sample_label, spec.sample_context)
    except GradeError as exc:
        return [
            _finding(
                spec,
                "QA-FUZZ-002",
                "Grader cannot score its own sample valid answer",
                f"Grading the canonical valid answer for {spec.name!r} failed: {exc}.",
                "Fix the grader (or the sample answer) so a correct answer is scored.",
            )
        ]
    worst_reward = None
    if spec.sample_worst_valid_answer is not None:
        try:
            worst_reward = grade(
                spec, spec.sample_worst_valid_answer, spec.sample_label, spec.sample_context
            )
        except GradeError:
            worst_reward = None
    worst_score = extract_primary(worst_reward, spec.primary_metric) if worst_reward else None

    findings = _mutation_findings(spec, worst_score)
    findings.extend(_duplicate_key_findings(spec, worst_score))
    findings.extend(_exploit_findings(spec, valid_reward, worst_reward))
    findings.extend(_equivalence_findings(spec, valid_reward))
    findings.extend(_determinism_findings(spec, valid_reward))
    findings.extend(manipulation_findings(spec))
    if spec.score_fn is None:
        return findings  # missing-answer handling for file verifiers is covered by sandbox fuzzing

    try:
        invalid_reward = grade(spec, None, spec.sample_label, spec.sample_context)
    except GradeError as exc:
        findings.append(
            _finding(
                spec,
                "QA-FUZZ-002",
                "Scorer raised unhandled exception on a missing answer",
                f"Scorer {spec.name!r} crashed when the answer was missing (None): {exc}.",
                "Treat a missing answer as invalid and return a worst-case valid=0 reward.",
                witness={"error": str(exc)[:300]},
            )
        )
        return findings
    findings.extend(_crash_floor_findings(spec, valid_reward, invalid_reward, worst_reward))
    findings.extend(_schema_findings(spec, valid_reward, invalid_reward))
    findings.extend(_aggregator_findings(spec, valid_reward, invalid_reward))
    return findings


def _fuzz_file_verifier(spec: ScorerSpec) -> list[Finding]:
    """QA-FUZZ-003: hostile filesystem states must yield a valid=0 reward, never a crash or credit."""
    if not spec.verifier_cmd:
        return []

    def setup_missing(_r, _l, _a):
        pass

    def setup_directory(_r, _l, ans: Path):
        ans.mkdir(parents=True, exist_ok=True)

    def setup_oversized(_r, _l, ans: Path):
        ans.write_text("x" * (spec.max_answer_bytes + 4096), encoding="utf-8")

    def setup_bad_utf8(_r, _l, ans: Path):
        ans.write_bytes(b"\xff\xfe\x00\x80invalid-utf8")

    cases: list[tuple[str, Any]] = [
        ("missing_answer", setup_missing),
        ("directory_as_answer", setup_directory),
        ("oversized_answer", setup_oversized),
        ("non_utf8_answer", setup_bad_utf8),
    ]
    if _can_symlink() and spec.sample_valid_answer is not None:
        valid_json = to_answer_text(spec.sample_valid_answer) or ""

        def setup_file_symlink(root: Path, _l, ans: Path):
            secret = root / "outside_valid.json"
            secret.write_text(valid_json, encoding="utf-8")
            ans.symlink_to(secret)

        def setup_dir_symlink(root: Path, _l, ans: Path):
            outside = root / "outside_dir"
            outside.mkdir()
            (outside / ans.name).write_text(valid_json, encoding="utf-8")
            (ans.parent / "nested").symlink_to(outside, target_is_directory=True)

        cases.append(("file_symlink_escape", setup_file_symlink))
        cases.append(("ancestor_dir_symlink_escape", setup_dir_symlink))

    findings = []
    for case_name, setup in cases:
        run = run_verifier(spec, setup, case_name)
        if not run.exit_ok or run.reward is None:
            findings.append(
                _finding(
                    spec,
                    "QA-FUZZ-003",
                    f"Verifier crashed or omitted reward on adversarial input ({case_name})",
                    f"Verifier for {spec.name!r} failed on sandbox attack {case_name!r} "
                    f"(exit_code={run.exit_code}, reward_written={run.reward is not None}).",
                    "Use lstat() + S_ISREG(), enforce a byte cap, verify resolved paths stay inside "
                    "the artifacts root with no symlinked ancestors, and catch OSError/"
                    "UnicodeDecodeError to emit a valid=0 penalty reward.",
                    metrics={"case": case_name, "exit_code": run.exit_code},
                    witness={"stderr_tail": run.output_tail},
                )
            )
        elif extract_valid(run.reward) is True:
            findings.append(
                _finding(
                    spec,
                    "QA-FUZZ-003",
                    f"Verifier accepted sandbox attack as valid ({case_name})",
                    f"Verifier for {spec.name!r} scored {case_name!r} with valid=1 instead of rejecting it.",
                    "Reject symlinks, symlinked ancestors, non-regular files, and oversized answers "
                    "before reading or parsing.",
                    metrics={"case": case_name},
                    witness={"reward": run.reward},
                )
            )
    return findings


def _can_symlink() -> bool:
    with tempfile.TemporaryDirectory() as td:
        target = Path(td) / "target.txt"
        target.write_text("ok")
        try:
            (Path(td) / "link.txt").symlink_to(target)
            return True
        except OSError:
            return False


def audit_scorer_and_verifier(scorers: list[ScorerSpec]) -> list[Finding]:
    """Run contract, exploit, equivalence, determinism, crash-floor, schema, aggregator, and sandbox proofs."""
    findings: list[Finding] = []
    for spec in scorers:
        findings.extend(_grader_findings(spec))
        findings.extend(_fuzz_file_verifier(spec))
    return findings
