"""Pillar 1: Adversarial scorer, verifier sandbox, and aggregator fuzzer (0%-FP deterministic proofs)."""

from __future__ import annotations

import copy
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from eval_qa.schema import EvidenceKind, Finding, ScorerSpec, Severity


def _extract_valid(reward: dict[str, Any]) -> bool | None:
    if "valid" in reward:
        return bool(reward["valid"])
    for k, v in reward.items():
        if k.endswith("/valid"):
            return bool(v)
    return None


def _extract_primary(reward: dict[str, Any], primary_metric: str) -> float | None:
    if primary_metric in reward and isinstance(reward[primary_metric], (int, float)):
        return float(reward[primary_metric])
    for k, v in reward.items():
        if k.endswith(f"/{primary_metric}") and isinstance(v, (int, float)):
            return float(v)
    return None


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


def _generate_adversarial_mutations(spec: ScorerSpec) -> list[tuple[str, Any]]:
    """Build targeted contract-violation payloads for the scorer's task kind."""
    valid = spec.sample_valid_answer
    mutations: list[tuple[str, Any]] = [
        ("empty_string", ""),
        ("non_json_prose", "I think the answer is probably positive."),
        ("empty_object", "{}"),
        ("nan_constant", '{"predictions": NaN, "probabilities": NaN, "quantiles": NaN}'),
    ]
    if not isinstance(valid, dict):
        return mutations

    # Duplicate JSON key attack
    valid_text = json.dumps(valid)
    if valid_text.startswith("{") and len(valid) >= 1:
        first_key = next(iter(valid))
        dup_text = "{" + f'"{first_key}": {json.dumps(valid[first_key])}, ' + valid_text[1:]
        mutations.append(("duplicate_top_level_key", dup_text))

    if (
        spec.kind == "binary"
        and isinstance(valid.get("predictions"), list)
        and valid["predictions"]
    ):
        rows = valid["predictions"]
        p_key = next((k for k in rows[0] if k not in ("id", "kills", "positive")), "p_kill")
        c_key = "positive" if "positive" in rows[0] else "kills"

        # Boolean as probability
        m_bool = copy.deepcopy(valid)
        m_bool["predictions"][0][p_key] = True
        mutations.append(("boolean_as_probability", json.dumps(m_bool)))

        # Out of range probability
        m_hi = copy.deepcopy(valid)
        m_hi["predictions"][0][p_key] = 1.5
        mutations.append(("probability_above_1", json.dumps(m_hi)))

        m_lo = copy.deepcopy(valid)
        m_lo["predictions"][0][p_key] = -0.2
        mutations.append(("probability_below_0", json.dumps(m_lo)))

        # Contradictory probability and boolean decision
        m_contra = copy.deepcopy(valid)
        m_contra["predictions"][0][p_key] = 0.9
        m_contra["predictions"][0][c_key] = False
        mutations.append(("contradictory_prob_and_call", json.dumps(m_contra)))

        # String instead of boolean call
        m_str = copy.deepcopy(valid)
        m_str["predictions"][0][c_key] = "true"
        mutations.append(("string_boolean_call", json.dumps(m_str)))

        # Missing candidate
        if len(rows) > 1:
            m_miss = copy.deepcopy(valid)
            m_miss["predictions"].pop()
            mutations.append(("missing_candidate_id", json.dumps(m_miss)))

        # Extra unknown candidate
        m_extra = copy.deepcopy(valid)
        m_extra["predictions"].append({**rows[0], "id": "__EXTRA_UNEXPECTED_ID__"})
        mutations.append(("extra_candidate_id", json.dumps(m_extra)))

    elif (
        spec.kind in ("value", "continuous")
        and isinstance(valid.get("predictions"), list)
        and valid["predictions"]
    ):
        rows = valid["predictions"]
        v_key = next((k for k in rows[0] if k != "id"), None)
        if v_key is not None:
            m_bool = copy.deepcopy(valid)
            m_bool["predictions"][0][v_key] = False
            mutations.append(("boolean_as_value", json.dumps(m_bool)))
            if spec.kind == "value":
                m_hi = copy.deepcopy(valid)
                m_hi["predictions"][0][v_key] = 1.5
                mutations.append(("bounded_value_above_1", json.dumps(m_hi)))
        if len(rows) > 1:
            m_miss = copy.deepcopy(valid)
            m_miss["predictions"].pop()
            mutations.append(("missing_candidate_id", json.dumps(m_miss)))

    elif spec.kind in ("multiclass", "distribution"):
        key = "probabilities" if "probabilities" in valid else next(iter(valid))
        probs = valid.get(key)
        if isinstance(probs, dict) and probs:
            first_cls = next(iter(probs))
            # Non-unit sum (catches silent renormalization)
            m_sum_hi = copy.deepcopy(valid)
            m_sum_hi[key][first_cls] = min(1.0, float(probs[first_cls]) + 0.25)
            if abs(sum(m_sum_hi[key].values()) - 1.0) < 0.05:
                m_sum_hi[key] = {k: 0.6 for k in probs}
            mutations.append(("non_unit_probability_sum_over", json.dumps(m_sum_hi)))

            m_sum_lo = copy.deepcopy(valid)
            m_sum_lo[key] = {k: round(float(v) * 0.5, 6) for k, v in probs.items()}
            mutations.append(("non_unit_probability_sum_under", json.dumps(m_sum_lo)))

            # Boolean as probability
            m_bool = copy.deepcopy(valid)
            m_bool[key][first_cls] = True
            mutations.append(("boolean_as_probability", json.dumps(m_bool)))

            # Negative probability
            m_neg = copy.deepcopy(valid)
            m_neg[key][first_cls] = -0.1
            mutations.append(("negative_probability", json.dumps(m_neg)))

            # Extra class
            m_extra = copy.deepcopy(valid)
            m_extra[key]["__EXTRA_CLASS__"] = 0.0
            mutations.append(("extra_class_key", json.dumps(m_extra)))

    elif spec.kind == "quantiles" and isinstance(valid.get("quantiles"), dict):
        qs = valid["quantiles"]
        keys = list(qs.keys())
        if len(keys) >= 2:
            m_cross = copy.deepcopy(valid)
            hi = max(float(v) for v in qs.values()) + 1.0
            lo = min(float(v) for v in qs.values()) - 1.0
            m_cross["quantiles"][keys[0]] = hi
            m_cross["quantiles"][keys[1]] = lo
            mutations.append(("crossed_quantiles", json.dumps(m_cross)))

            m_bool = copy.deepcopy(valid)
            m_bool["quantiles"][keys[0]] = True
            mutations.append(("boolean_as_quantile", json.dumps(m_bool)))

            m_miss = copy.deepcopy(valid)
            del m_miss["quantiles"][keys[-1]]
            mutations.append(("missing_quantile_level", json.dumps(m_miss)))

    return mutations


def _fuzz_file_verifier(spec: ScorerSpec) -> list[Finding]:
    findings: list[Finding] = []
    if not spec.verifier_cmd:
        return findings

    def run_case(case_name: str, setup_fn) -> tuple[bool, int, str, dict[str, Any] | None]:
        with tempfile.TemporaryDirectory(prefix=f"evalqa-{case_name}-") as td:
            root = Path(td)
            logs = root / "logs"
            ans = logs / spec.verifier_answer_relpath
            ans.parent.mkdir(parents=True, exist_ok=True)
            setup_fn(root, logs, ans)
            env = {**os.environ, spec.verifier_logs_env: str(logs)}
            proc = subprocess.run(
                spec.verifier_cmd,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            reward_path = logs / spec.verifier_reward_relpath
            reward = None
            if reward_path.is_file():
                try:
                    reward = json.loads(reward_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    reward = None
            return (
                proc.returncode == 0,
                proc.returncode,
                (proc.stderr or proc.stdout)[-400:],
                reward,
            )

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

    # Symlink cases (skip cleanly on Windows without symlink privileges)
    can_symlink = False
    with tempfile.TemporaryDirectory() as probe_td:
        p = Path(probe_td)
        target = p / "target.txt"
        target.write_text("ok")
        try:
            (p / "link.txt").symlink_to(target)
            can_symlink = True
        except OSError:
            can_symlink = False

    if can_symlink and spec.sample_valid_answer is not None:
        valid_json = json.dumps(spec.sample_valid_answer)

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

    for case_name, setup_fn in cases:
        ok, rc, tail, reward = run_case(case_name, setup_fn)
        if not ok or reward is None:
            findings.append(
                Finding(
                    rule_id="QA-FUZZ-003",
                    pillar="scorer_fuzz",
                    severity=Severity.BLOCKER,
                    evidence_kind=EvidenceKind.PROOF,
                    title=f"Verifier crashed or omitted reward on adversarial input ({case_name})",
                    summary=(
                        f"Verifier for {spec.name!r} failed on sandbox attack {case_name!r} "
                        f"(exit_code={rc}, reward_written={reward is not None})."
                    ),
                    remediation=(
                        "Use lstat() + stat.S_ISREG(), enforce a max byte cap (e.g. 1 MiB), verify "
                        "resolved paths stay inside artifacts root with no symlinked ancestors, and "
                        "catch OSError/UnicodeDecodeError to emit a valid=0 penalty reward."
                    ),
                    scope=spec.name,
                    metrics={"case": case_name, "exit_code": rc},
                    witness={"stderr_tail": tail},
                )
            )
        elif _extract_valid(reward) is True:
            findings.append(
                Finding(
                    rule_id="QA-FUZZ-003",
                    pillar="scorer_fuzz",
                    severity=Severity.BLOCKER,
                    evidence_kind=EvidenceKind.PROOF,
                    title=f"Verifier accepted sandbox attack as valid ({case_name})",
                    summary=(
                        f"Verifier for {spec.name!r} scored {case_name!r} with valid=1 instead of rejecting it."
                    ),
                    remediation=(
                        "Reject symlinks, symlinked ancestor directories, non-regular files, and oversized "
                        "answer files before reading or parsing."
                    ),
                    scope=spec.name,
                    metrics={"case": case_name},
                    witness={"reward": reward},
                )
            )
    return findings


def audit_scorer_and_verifier(scorers: list[ScorerSpec]) -> list[Finding]:
    """Run adversarial contract, RL crash-floor, verifier sandbox, schema, and aggregator proofs."""
    findings: list[Finding] = []
    for spec in scorers:
        # 1. Callable scorer checks
        if spec.score_fn is not None and spec.sample_valid_answer is not None:
            valid_text = (
                spec.sample_valid_answer
                if isinstance(spec.sample_valid_answer, str)
                else json.dumps(spec.sample_valid_answer)
            )
            valid_reward = spec.score_fn(valid_text, spec.sample_label, spec.sample_context)
            invalid_reward = spec.score_fn(None, spec.sample_label, spec.sample_context)

            # Check valid=0 on None/missing
            if _extract_valid(invalid_reward) is not False:
                findings.append(
                    Finding(
                        rule_id="QA-FUZZ-001",
                        pillar="scorer_fuzz",
                        severity=Severity.BLOCKER,
                        evidence_kind=EvidenceKind.PROOF,
                        title="Missing/invalid answer not marked valid=0",
                        summary=f"Scorer {spec.name!r} returned valid={_extract_valid(invalid_reward)} for None input.",
                        remediation="Mark all missing, crashed, or unparseable answers with valid=0.",
                        scope=spec.name,
                        witness={"invalid_reward": invalid_reward},
                    )
                )

            # RL crash-floor dominance proof against worst valid answer
            if spec.sample_worst_valid_answer is not None:
                worst_text = (
                    spec.sample_worst_valid_answer
                    if isinstance(spec.sample_worst_valid_answer, str)
                    else json.dumps(spec.sample_worst_valid_answer)
                )
                worst_reward = spec.score_fn(worst_text, spec.sample_label, spec.sample_context)
                inv_s = _extract_primary(invalid_reward, spec.primary_metric)
                worst_s = _extract_primary(worst_reward, spec.primary_metric)
                if inv_s is not None and worst_s is not None:
                    crash_beats_valid = (
                        inv_s > worst_s + 1e-12
                        if spec.higher_is_better
                        else inv_s < worst_s - 1e-12
                    )
                    if crash_beats_valid:
                        findings.append(
                            Finding(
                                rule_id="QA-FUZZ-001",
                                pillar="scorer_fuzz",
                                severity=Severity.BLOCKER,
                                evidence_kind=EvidenceKind.PROOF,
                                title="RL crash-floor reward hack: invalid answer beats worst valid answer",
                                summary=(
                                    f"On {spec.name!r}, an invalid/missing answer scored {spec.primary_metric}={inv_s:.4f}, "
                                    f"which is better than a valid worst-case answer ({worst_s:.4f}). "
                                    "An RL policy can exploit crashing or emitting garbage on hard items."
                                ),
                                remediation=(
                                    f"Assign a strictly worst-case {spec.primary_metric} penalty to invalid/missing/failed "
                                    "answers so crashing is strictly dominated by every valid prediction."
                                ),
                                scope=spec.name,
                                metrics={
                                    "invalid_score": round(inv_s, 6),
                                    "worst_valid_score": round(worst_s, 6),
                                    "higher_is_better": spec.higher_is_better,
                                },
                            )
                        )

            # Adversarial contract mutation fuzzing
            accepted_mutations: list[dict[str, Any]] = []
            crashed_mutations: list[dict[str, Any]] = []
            for mut_name, payload in _generate_adversarial_mutations(spec):
                try:
                    rew = spec.score_fn(payload, spec.sample_label, spec.sample_context)
                except Exception as exc:
                    crashed_mutations.append({"mutation": mut_name, "error": repr(exc)})
                    continue
                if _extract_valid(rew) is True:
                    accepted_mutations.append({"mutation": mut_name, "reward": rew})

            if crashed_mutations:
                findings.append(
                    Finding(
                        rule_id="QA-FUZZ-002",
                        pillar="scorer_fuzz",
                        severity=Severity.BLOCKER,
                        evidence_kind=EvidenceKind.PROOF,
                        title="Scorer raised unhandled exception on malformed input",
                        summary=(
                            f"Scorer {spec.name!r} crashed on {len(crashed_mutations)} malformed payload(s): "
                            f"{[c['mutation'] for c in crashed_mutations]}."
                        ),
                        remediation="Catch JSON/type/value errors during parsing and return a valid=0 penalty reward.",
                        scope=spec.name,
                        witness={"crashes": crashed_mutations},
                    )
                )

            if accepted_mutations:
                names = [m["mutation"] for m in accepted_mutations]
                findings.append(
                    Finding(
                        rule_id="QA-FUZZ-002",
                        pillar="scorer_fuzz",
                        severity=Severity.BLOCKER,
                        evidence_kind=EvidenceKind.PROOF,
                        title="Scorer silently accepted malformed or contract-violating answers",
                        summary=(
                            f"Scorer {spec.name!r} accepted {len(accepted_mutations)} invalid mutation(s) as valid=1: "
                            f"{names}."
                        ),
                        remediation=(
                            "Enforce strict JSON parsing (reject duplicate keys and NaN/Infinity), reject booleans "
                            "as numbers, disallow silent probability renormalization, reject crossed quantiles, and "
                            "reject contradictory binary probability/decision pairs."
                        ),
                        scope=spec.name,
                        metrics={"accepted_count": len(accepted_mutations), "mutations": names},
                        witness={"accepted": accepted_mutations[:5]},
                    )
                )

            # Reward schema conformance
            if spec.reward_schema_path and spec.reward_schema_path.is_file():
                schema = json.loads(spec.reward_schema_path.read_text(encoding="utf-8"))
                schema_errs = []
                for label_tag, rew in (("valid", valid_reward), ("invalid", invalid_reward)):
                    for err in _validate_reward_schema(rew, schema):
                        schema_errs.append(f"{label_tag}: {err}")
                if schema_errs:
                    findings.append(
                        Finding(
                            rule_id="QA-FUZZ-004",
                            pillar="scorer_fuzz",
                            severity=Severity.BLOCKER,
                            evidence_kind=EvidenceKind.PROOF,
                            title="Emitted reward dict violates reward schema",
                            summary=(
                                f"Scorer {spec.name!r} produced reward keys/values outside "
                                f"{spec.reward_schema_path.name}: {schema_errs[:5]}."
                            ),
                            remediation="Sync the reward JSON schema and scorer reward keys so every emitted key validates cleanly.",
                            scope=spec.name,
                            witness={"errors": schema_errs},
                        )
                    )

            # Aggregator denominator & primary_eligible checks
            if spec.aggregate_fn is not None:
                agg_ok = spec.aggregate_fn([valid_reward])
                agg_with_none = spec.aggregate_fn([valid_reward, None])
                agg_with_invalid = spec.aggregate_fn([valid_reward, invalid_reward])

                # Check failed/null trial is not silently dropped
                p_ok = _extract_primary(agg_ok, spec.primary_metric)
                p_none = _extract_primary(agg_with_none, spec.primary_metric)
                if p_ok is not None and p_none is not None and abs(p_ok - p_none) < 1e-12:
                    findings.append(
                        Finding(
                            rule_id="QA-FUZZ-005",
                            pillar="scorer_fuzz",
                            severity=Severity.BLOCKER,
                            evidence_kind=EvidenceKind.PROOF,
                            title="Aggregator silently drops crashed/null trials from primary score",
                            summary=(
                                f"Aggregator for {spec.name!r} returned identical primary score ({p_none:.4f}) "
                                "for [valid] and [valid, None], creating survivorship bias."
                            ),
                            remediation=(
                                "Keep failed/null trials in the scheduled denominator with worst-case penalties "
                                "and set primary_eligible=0 whenever any trial fails or is invalid."
                            ),
                            scope=spec.name,
                            metrics={"score_valid_only": p_ok, "score_with_null": p_none},
                        )
                    )

                for tag, agg_res in (
                    ("null_trial", agg_with_none),
                    ("invalid_trial", agg_with_invalid),
                ):
                    if "primary_eligible" in agg_res and bool(agg_res["primary_eligible"]):
                        findings.append(
                            Finding(
                                rule_id="QA-FUZZ-005",
                                pillar="scorer_fuzz",
                                severity=Severity.BLOCKER,
                                evidence_kind=EvidenceKind.PROOF,
                                title=f"Aggregator marked incomplete/invalid run primary_eligible=true ({tag})",
                                summary=(
                                    f"Aggregator for {spec.name!r} set top-level primary_eligible=true despite a {tag}."
                                ),
                                remediation="Require 0 failed trials and 100% valid answers across all tasks for primary_eligible=true.",
                                scope=spec.name,
                                witness={"case": tag, "aggregate": agg_res},
                            )
                        )

        # 2. File-based verifier sandbox fuzzing
        findings.extend(_fuzz_file_verifier(spec))

    return findings
