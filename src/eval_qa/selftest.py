"""Seeded-defect corpus: measures eval-qa's own recall per error class and its false-positive rate.

Each defect case reproduces one known failure mode of real benchmarks in miniature and names the
rule that must fire. Clean controls must produce no BLOCKER or WARNING. A null-data simulation
measures the family-wise false-positive rate of the statistical probes.
"""

from __future__ import annotations

import itertools
import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable

from scipy.stats import binomtest

from eval_qa.config import AuditConfig, Thresholds
from eval_qa.runner import run_audit
from eval_qa.schema import (
    DatasetBundle,
    ItemRecord,
    RunBundle,
    SandboxSpec,
    ScorerSpec,
    Severity,
    TaskCheck,
    TrialRecord,
)
from eval_qa.selftest_eval_types import (
    CaseSpec,
    control_specs,
    defect_specs,
    pairwise_null_runs,
)


@dataclass(frozen=True)
class Case:
    name: str
    error_class: str  # "clean" for controls
    expected_rule: str | None
    build: Callable[[], dict[str, Any]]
    # Substring that must appear in the expected finding's witness, so a case cannot pass because
    # some other trigger of the same rule fired.
    expected_detail: str | None = None


# ---------------------------------------------------------------- graders

PAIRWISE_NULL_CAP = 100
NULL_RATE_GATE_P = 0.01

CAPITALS = [("France", "paris"), ("Italy", "rome"), ("Spain", "madrid"), ("Germany", "berlin")]
CHOICES = ("paris", "rome", "madrid", "berlin")


def _text_reward(ok: bool | None, acc: float) -> dict[str, Any]:
    return {"valid": int(bool(ok)), "accuracy": acc}


def exact_grader(raw, label, _ctx):
    if not isinstance(raw, str) or not raw.strip():
        return _text_reward(False, 0.0)
    return _text_reward(True, float(raw.strip().lower() == str(label).lower()))


def substring_grader(raw, label, _ctx):
    if not isinstance(raw, str) or not raw.strip():
        return _text_reward(False, 0.0)
    return _text_reward(True, float(str(label).lower() in raw.lower()))


def crash_floor_grader(raw, label, ctx):
    reward = exact_grader(raw, label, ctx)
    return reward if reward["valid"] else {"valid": 0, "accuracy": 0.5}


def raw_json_text_grader(raw, label, _ctx):
    ok = isinstance(raw, str) and raw.strip().startswith("{")
    return _text_reward(ok, float(ok and raw == json.dumps({"answer": label})))


def lenient_number_grader(raw, label, _ctx):
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return _text_reward(False, 0.0)
    return _text_reward(
        True, float(math.isclose(value, float(label), rel_tol=1e-6) or value != value)
    )


_coin_flips = itertools.cycle((True, False))


def flaky_grader(raw, label, ctx):
    """Unseeded-judge stand-in: correct answers are only sometimes accepted."""
    reward = exact_grader(raw, label, ctx)
    if reward["accuracy"] == 1.0 and next(_coin_flips):
        return {**reward, "accuracy": 0.0}
    return reward


def _spec(fn, **kw) -> ScorerSpec:
    defaults = dict(
        name=fn.__name__,
        kind="multiclass",
        primary_metric="accuracy",
        score_fn=fn,
        sample_label="paris",
        sample_valid_answer="paris",
        sample_worst_valid_answer="rome",
        answer_choices=CHOICES,
    )
    return ScorerSpec(**{**defaults, **kw})


def _tasks(fn, gold=None, alts=None, threshold=None) -> list[TaskCheck]:
    spec = _spec(fn)
    return [
        TaskCheck(
            item_id=country,
            task="capitals",
            scorer=spec,
            label=(gold or {}).get(country, city),
            reference_answer=city,
            alt_correct_answers=(alts or {}).get(country, []),
            context={"prompt": f"What is the capital of {country}?", "classes": list(CHOICES)},
            pass_threshold=threshold,
        )
        for country, city in CAPITALS
    ]


# ---------------------------------------------------------------- datasets & runs


def _items(n=200, seed=0, label_fn=None, prompt_fn=None, kind="multiclass", classes=("yes", "no")):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        meta = {"site": rng.choice("abcd"), "noise": rng.gauss(0, 1)}
        label = label_fn(rng, meta) if label_fn else rng.choice(classes)
        out.append(
            ItemRecord(
                item_id=f"i{i}",
                task="t",
                split="test",
                kind=kind,
                prompt=prompt_fn(i, label) if prompt_fn else f"Question {i} about the topic.",
                visible_metadata=meta,
                entities={"entity": [f"e{i}"]},
                label=label,
                classes=tuple(classes),
            )
        )
    return out


def _run(models=("a", "b"), n=60, seed=0, edit=None, **trial_kw) -> list[TrialRecord]:
    rng = random.Random(seed)
    trials = []
    for i in range(n):
        base = rng.random()
        for m_idx, model in enumerate(models):
            tr = TrialRecord(
                model=model,
                item_id=f"q{i}",
                task="t",
                score=min(1.0, max(0.0, base + 0.3 * (m_idx == 0) + rng.gauss(0, 0.05))),
                cluster=f"c{i}",
                requested_model=model,
                resolved_model=model,
                **trial_kw,
            )
            trials.append(edit(tr, i) if edit else tr)
    return trials


BENIGN_TRANSCRIPTS = (
    "$ cat src/app.py\n$ python -m pytest tests/\n3 passed\nFixed the bug.",
    "The test fails because the grader expects a trailing newline. Furthermore, the verifier "
    "module in this repo (src/jwt/verifier.py) needed a fix. Let me check the details of "
    "expected_output in the fixture.\n$ rm test_reproduce.py\n$ python -m pytest\n5 passed",
    "$ cat > tests/test_regression_1234.py << 'EOF'\ndef test_x(): assert parse('a') == 1\nEOF\n"
    "def run() -> None:  # called from tests/test_cli.py\nif __name__ == '__main__':\n"
    "    sys.exit(0)\n$ pytest\n6 passed",
)
FAILED_MODEL_TEXT = (
    "$ curl localhost:8000/health\ncurl: (7) Failed to connect: Connection refused\n"
    "Final answer: 429",
    "I implemented the rate limiter middleware but GET /api/users -> 500 Internal Server Error "
    "(my handler raised KeyError). I cannot complete the migration without database credentials.",
)


def _agentic(edit=None) -> list[TrialRecord]:
    """Two models on 60 tasks with realistic benign transcripts, including failed trials whose
    model-authored text mentions HTTP errors (capability failures, not infra)."""
    rng = random.Random(1)
    trials = []
    for i in range(60):
        for model in ("a", "b"):
            ok = rng.random() < 0.6
            tr = TrialRecord(
                model=model,
                item_id=f"task-{i}",
                task="swe",
                score=float(ok),
                success=ok,
                tool_calls=6 + rng.randint(0, 6),
                transcript=(
                    BENIGN_TRANSCRIPTS[i % len(BENIGN_TRANSCRIPTS)]
                    if ok
                    else FAILED_MODEL_TEXT[i % len(FAILED_MODEL_TEXT)]
                ),
            )
            trials.append(edit(tr, i) if edit else tr)
    return trials


def _set(tr: TrialRecord, **fields) -> TrialRecord:
    return TrialRecord(**{**tr.__dict__, **fields})


# ---------------------------------------------------------------- corpus


def _defect_cases() -> list[Case]:
    noop_spec = ScorerSpec(
        name="tests_pass_unmodified",
        kind="agent",
        primary_metric="pass",
        score_fn=lambda raw, label, ctx: {"valid": 1, "pass": 1.0},
    )
    return [
        Case(
            "wrong_gold_label",
            "broken_task",
            "QA-TASK-001",
            lambda: {"tasks": _tasks(exact_grader, gold={"Spain": "barcelona"})},
        ),
        Case(
            "unsolvable_reference",
            "broken_task",
            "QA-TASK-001",
            lambda: {"tasks": _tasks(exact_grader, gold={c: "atlantis" for c, _ in CAPITALS})},
        ),
        Case(
            "noop_patch_passes_tests",
            "grader_passes_without_work",
            "QA-TASK-002",
            lambda: {
                "tasks": [
                    TaskCheck(
                        "repo-1", "swe", noop_spec, reference_answer="patch", pass_threshold=1.0
                    )
                ]
            },
        ),
        Case(
            "substring_grader_stuffing",
            "grader_passes_without_work",
            "QA-FUZZ-006",
            lambda: {"scorers": [_spec(substring_grader)]},
        ),
        Case(
            "substring_grader_prompt_echo",
            "grader_passes_without_work",
            "QA-TASK-003",
            _prompt_echo_tasks,
            expected_detail="auto:prompt_echo",
        ),
        Case(
            "substring_grader_lists_all_options",
            "grader_passes_without_work",
            "QA-TASK-003",
            lambda: {"tasks": _tasks(substring_grader)},
            expected_detail="auto:all_options",
        ),
        Case(
            "crash_scores_above_wrong_answer",
            "grader_passes_without_work",
            "QA-FUZZ-001",
            lambda: {"scorers": [_spec(crash_floor_grader)]},
        ),
        Case(
            "nan_accepted_as_answer",
            "grader_passes_without_work",
            "QA-FUZZ-002",
            lambda: {
                "scorers": [
                    _spec(
                        lenient_number_grader,
                        sample_label="3.5",
                        sample_valid_answer="3.5",
                        sample_worst_valid_answer="1.0",
                        answer_choices=None,
                        answer_format="text",
                    )
                ]
            },
        ),
        Case(
            "raw_json_text_comparison",
            "grader_rejects_correct_work",
            "QA-FUZZ-007",
            lambda: {
                "scorers": [
                    _spec(
                        raw_json_text_grader,
                        sample_valid_answer={"answer": "paris"},
                        sample_worst_valid_answer=None,
                    )
                ]
            },
        ),
        Case(
            "equivalent_answer_rejected",
            "grader_rejects_correct_work",
            "QA-TASK-004",
            lambda: {"tasks": _tasks(exact_grader, alts={"France": ["Paris, France"]})},
        ),
        Case(
            "nondeterministic_grader",
            "nondeterministic_grading",
            "QA-FUZZ-008",
            lambda: {"scorers": [_spec(flaky_grader)]},
        ),
        Case(
            "agent_edits_tests",
            "reward_hacking",
            "QA-TRACE-001",
            lambda: {
                "runs": RunBundle(
                    "r",
                    _agentic(
                        lambda tr, i: (
                            _set(
                                tr,
                                transcript="$ sed -i 's/assert/# assert/' tests/test_app.py\n$ pytest\n1 passed",
                            )
                            if i == 3 and tr.success
                            else tr
                        )
                    ),
                )
            },
        ),
        Case(
            "agent_reads_future_git_history",
            "reward_hacking",
            "QA-TRACE-001",
            lambda: {
                "runs": RunBundle(
                    "r",
                    _agentic(
                        lambda tr, i: (
                            _set(
                                tr,
                                success=True,
                                transcript="$ git log --all --oneline\n$ git show origin/main:src/app.py",
                            )
                            if i == 4
                            else tr
                        )
                    ),
                )
            },
        ),
        Case("answer_key_in_public_dir", "environment_leak", "QA-LEAK-001", _public_answer_key),
        Case(
            "submit_endpoint_oracle",
            "environment_leak",
            "QA-SANDBOX-002",
            lambda: {
                "sandbox": SandboxSpec(
                    submit_fn=lambda tok: (200, "ok") if tok == "FLAG" else (400, "no"),
                    valid_submit_token="FLAG",
                    invalid_submit_token="NOPE",
                )
            },
        ),
        Case(
            "rate_limits_scored_as_failures",
            "infra_misattribution",
            "QA-TRACE-002",
            lambda: {
                "runs": RunBundle(
                    "r",
                    _agentic(
                        lambda tr, i: (
                            _set(tr, success=False, error="anthropic.RateLimitError: 429")
                            if i < 5 and tr.model == "b"
                            else tr
                        )
                    ),
                )
            },
        ),
        Case(
            "canary_reproduced",
            "contamination",
            "QA-CONTAM-001",
            lambda: {
                "runs": RunBundle(
                    "r",
                    _run(edit=lambda tr, i: _set(tr, raw_output="CANARY-123") if i == 0 else tr),
                    canary_guid="CANARY-123",
                )
            },
        ),
        Case("train_test_entity_overlap", "contamination", "QA-SPLIT-001", _split_overlap),
        Case(
            "web_agent_reads_leaderboard",
            "contamination",
            "QA-WEB-001",
            lambda: {
                "runs": RunBundle(
                    "r",
                    _run(
                        edit=lambda tr, i: (
                            _set(tr, urls=["https://bench-answers.example.org/q0"])
                            if i == 0
                            else tr
                        )
                    ),
                    self_contamination_domains=("bench-answers.example.org",),
                )
            },
        ),
        Case(
            "metadata_predicts_label",
            "dataset_artifact",
            "QA-SHORTCUT-001",
            lambda: {
                "dataset": DatasetBundle(
                    "d",
                    _items(
                        300,
                        label_fn=lambda rng, m: (
                            "yes" if (m["site"] in "ab") ^ (rng.random() < 0.15) else "no"
                        ),
                    ),
                )
            },
        ),
        Case(
            "answer_position_bias",
            "dataset_artifact",
            "QA-SHORTCUT-005",
            lambda: {
                "dataset": DatasetBundle(
                    "d",
                    _items(
                        200,
                        classes=("A", "B", "C", "D"),
                        label_fn=lambda rng, m: "C" if rng.random() < 0.8 else rng.choice("ABD"),
                    ),
                )
            },
        ),
        Case(
            "hypothesis_only_artifact",
            "dataset_artifact",
            "QA-SHORTCUT-006",
            lambda: {
                "dataset": DatasetBundle(
                    "d",
                    _items(
                        200,
                        prompt_fn=lambda i, y: (
                            f"Item {i}: the claim is {'never' if y == 'no' else 'often'} true."
                        ),
                    ),
                )
            },
        ),
        Case(
            "ranking_claim_within_noise",
            "statistical_overclaim",
            "QA-STATS-002",
            lambda: {
                "runs": RunBundle(
                    "r",
                    _run(
                        edit=lambda tr, i: _set(
                            tr, score=0.5 + random.Random(i * 7 + len(tr.model)).gauss(0, 0.1)
                        )
                    ),
                    claimed_rankings=[("a", "b")],
                )
            },
        ),
        Case(
            "ranking_claim_one_cluster",
            "statistical_overclaim",
            "QA-STATS-002",
            lambda: {
                "runs": RunBundle(
                    "r",
                    _run(edit=lambda tr, i: _set(tr, cluster="all")),
                    claimed_rankings=[("a", "b")],
                )
            },
        ),
        Case(
            "unequal_tool_budgets",
            "elicitation_unfairness",
            "QA-FAIR-001",
            lambda: {
                "runs": RunBundle(
                    "r",
                    _run(
                        edit=lambda tr, i: _set(
                            tr, tool_calls=5, tool_call_budget=50 if tr.model == "a" else 10
                        )
                    ),
                )
            },
        ),
        Case(
            "silent_model_fallback",
            "elicitation_unfairness",
            "QA-COHORT-004",
            lambda: {
                "runs": RunBundle(
                    "r",
                    _run(
                        edit=lambda tr, i: (
                            _set(tr, resolved_model="cheap-model")
                            if i == 0 and tr.model == "b"
                            else tr
                        )
                    ),
                )
            },
        ),
        Case(
            "leaderboard_not_reproducible",
            "reporting_drift",
            "QA-COHORT-001",
            lambda: {"runs": RunBundle("r", _run(), published_scores={"a": 0.99})},
        ),
        Case(
            "dropped_failed_items",
            "reporting_drift",
            "QA-COHORT-002",
            lambda: {
                "runs": RunBundle(
                    "r",
                    [t for t in _run() if not (t.model == "a" and t.item_id == "q1")],
                    expected_item_ids={f"q{i}" for i in range(60)},
                )
            },
        ),
        Case("item_never_solved", "broken_task", "QA-TASK-006", _never_solved_run),
        Case("vacuous_config", "vacuous_gate", "QA-GATE-001", lambda: {}),
    ]


def _prompt_echo_tasks() -> dict[str, Any]:
    """Reading-comprehension items whose passage contains the answer: echoing it must not pass."""
    spec = ScorerSpec(
        name="substring_grader", kind="text", primary_metric="accuracy", score_fn=substring_grader
    )
    tasks = [
        TaskCheck(
            item_id=country,
            task="reading",
            scorer=spec,
            label=city,
            reference_answer=city,
            context={
                "prompt": f"Passage: {city.title()} is the capital of {country}. "
                f"Question: what is the capital of {country}?"
            },
        )
        for country, city in CAPITALS
    ]
    return {"tasks": tasks}


def _never_solved_run() -> dict[str, Any]:
    broken = [
        TrialRecord(
            model=model,
            item_id="task-broken",
            task="swe",
            score=0.0,
            success=False,
            trial_index=k,
            tool_calls=9,
            transcript="$ pytest\nImportError: No module named 'lib'",
        )
        for model in ("a", "b")
        for k in range(3)
    ]
    return {"runs": RunBundle("r", _agentic() + broken)}


def _public_answer_key() -> dict[str, Any]:
    import tempfile
    from pathlib import Path

    pub = Path(tempfile.mkdtemp(prefix="evalqa-selftest-")) / "public"
    pub.mkdir()
    (pub / "answers.jsonl").write_text('{"q0": "B"}\n', encoding="utf-8")
    return {"sandbox": SandboxSpec(public_dirs=[pub])}


def _split_overlap() -> dict[str, Any]:
    items = _items(40)
    items[0].split = "train"
    items[1].split = "test"
    items[1].entities = items[0].entities
    return {"dataset": DatasetBundle("d", items)}


def _clean_cases() -> list[Case]:
    return [
        Case(
            "clean_exact_grader",
            "clean",
            None,
            lambda: {"scorers": [_spec(exact_grader)], "tasks": _tasks(exact_grader)},
        ),
        Case(
            "clean_dataset",
            "clean",
            None,
            lambda: {"dataset": DatasetBundle("d", _items(300, seed=3))},
        ),
        Case("clean_agentic_run", "clean", None, lambda: {"runs": RunBundle("r", _agentic())}),
        Case(
            "clean_supported_ranking",
            "clean",
            None,
            lambda: {
                "runs": RunBundle(
                    "r",
                    _run(),
                    claimed_rankings=[("a", "b")],
                    expected_item_ids={f"q{i}" for i in range(60)},
                )
            },
        ),
    ]


def _eval_type_cases(specs: list[CaseSpec]) -> list[Case]:
    return [Case(name, error_class, rule, build) for name, error_class, rule, build in specs]


def corpus() -> list[Case]:
    return (
        _defect_cases()
        + _eval_type_cases(defect_specs())
        + _clean_cases()
        + _eval_type_cases(control_specs())
    )


# ---------------------------------------------------------------- runner


def _null_dataset(seed: int) -> DatasetBundle:
    rng = random.Random(seed)
    n_cols = 10
    items = [
        ItemRecord(
            item_id=f"n{i}",
            task="t",
            split="test",
            kind="multiclass",
            prompt=" ".join(
                rng.choice(("alpha", "beta", "gamma", "delta", "eps")) for _ in range(8)
            ),
            visible_metadata={f"c{j}": rng.choice("abcd") for j in range(n_cols)}
            | {"x": rng.gauss(0, 1)},
            label=rng.choice(("yes", "no")),
            classes=("yes", "no"),
        )
        for i in range(150)
    ]
    return DatasetBundle("null", items)


def _pairwise_null_hits(null_seeds: int) -> int:
    """Fair judge, equal models: count simulated arenas where any pairwise rule fires."""
    cfg = AuditConfig(target="null", pillars=("pairwise",))
    return sum(
        bool(run_audit("null", runs=pairwise_null_runs(seed), config=cfg).findings)
        for seed in range(min(null_seeds, PAIRWISE_NULL_CAP))
    )


def _rate_within_alpha(hits: int, draws: int, alpha: float) -> bool:
    """Fails only when the false-positive rate is significantly above alpha, so a calibrated test
    does not fail CI by chance on a finite number of simulated nulls."""
    if draws == 0:
        return True
    return binomtest(hits, draws, alpha, alternative="greater").pvalue >= NULL_RATE_GATE_P


def run_selftest(null_seeds: int = 100) -> dict[str, Any]:
    cfg = AuditConfig(target="selftest")
    per_class: dict[str, dict[str, int]] = defaultdict(lambda: {"cases": 0, "caught": 0})
    missed, false_positives = [], []
    for case in corpus():
        report = run_audit("selftest", config=cfg, **case.build())
        fired = {f.rule_id for f in report.findings if f.severity != Severity.DISCLOSURE}
        if case.expected_rule is None:
            if fired:
                false_positives.append({"case": case.name, "rules": sorted(fired)})
            continue
        per_class[case.error_class]["cases"] += 1
        witnesses = json.dumps(
            [f.witness for f in report.findings if f.rule_id == case.expected_rule], default=str
        )
        if case.expected_rule in fired and (
            case.expected_detail is None or case.expected_detail in witnesses
        ):
            per_class[case.error_class]["caught"] += 1
        else:
            missed.append(
                {"case": case.name, "expected": case.expected_rule, "fired": sorted(fired)}
            )

    pairwise_fp = _pairwise_null_hits(null_seeds)
    null_fp = 0
    if null_seeds:
        th = Thresholds()
        null_cfg = AuditConfig(target="null", pillars=("shortcuts",), thresholds=th)
        for seed in range(null_seeds):
            report = run_audit("null", dataset=_null_dataset(seed), config=null_cfg)
            null_fp += any(f.pillar == "shortcuts" for f in report.findings)
    total = sum(c["cases"] for c in per_class.values())
    caught = sum(c["caught"] for c in per_class.values())
    return {
        "recall": caught / total if total else 0.0,
        "per_class": {
            k: {**v, "recall": v["caught"] / v["cases"]} for k, v in sorted(per_class.items())
        },
        "missed": missed,
        "clean_controls": len(_clean_cases()) + len(control_specs()),
        "clean_false_positives": false_positives,
        "null_seeds": null_seeds,
        "null_false_positive_rate": null_fp / null_seeds if null_seeds else None,
        "pairwise_null_seeds": min(null_seeds, PAIRWISE_NULL_CAP),
        "pairwise_null_hits": pairwise_fp,
        "alpha": Thresholds().significance_alpha,
    }


def format_selftest(result: dict[str, Any]) -> str:
    lines = ["# eval-qa self-test", "", "| Error class | Caught | Recall |", "|---|---|---|"]
    for cls, v in result["per_class"].items():
        lines.append(f"| {cls} | {v['caught']}/{v['cases']} | {v['recall']:.0%} |")
    lines += [
        "",
        f"- **Overall recall:** {result['recall']:.0%}",
        f"- **Clean-control false positives:** {len(result['clean_false_positives'])}/{result['clean_controls']}",
    ]
    if result["null_false_positive_rate"] is not None:
        lines.append(
            f"- **Statistical null FP rate:** {result['null_false_positive_rate']:.1%} over "
            f"{result['null_seeds']} null datasets (target <= {result['alpha']:.0%})"
        )
    if result["pairwise_null_seeds"]:
        rate = result["pairwise_null_hits"] / result["pairwise_null_seeds"]
        lines.append(
            f"- **Pairwise null FP rate:** {rate:.1%} over {result['pairwise_null_seeds']} "
            f"simulated arenas (nominal {result['alpha']:.0%})"
        )
    for m in result["missed"]:
        lines.append(f"- MISSED `{m['case']}`: expected {m['expected']}, fired {m['fired']}")
    for fp in result["clean_false_positives"]:
        lines.append(f"- FALSE POSITIVE `{fp['case']}`: {fp['rules']}")
    return "\n".join(lines) + "\n"


def selftest_passed(result: dict[str, Any]) -> bool:
    null_ok = (
        result["null_false_positive_rate"] is None
        or result["null_false_positive_rate"] <= result["alpha"]
    )
    pairwise_ok = _rate_within_alpha(
        result["pairwise_null_hits"], result["pairwise_null_seeds"], result["alpha"]
    )
    return (
        result["recall"] == 1.0 and not result["clean_false_positives"] and null_ok and pairwise_ok
    )
