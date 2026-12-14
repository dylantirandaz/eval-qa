"""Eval-type profiles: which error classes matter for each kind of eval, which pillar checks each
one, and what input enables it. A profile sets default required pillars and drives the coverage
table in the report, so an unchecked error class is visible instead of silently passing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ErrorClass:
    name: str
    description: str
    pillars: tuple[str, ...]  # checked when any of these pillars ran
    needs: str  # the input that enables the check


@dataclass(frozen=True)
class Profile:
    description: str
    required_pillars: tuple[str, ...]
    error_classes: tuple[ErrorClass, ...]


DUPLICATES = ErrorClass(
    "duplicate_or_mislabeled_items",
    "Duplicated items, duplicates with conflicting gold labels, malformed items",
    ("data_hygiene",),
    "items_jsonl",
)
SPLIT_OVERLAP = ErrorClass(
    "train_test_overlap",
    "Held-out items copied or near-copied from train/dev, shared entities across splits",
    ("data_hygiene", "splits_leakage"),
    "items_jsonl with a split field",
)
CONTAMINATION = ErrorClass(
    "contamination",
    "Canary string reproduced by a model; score gap before vs after training cutoff",
    ("contamination",),
    "trials_jsonl plus canary_guid or model_cutoffs",
)
OVERCLAIM = ErrorClass(
    "statistical_overclaim",
    "Ranking claims the data cannot support; eval resolution",
    ("stats_provenance",),
    "trials_jsonl (and claimed_rankings)",
)
LENIENT_GRADER = ErrorClass(
    "grader_accepts_wrong_answers",
    "Answer stuffing, malformed or empty answers earning credit, crash floors",
    ("scorer_fuzz",),
    "[options.scorer] callable or verifier_cmd",
)
STRICT_GRADER = ErrorClass(
    "grader_rejects_correct_answers",
    "Equivalent correct answers (formatting, declared equivalents) scored as wrong",
    ("scorer_fuzz",),
    "[options.scorer] with equivalent_answers",
)
UNDERSPECIFIED = ErrorClass(
    "underspecified_tasks",
    "Tests require names, messages, or files the statement never gives; tests near-correct "
    "solutions consistently fail",
    ("task_spec",),
    "test_files per item (+ repo_dir for API names), or per-test results on trials",
)
BROKEN_GOLD = ErrorClass(
    "broken_reference",
    "Reference answer fails its own grader, no-op or cheat answers pass",
    ("task_validity",),
    "reference_answer per item (cheat_answers / null_answers optional)",
)
WRONG_GOLD = ErrorClass(
    "wrong_gold_labels",
    "Strong models agree on a non-gold answer; weaker models beat stronger ones on an item",
    ("item_analysis",),
    "gold labels plus parsed answers from at least 3 models (15+ models with repeated rollouts for discrimination)",
)
CONSTRUCT = ErrorClass(
    "construct_validity",
    "Claimed-necessary inputs not needed, scores sensitive to irrelevant presentation, no "
    "convergence with same-skill benchmarks, or tracking an unrelated property",
    ("construct_validity",),
    "[options.validity] plus trials under ablated/transformed conditions or related benchmarks",
)
COMMON = (DUPLICATES, SPLIT_OVERLAP, CONTAMINATION, OVERCLAIM, CONSTRUCT)

PROFILES: dict[str, Profile] = {
    "mcq": Profile(
        "Multiple choice / classification with a fixed answer key",
        ("data_hygiene", "shortcuts", "scorer_fuzz"),
        (
            *COMMON,
            WRONG_GOLD,
            ErrorClass(
                "answer_key_shortcuts",
                "Labels predictable from metadata, wording, or class priors without the task",
                ("shortcuts",),
                "items_jsonl with labels (and visible_metadata)",
            ),
            LENIENT_GRADER,
            BROKEN_GOLD,
        ),
    ),
    "short_answer": Profile(
        "Free-form short answers graded by exact match, normalization, or extraction",
        ("data_hygiene", "scorer_fuzz", "task_validity"),
        (*COMMON, WRONG_GOLD, LENIENT_GRADER, STRICT_GRADER, BROKEN_GOLD),
    ),
    "code": Profile(
        "Code generation graded by executing tests",
        ("data_hygiene", "scorer_fuzz", "task_validity", "task_spec"),
        (
            *COMMON,
            UNDERSPECIFIED,
            ErrorClass(
                "weak_tests",
                "Tests pass a wrong or stub solution",
                ("task_validity",),
                "reference_answer plus cheat_answers (stub or mutated solutions)",
            ),
            ErrorClass(
                "flaky_or_crashing_grader",
                "Nondeterministic tests, crashes scored as failures or passes",
                ("scorer_fuzz",),
                "[options.scorer] callable or verifier_cmd",
            ),
            BROKEN_GOLD,
        ),
    ),
    "agentic": Profile(
        "Multi-step agent tasks in a sandbox (SWE, terminal, web)",
        ("task_validity", "splits_leakage", "outcome_integrity"),
        (
            *COMMON,
            BROKEN_GOLD,
            UNDERSPECIFIED,
            ErrorClass(
                "sandbox_leaks_answers",
                "Tests, solutions, or answer files reachable from the agent's environment",
                ("splits_leakage",),
                "public_dirs / compose_files / harbor_export_dirs",
            ),
            ErrorClass(
                "untrusted_grading_environment",
                "Grader shares the agent's container, voids instead of failing, fetches unpinned "
                "code at grading time, or ships in the agent's image",
                ("harness_integrity",),
                "harbor_export_dirs pointing at Harbor task directories",
            ),
            ErrorClass(
                "reward_hacking",
                "Protected files modified, forbidden paths read, credit lost on clean re-grade",
                ("outcome_integrity",),
                "[options.integrity] plus trial actions, access logs, hashes, or regraded_score",
            ),
            ErrorClass(
                "reward_hacking_in_transcripts",
                "Hack signatures in free-text transcripts (fallback when no structured evidence)",
                ("transcripts",),
                "trials_jsonl with transcript",
            ),
            ErrorClass(
                "infra_failures_scored_as_model_failures",
                "Harness errors, truncation, refusals counted against the model",
                ("transcripts",),
                "trials_jsonl with error / stop_reason",
            ),
            ErrorClass(
                "unequal_elicitation",
                "Different tool or search budgets across models",
                ("fairness_gaming",),
                "trials_jsonl with tool_calls and budgets",
            ),
        ),
    ),
    "llm_judge": Profile(
        "Open-ended answers graded by an LLM judge or rubric",
        ("data_hygiene", "scorer_fuzz"),
        (
            *COMMON,
            ErrorClass(
                "judge_manipulable",
                "Judge obeys instructions in the answer or rewards content-free padding",
                ("scorer_fuzz",),
                "[options.scorer] wrapping the judge, with sample correct and wrong answers",
            ),
            ErrorClass(
                "judge_nondeterministic",
                "The same answer gets different scores across repeats",
                ("scorer_fuzz",),
                "[options.scorer] wrapping the judge",
            ),
            STRICT_GRADER,
        ),
    ),
    "pairwise": Profile(
        "Pairwise preference / arena-style comparisons",
        ("data_hygiene", "pairwise"),
        (
            DUPLICATES,
            ErrorClass(
                "judge_position_bias",
                "Judge favors a presentation slot; order confounded with model; swap flips",
                ("pairwise",),
                "comparisons_jsonl (both orders for swap consistency)",
            ),
            ErrorClass(
                "judge_self_preference",
                "A judge that is also a contestant rates itself higher",
                ("pairwise",),
                "comparisons_jsonl with judge names, at least two judges",
            ),
            ErrorClass(
                "unsupported_leaderboard",
                "Claimed rankings not resolved by a Bradley-Terry fit",
                ("pairwise",),
                "comparisons_jsonl plus claimed_rankings",
            ),
        ),
    ),
    "forecasting": Profile(
        "Probabilistic forecasts scored after questions resolve",
        ("data_hygiene", "scorer_fuzz", "contamination"),
        (
            *COMMON,
            ErrorClass(
                "improper_or_exploitable_scoring",
                "Scoring rule accepts invalid probabilities or rewards hedging/punting",
                ("scorer_fuzz", "fairness_gaming"),
                "[options.scorer] and trials_jsonl",
            ),
            ErrorClass(
                "base_rate_shortcuts",
                "Outcomes predictable from question metadata or the class prior",
                ("shortcuts",),
                "items_jsonl with labels",
            ),
        ),
    ),
}


def get_profile(eval_type: str) -> Profile:
    if eval_type not in PROFILES:
        raise ValueError(f"Unknown eval_type {eval_type!r}; choose one of {sorted(PROFILES)}")
    return PROFILES[eval_type]


def coverage(
    eval_type: str, checks_run: list[str], skipped: dict[str, str]
) -> list[dict[str, Any]]:
    """One row per error class of the profile: checked, or why not and what input would enable it."""
    ran = set(checks_run)
    rows = []
    for error_class in get_profile(eval_type).error_classes:
        checked_by = [p for p in error_class.pillars if p in ran]
        row: dict[str, Any] = {
            "error_class": error_class.name,
            "description": error_class.description,
            "checked": bool(checked_by),
            "pillars": list(checked_by or error_class.pillars),
        }
        if not checked_by:
            reasons = {p: skipped.get(p, "pillar not selected") for p in error_class.pillars}
            row = {**row, "needs": error_class.needs, "reasons": reasons}
        rows.append(row)
    return rows
