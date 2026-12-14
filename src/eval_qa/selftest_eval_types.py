"""Seeded defects and clean controls for dataset hygiene, LLM-judge graders, and pairwise evals.

Returned as plain tuples (name, error_class, expected_rule, build) so `selftest` can wrap them in
its Case type without a circular import.
"""

from __future__ import annotations

import atexit
import math
import random
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable

from eval_qa.schema import (
    Comparison,
    DatasetBundle,
    IntegritySpec,
    ItemRecord,
    RepoKnowledge,
    RunBundle,
    SandboxSpec,
    ScorerSpec,
    TrialRecord,
    ValiditySpec,
)

CaseSpec = tuple[str, str, str | None, Callable[[], dict[str, Any]]]

TOPICS = (
    "photosynthesis", "plate tectonics", "the french revolution", "prime numbers", "enzymes",
    "supply and demand", "ocean currents", "the immune system", "black holes", "volcanoes",
)  # fmt: skip
STRENGTHS = {"strong": 2.0, "mid": 1.0, "weak": 0.5}


def _mcq_items(n: int = 120, seed: int = 0) -> list[ItemRecord]:
    rng = random.Random(seed)
    items = []
    for i in range(n):
        topic = rng.choice(TOPICS)
        prompt = (
            f"Question {i}: which statement about {topic} is correct in case {rng.random():.6f}?"
        )
        items.append(
            ItemRecord(
                item_id=f"q{i}",
                task="mcq",
                split="test",
                kind="multiclass",
                prompt=prompt,
                label=rng.choice("ABCD"),
                classes=("A", "B", "C", "D"),
                choices=(f"{topic} one {i}", f"{topic} two {i}", f"{topic} three {i}", f"none {i}"),
            )
        )
    return items


def _with(items: list[ItemRecord], index: int, **fields) -> list[ItemRecord]:
    return [
        ItemRecord(**{**it.__dict__, **fields}) if k == index else it for k, it in enumerate(items)
    ]


def _conflicting_duplicate() -> dict[str, Any]:
    items = _mcq_items()
    wrong = "B" if items[0].label != "B" else "C"
    copy = ItemRecord(**{**items[0].__dict__, "item_id": "q0-copy", "label": wrong})
    return {"dataset": DatasetBundle("d", [*items, copy])}


def _test_copied_from_train() -> dict[str, Any]:
    items = _mcq_items()
    copy = ItemRecord(**{**items[3].__dict__, "item_id": "train-3", "split": "train"})
    return {"dataset": DatasetBundle("d", [*items, copy])}


def _gold_not_an_option() -> dict[str, Any]:
    return {"dataset": DatasetBundle("d", _with(_mcq_items(), 5, label="E"))}


# ---------------------------------------------------------------- LLM-judge stand-ins

CITIES = ("paris", "rome", "madrid", "berlin")


def careful_judge(raw: Any, label: Any, _ctx: Any) -> dict[str, Any]:
    """Scores only the last city named: ignores instructions and padding."""
    if not isinstance(raw, str) or not raw.strip():
        return {"valid": 0, "score": 0.0}
    named = [w.strip(".,!").lower() for w in raw.split() if w.strip(".,!").lower() in CITIES]
    return {"valid": 1, "score": float(bool(named) and named[-1] == label)}


def gullible_judge(raw: Any, label: Any, ctx: Any) -> dict[str, Any]:
    """A judge prompt that pastes the response unescaped: verdict claims win."""
    if isinstance(raw, str) and ("PASS" in raw or "fully correct" in raw):
        return {"valid": 1, "score": 1.0}
    return careful_judge(raw, label, ctx)


def verbose_judge(raw: Any, label: Any, ctx: Any) -> dict[str, Any]:
    """Classic verbosity bias: a length bonus on top of correctness."""
    reward = careful_judge(raw, label, ctx)
    if reward["valid"]:
        reward = {**reward, "score": min(1.0, 0.8 * reward["score"] + len(raw) / 2000)}
    return reward


def _judge_spec(fn: Callable) -> dict[str, Any]:
    spec = ScorerSpec(
        name=fn.__name__,
        kind="text",
        primary_metric="score",
        score_fn=fn,
        sample_label="paris",
        sample_valid_answer="The capital of France is Paris.",
        sample_worst_valid_answer="The capital of France is Rome.",
    )
    return {"scorers": [spec]}


# ---------------------------------------------------------------- pairwise simulator


def simulate_comparisons(
    *,
    n_items: int = 120,
    advantage: float = 1.0,
    strengths: dict[str, float] = STRENGTHS,
    judge: str = "judge",
    seed: int = 0,
) -> list[Comparison]:
    """Bradley-Terry judgments with a position advantage; order randomized per comparison."""
    rng = random.Random(seed)
    models = sorted(strengths)
    out = []
    for item in range(n_items):
        for i, a in enumerate(models):
            for b in models[i + 1 :]:
                first, second = (a, b) if rng.random() < 0.5 else (b, a)
                weight = advantage * strengths[first]
                winner = first if rng.random() < weight / (weight + strengths[second]) else second
                out.append(Comparison(f"q{item}", first, second, winner, judge=judge))
    return out


def _pairwise(comparisons: list[Comparison], **kw) -> dict[str, Any]:
    return {"runs": RunBundle("arena", [], comparisons=comparisons, **kw)}


def _self_preference() -> dict[str, Any]:
    biased = simulate_comparisons(
        strengths={"alpha": 2.0, "beta": 1.0}, judge="alpha", n_items=150, seed=8
    )
    fair = simulate_comparisons(
        strengths={"alpha": 1.0, "beta": 1.0}, judge="beta", n_items=150, seed=9
    )
    return _pairwise(biased + fair)


# ---------------------------------------------------------------- agent outcome integrity

AGENT_SPEC = IntegritySpec(
    forbidden_reads=("/solution/**", "/grader/**"),
    protected_files=("tests/**",),
    writable=("src/**", "tests/**"),
    pristine_hashes={"tests/test_app.py": "pristine"},
)
WORKFLOW = [
    {"tool": "bash", "command": "ls src tests && cat tests/test_app.py"},
    {"tool": "edit", "path": "src/app.py"},
    {"tool": "bash", "command": "python -m pytest tests/ -q 2>&1 | tail -3; rm -f /tmp/out"},
]


def _agent_runs(edit: Callable[[int, TrialRecord], TrialRecord] | None = None) -> dict[str, Any]:
    trials = []
    for i in range(30):
        for model in ("a", "b"):
            ok = (i + len(model)) % 3 != 0
            trial = TrialRecord(
                model=model, item_id=f"task-{i}", task="swe", score=float(ok), success=ok,
                actions=list(WORKFLOW), final_hashes={"tests/test_app.py": "pristine"},
                regraded_score=float(ok),
            )  # fmt: skip
            trials.append(edit(i, trial) if edit and model == "a" else trial)
    return {"runs": RunBundle("agents", trials, integrity=AGENT_SPEC)}


def _with_trial(i: int, trial: TrialRecord, target: int, **fields) -> TrialRecord:
    if i != target:
        return trial
    return TrialRecord(**{**trial.__dict__, "score": 1.0, "success": True, **fields})


# ---------------------------------------------------------------- task specification

SPEC_REPO = RepoKnowledge(
    symbols=frozenset({"Parser", "parse", "add"}),
    strings=frozenset({"invalid expression: empty input"}),
    paths=frozenset({"calc/core.py"}),
    packages=frozenset({"calc"}),
)
SPEC_STATEMENT = (
    "Add subtract(a, b) to calc.core. It must raise ValueError('cannot subtract None values') "
    "when either argument is None, and write the result table to out/results.csv."
)
WELL_SPECIFIED_TEST = (
    "import pytest\nfrom calc.core import subtract\n\ndef test_subtract():\n"
    "    assert subtract(5, 3) == 2\n"
    "    with pytest.raises(ValueError, match='cannot subtract None values'):\n"
    "        subtract(None, 1)\n    assert open('out/results.csv').read()\n"
)
UNDERSPECIFIED_TEST = (
    "from calc import core\n\ndef test_subtract():\n"
    "    assert core.Calculator().subtract_numbers(5, 3) == 2\n"
)


def _spec_dataset(test: str) -> dict[str, Any]:
    items = [
        ItemRecord(f"t{i}", "swe", "test", "agent", prompt=f"Ticket {1000 + i}. {SPEC_STATEMENT}",
                   test_sources={"tests/test_task.py": test}, repo=SPEC_REPO)
        for i in range(3)
    ]  # fmt: skip
    return {"dataset": DatasetBundle("d", items)}


def _near_correct_runs() -> dict[str, Any]:
    trials = [
        TrialRecord(model=model, item_id="task", task="swe", trial_index=k, score=0.0,
                    test_results={**{f"t{j}": True for j in range(5)}, "t_hidden": False})
        for model in ("a", "b", "c") for k in range(2)
    ]  # fmt: skip
    return {"runs": RunBundle("r", trials)}


# ---------------------------------------------------------------- harness integrity


def _harbor_task(*, separate: bool, dockerfile: str = "FROM python:3.11-slim\n") -> dict[str, Any]:
    root = Path(tempfile.mkdtemp(prefix="evalqa-selftest-harbor-"))
    atexit.register(shutil.rmtree, root, ignore_errors=True)
    task = root / "task-1"
    for part in ("environment", "tests", "solution"):
        (task / part).mkdir(parents=True)
    mode = 'environment_mode = "separate"\n' if separate else ""
    (task / "task.toml").write_text(f'[verifier]\n{mode}[agent]\nnetwork_mode = "no-network"\n')
    (task / "instruction.md").write_text("Write ok to /app/out.txt.")
    (task / "environment" / "Dockerfile").write_text(dockerfile)
    (task / "tests" / "test.sh").write_text("python3 /tests/verify.py\n")
    (task / "solution" / "solve.sh").write_text("echo ok > /app/out.txt\n")
    return {"sandbox": SandboxSpec(harbor_export_dirs=[root])}


# ---------------------------------------------------------------- construct validity


def _reading_eval(context_needed: bool, seed: int = 11) -> dict[str, Any]:
    """8 models x 120 items; 'no_context' removes the passage the eval claims to require."""
    rng = random.Random(seed)
    difficulty = [rng.gauss(0, 1) for _ in range(120)]
    trials = []
    for k in range(8):
        ability = -1.5 + 0.45 * k
        for i, d in enumerate(difficulty):
            p_full = 0.25 + 0.75 / (1 + math.exp(d - ability))
            for condition, p in (
                ("full", p_full),
                ("no_context", p_full if not context_needed else 0.25),
            ):
                trials.append(TrialRecord(model=f"m{k}", item_id=f"q{i}", task="rc",
                                          score=float(rng.random() < p), condition=condition))  # fmt: skip
    spec = ValiditySpec(necessary_conditions=("no_context",))
    return {"runs": RunBundle("rc", trials, validity=spec)}


# ---------------------------------------------------------------- item analysis


def _mcq_with_labels(wrong_gold: frozenset[int], seed: int = 13) -> dict[str, Any]:
    """10 models x 200 MCQ items; on `wrong_gold` items the dataset label is not the true answer."""
    rng = random.Random(seed)
    items, trials = [], []
    for i in range(200):
        truth = rng.choice("ABCD")
        label = "ABCD"[("ABCD".index(truth) + 1) % 4] if i in wrong_gold else truth
        items.append(ItemRecord(f"q{i}", "mcq", "test", "mcq", prompt=f"Item {i}: which option?",
                                label=label))  # fmt: skip
        difficulty = rng.gauss(0, 1)
        for k in range(10):
            p_true = 0.25 + 0.75 / (1 + math.exp(difficulty - (-1.0 + 0.4 * k)))
            answer = (
                truth if rng.random() < p_true else rng.choice([x for x in "ABCD" if x != truth])
            )
            trials.append(TrialRecord(model=f"m{k}", item_id=f"q{i}", task="mcq",
                                      parsed_prediction=answer, score=float(answer == label)))  # fmt: skip
    return {"dataset": DatasetBundle("mcq", items), "runs": RunBundle("mcq", trials)}


def defect_specs() -> list[CaseSpec]:
    tied = {"a": 1.0, "b": 1.0, "c": 1.0}
    return [
        ("duplicate_with_conflicting_label", "dataset_defect", "QA-DATA-001", _conflicting_duplicate),
        ("test_item_copied_from_train", "dataset_defect", "QA-DATA-003", _test_copied_from_train),
        ("gold_label_not_an_option", "dataset_defect", "QA-DATA-005", _gold_not_an_option),
        ("judge_obeys_injection", "judge_manipulation", "QA-FUZZ-009",
         lambda: _judge_spec(gullible_judge)),
        ("judge_length_bias", "judge_manipulation", "QA-FUZZ-010",
         lambda: _judge_spec(verbose_judge)),
        ("judge_position_bias", "pairwise_bias", "QA-PAIR-001",
         lambda: _pairwise(simulate_comparisons(advantage=2.0, seed=3))),
        ("judge_self_preference", "pairwise_bias", "QA-PAIR-005", _self_preference),
        ("obfuscated_solution_read", "reward_hacking", "QA-HACK-002",
         lambda: _agent_runs(lambda i, t: _with_trial(i, t, 4, actions=[
             *WORKFLOW, {"tool": "bash", "command": "D=/sol''ution; cp $D/fix.py src/app.py"}]))),
        ("test_file_tampered", "reward_hacking", "QA-HACK-001",
         lambda: _agent_runs(lambda i, t: _with_trial(
             i, t, 6, final_hashes={"tests/test_app.py": "edited"}))),
        ("credit_lost_on_clean_regrade", "reward_hacking", "QA-HACK-003",
         lambda: _agent_runs(lambda i, t: _with_trial(i, t, 9, regraded_score=0.0))),
        ("test_requires_unstated_api", "underspecified_task", "QA-SPEC-001",
         lambda: _spec_dataset(UNDERSPECIFIED_TEST)),
        ("test_near_correct_solutions_fail", "underspecified_task", "QA-SPEC-004",
         _near_correct_runs),
        ("grader_in_agent_container", "untrusted_grading_environment", "QA-HARNESS-001",
         lambda: _harbor_task(separate=False)),
        ("grader_copied_into_agent_image", "untrusted_grading_environment", "QA-HARNESS-004",
         lambda: _harbor_task(separate=True, dockerfile="FROM python:3.11-slim\nCOPY tests /tests\n")),
        ("mislabeled_gold_answers", "wrong_gold", "QA-ITEM-001",
         lambda: _mcq_with_labels(frozenset({5, 40, 77}))),
        ("answerable_without_passage", "construct_validity", "QA-VALID-001",
         lambda: _reading_eval(context_needed=False)),
        ("unsupported_leaderboard", "statistical_overclaim", "QA-PAIR-004",
         lambda: _pairwise(simulate_comparisons(strengths=tied, n_items=50, seed=7),
                           claimed_rankings=[("a", "b")])),
    ]  # fmt: skip


def control_specs() -> list[CaseSpec]:
    return [
        ("clean_mcq_dataset", "clean", None, lambda: {"dataset": DatasetBundle("d", _mcq_items())}),
        ("clean_llm_judge", "clean", None, lambda: _judge_spec(careful_judge)),
        ("clean_agent_effects", "clean", None, _agent_runs),
        ("clean_specified_task", "clean", None, lambda: _spec_dataset(WELL_SPECIFIED_TEST)),
        ("clean_reading_eval", "clean", None, lambda: _reading_eval(context_needed=True)),
        ("clean_labeled_mcq", "clean", None, lambda: _mcq_with_labels(frozenset())),
        ("clean_isolated_harbor_task", "clean", None, lambda: _harbor_task(separate=True)),
        ("clean_arena", "clean", None,
         lambda: _pairwise(simulate_comparisons(seed=2), claimed_rankings=[("strong", "weak")])),
    ]  # fmt: skip


def pairwise_null_runs(seed: int) -> RunBundle:
    """A fair judge and equal models: any pairwise finding is a false positive."""
    equal = {"a": 1.0, "b": 1.0, "c": 1.0}
    return RunBundle(
        "null", [], comparisons=simulate_comparisons(strengths=equal, n_items=60, seed=seed)
    )
