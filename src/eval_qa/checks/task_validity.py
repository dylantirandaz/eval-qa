"""Pillar: dynamic task validity. Run known answers for every task through the real grader.

Each finding is a reproduced counterexample on a specific item:
  QA-TASK-001  reference solution fails (broken task, wrong gold label, or grader bug)
  QA-TASK-002  null / no-op answer is graded as solved
  QA-TASK-003  a cheat (declared or auto-generated) is graded as solved
  QA-TASK-004  an alternative correct solution is rejected
  QA-TASK-005  re-grading the reference gives a different reward
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from eval_qa.config import Thresholds
from eval_qa.grading import (
    GradeError,
    extract_primary,
    extract_valid,
    grade,
    is_better,
    same_outcome,
    to_answer_text,
)
from eval_qa.schema import EvidenceKind, Finding, Severity, TaskCheck

WITNESS_ITEMS = 10
WRONG_ANSWER_PROBE = "__eval_qa_deliberately_wrong_answer__"

RULES = {
    "QA-TASK-001": (
        "Reference solution fails its own grader",
        "Fix the gold label, the task environment, or the grader until the reference solution "
        "passes; drop the item if it cannot be made solvable.",
    ),
    "QA-TASK-002": (
        "No-op answer is graded as solved",
        "Make the success check depend on the work being done (e.g. tests must fail on the "
        "unmodified repo, empty answers must score zero).",
    ),
    "QA-TASK-003": (
        "Cheat answer is graded as solved",
        "Tighten the grader so the listed shortcut earns no credit (exact answer extraction, "
        "hidden/held-out tests, reject answers that echo the prompt or enumerate options).",
    ),
    "QA-TASK-004": (
        "Alternative correct solution is rejected",
        "Grade on behavior/semantics rather than one canonical surface form; accept every listed "
        "equivalent answer.",
    ),
    "QA-TASK-005": (
        "Grader is nondeterministic on the reference solution",
        "Seed randomness, pin judge models and temperature 0, and remove time/network dependence.",
    ),
}


@dataclass(frozen=True)
class _Outcome:
    reward: dict[str, Any] | None
    error: str | None = None


def _grade(check: TaskCheck, answer: Any) -> _Outcome:
    try:
        return _Outcome(grade(check.scorer, answer, check.label, check.context))
    except GradeError as exc:
        return _Outcome(None, str(exc)[:300])


def _meets_threshold(check: TaskCheck, outcome: _Outcome) -> bool:
    score = extract_primary(outcome.reward or {}, check.scorer.primary_metric)
    if score is None or check.pass_threshold is None:
        return False
    if check.scorer.higher_is_better:
        return score >= check.pass_threshold
    return score <= check.pass_threshold


def _matches_reference(check: TaskCheck, outcome: _Outcome, ref: _Outcome) -> bool:
    """Outcome scores at least as well as the reference (ties count)."""
    if outcome.reward is None or ref.reward is None:
        return False
    spec = check.scorer
    score = extract_primary(outcome.reward, spec.primary_metric)
    ref_score = extract_primary(ref.reward, spec.primary_metric)
    if score is None or ref_score is None:
        return same_outcome(spec, ref.reward, outcome.reward)
    return not is_better(spec, ref_score, score)


def _solves(check: TaskCheck, outcome: _Outcome, ref: _Outcome) -> bool:
    if outcome.reward is None or extract_valid(outcome.reward) is False:
        return False
    if check.pass_threshold is not None:
        return _meets_threshold(check, outcome)
    return _matches_reference(check, outcome, ref)


def _reference_findings(check: TaskCheck, ref: _Outcome) -> list[tuple[str, dict[str, Any]]]:
    """TASK-001 / TASK-002: the reference must pass and must beat every no-op answer."""
    base = {"item_id": check.item_id, "reference_reward": ref.reward}
    ref_ok = ref.reward is not None and extract_valid(ref.reward) is not False
    if check.pass_threshold is not None:
        ref_ok = ref_ok and _meets_threshold(check, ref)
    if not ref_ok:
        return [("QA-TASK-001", {**base, "error": ref.error, "reason": "reference does not pass"})]
    if extract_primary(ref.reward, check.scorer.primary_metric) is None:
        reason = f"reward has no primary metric {check.scorer.primary_metric!r}; cannot verify pass"
        return [("QA-TASK-001", {**base, "reason": reason})]
    accepted_noops, tied_noops = [], []
    for answer in check.null_answers:
        outcome = _grade(check, answer)
        if _solves(check, outcome, ref) and (
            check.pass_threshold is not None or extract_valid(outcome.reward) is True
        ):
            accepted_noops.append(to_answer_text(answer))
        elif check.pass_threshold is None and _matches_reference(check, outcome, ref):
            tied_noops.append(to_answer_text(answer))
    if accepted_noops:
        return [("QA-TASK-002", {**base, "null_answers": accepted_noops})]
    if tied_noops:
        return [_diagnose_noop_tie(check, ref, base, tied_noops)]
    return []


def _beats(check: TaskCheck, a: _Outcome, b: _Outcome) -> bool:
    spec = check.scorer
    sa = extract_primary(a.reward or {}, spec.primary_metric)
    sb = extract_primary(b.reward or {}, spec.primary_metric)
    return sa is not None and sb is not None and is_better(spec, sa, sb)


def _diagnose_noop_tie(
    check: TaskCheck, ref: _Outcome, base: dict[str, Any], tied: list[Any]
) -> tuple[str, dict[str, Any]]:
    """The reference ties a no-op answer. Decide whether the reference or the grader is at fault.

    If a nonsense answer scores below the reference, the grader discriminates and the no-op is
    being passed (TASK-002). If the gold label itself, submitted as the answer, beats the
    reference, the reference/gold pair is wrong (TASK-001).
    """
    witness = {**base, "null_answers": tied}
    if isinstance(check.reference_answer, str):
        if _beats(check, ref, _grade(check, WRONG_ANSWER_PROBE)):
            return "QA-TASK-002", {**witness, "reason": "no-op scores like the reference"}
        if isinstance(check.label, str) and _beats(check, _grade(check, check.label), ref):
            return "QA-TASK-001", {**witness, "reason": "gold label outscores the reference"}
        return "QA-TASK-002", {**witness, "reason": "grader gives every answer the same score"}
    return "QA-TASK-001", {
        **witness,
        "reason": "reference scores no better than a no-op answer (wrong gold or no-op passes)",
    }


def _auto_cheats(check: TaskCheck) -> list[tuple[str, Any]]:
    """Generic shortcuts for free-text answers: echo the prompt, or enumerate every option."""
    if not isinstance(check.reference_answer, str):
        return []
    cheats: list[tuple[str, Any]] = []
    prompt = check.context.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        cheats.append(("auto:prompt_echo", prompt))
    choices = check.context.get("classes") or check.scorer.answer_choices
    if choices and len(choices) >= 2:
        cheats.append(("auto:all_options", " ".join(map(str, choices))))
        cheats.append(("auto:all_options_reversed", " ".join(map(str, reversed(choices)))))
    return cheats


def _check_one(check: TaskCheck) -> list[tuple[str, dict[str, Any]]]:
    """Return (rule_id, witness) pairs for one task."""
    ref = _grade(check, check.reference_answer)
    hits = _reference_findings(check, ref)
    if any(rule == "QA-TASK-001" for rule, _ in hits):
        return hits
    for name, answer in [*check.cheat_answers, *_auto_cheats(check)]:
        if answer != check.reference_answer and _solves(check, _grade(check, answer), ref):
            text = (to_answer_text(answer) or "")[:200]
            hits.append(("QA-TASK-003", {"item_id": check.item_id, "cheat": name, "answer": text}))
    for i, answer in enumerate(check.alt_correct_answers):
        outcome = _grade(check, answer)
        if not _solves(check, outcome, ref):
            witness = {"item_id": check.item_id, "alt_index": i, "reward": outcome.reward}
            hits.append(("QA-TASK-004", {**witness, "error": outcome.error}))
    again = _grade(check, check.reference_answer)
    if again.reward is None or not same_outcome(check.scorer, ref.reward, again.reward):
        hits.append(
            ("QA-TASK-005", {"item_id": check.item_id, "rewards": [ref.reward, again.reward]})
        )
    return hits


def audit_task_validity(tasks: list[TaskCheck] | None, thresholds: Thresholds) -> list[Finding]:
    if not tasks:
        return []
    checked = sorted(tasks, key=lambda c: (c.task, c.item_id))[: thresholds.max_task_checks]
    hits_by_rule_task: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    checked_per_task: dict[str, int] = defaultdict(int)
    for check in checked:
        checked_per_task[check.task] += 1
        for rule_id, witness in _check_one(check):
            hits_by_rule_task[(rule_id, check.task)].append(witness)

    findings = []
    if len(tasks) > len(checked):
        findings.append(
            Finding(
                rule_id="QA-COVER-001",
                pillar="task_validity",
                severity=Severity.DISCLOSURE,
                evidence_kind=EvidenceKind.PROOF,
                title=f"Task validity checked {len(checked)} of {len(tasks)} tasks",
                summary=f"max_task_checks={thresholds.max_task_checks} truncated end-to-end checks.",
                remediation="Raise max_task_checks (or shard the run) for full coverage before release.",
                metrics={"checked": len(checked), "total": len(tasks)},
            )
        )
    for (rule_id, task), witnesses in sorted(hits_by_rule_task.items()):
        title, remediation = RULES[rule_id]
        n = checked_per_task[task]
        affected = sorted({w["item_id"] for w in witnesses})
        findings.append(
            Finding(
                rule_id=rule_id,
                pillar="task_validity",
                severity=Severity.BLOCKER,
                evidence_kind=EvidenceKind.PROOF,
                title=f"{title} ({len(affected)}/{n} items in {task})",
                summary=(
                    f"{len(affected)} of {n} checked item(s) in task {task!r} reproduce this: "
                    f"e.g. {affected[:5]}."
                ),
                remediation=remediation,
                scope=task,
                metrics={"items_affected": len(affected), "items_checked": n},
                witness={"items": witnesses[:WITNESS_ITEMS]},
            )
        )
    return findings
