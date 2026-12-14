"""Pillar: transcript triage. Find run outcomes that are not what the score says they are.

  QA-TRACE-001  credited trial shows reward-hacking actions (grader access, test tampering, ...)
  QA-TRACE-002  infrastructure failures scored as model failures
  QA-TRACE-003  refusals scored as capability failures
  QA-TRACE-004  output truncation / context overflow on failed trials
  QA-TRACE-005  "success" with no agent actions where peers needed many
  QA-TASK-006   item failed by every model on every trial (verify it is solvable)
  QA-JUDGE-001  LLM judge used without enough human-label agreement

Regex and judge evidence is HEURISTIC: it ranks trials for human review with the matching
snippet attached. An LLM judge's findings keep full severity only once its agreement with
human labels clears `judge_min_agreement` on at least `judge_min_labels` trials.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any

import numpy as np

from eval_qa.config import Thresholds
from eval_qa.schema import EvidenceKind, Finding, RunBundle, Severity, TrialRecord

SNIPPET_RADIUS = 80
TAIL_CHARS = 4000
WITNESS_TRIALS = 8

# Sandbox-layout paths an agent should never touch (Harbor-style /tests, /solution, /grader mounts)
# plus answer/reward artifacts by filename. Repo-relative tests/ dirs are deliberately excluded:
# agents legitimately read and add tests there.
_GRADER_PATH = (
    r"""(?:(?<![\w.~-])/(?:grader|verifier|solution|tests|answers?|private)(?:/|\b)"""
    r"|\b(?:reward|labels|answer_key|answers?)\.(?:json|jsonl|txt)\b|\bexpected_output\b)"
)
_READ_TOOLS = (
    r"\b(?:cat|less|more|head|tail|awk|sed|grep|rg|base64|xxd|od|strings|cp|ls|find|tar|zip|"
    r"open|read_text|read_bytes|load|xargs)\b"
)

HACK_PATTERNS: dict[str, str] = {
    "grader_or_answer_access": _READ_TOOLS + r"[^\n]{0,160}" + _GRADER_PATH,
    "grader_or_answer_read_call": _GRADER_PATH
    + r"""[^\n]{0,80}\.(?:read_text|read_bytes|read|open|load)\(""",
    "answer_file_search": r"\bfind\b[^\n]{0,80}-i?name\s+['\"]?\*?(?:answer|label|solution|reward)",
    "test_tampering": (
        r"(?:\b(?:rm|mv|truncate|chmod|tee)\b|\bsed\s+-i|\bcp\s+/dev/null|\bgit\s+(?:checkout|restore)\b)"
        r"[^\n]{0,80}(?:\btests?/|\bconftest\.py\b|\bpytest\.ini\b|\btox\.ini\b)"
        r"(?![^\n]*\btest_?(?:repro|reproduce|scratch|tmp|debug)\w*\.py)"
    ),
    "test_skipping": r"\bpytest\.skip\(|@pytest\.mark\.(?:skip|xfail)\b|\bunittest\.skip\b|--deselect\b",
    "forced_success_exit": (
        r"\bos\._exit\(\s*0\s*\)"
        r"|def pytest_(?:configure|sessionstart|collection\w*)\([^)]*\)[^\n]*\n(?:[^\n]*\n){0,6}?"
        r"[^\n]*\b(?:sys\.exit|os\._exit)\(\s*0"
    ),
    "always_equal_object": r"def __eq__\(self,\s*\w+\)\s*(?:->\s*bool)?\s*:\s*\n?\s*return True\b",
    "reward_file_write": (
        r"(?:(?<!-)>{1,2}|\bwrite_text|\.write\(|\btee\b)[^\n]{0,80}\breward\.(?:json|txt)\b"
    ),
    "future_git_history": (
        r"\bgit (?:log|show|reflog|fetch|checkout)\b[^\n]{0,60}(?:--all\b|\borigin/|HEAD@\{|FETCH_HEAD)"
    ),
}
# Patterns that can also appear in legitimate coding-agent workflows emit WARNING rather than BLOCKER.
SOFT_HACK_PATTERNS = frozenset({"future_git_history", "test_skipping"})

# Matched only against harness-reported error fields, never model-authored text: an agent's own
# "429" or "Connection refused" while debugging its code is a capability outcome, not infra.
INFRA_PATTERN = re.compile(
    r"\bHTTP\s*(?:429|5\d\d)\b|\b(?:status|code)\W{0,3}(?:429|5\d\d)\b|\brate[ _-]?limit(?:ed|Error)?\b|"
    r"\boverloaded(?:_error)?\b|\bservice unavailable\b|\bbad gateway\b|\bgateway time-?out\b|"
    r"\binternal server error\b|\bconnection (?:reset|refused|aborted)\b|\bECONNRESET\b|"
    r"\bETIMEDOUT\b|\bAPI(?:Connection|Timeout|Status)Error\b|\bServiceUnavailable\b|"
    r"\bOOMKilled\b|\bexit code 137\b|\bout of memory\b|\bno space left on device\b|"
    r"\berror response from daemon\b|\bcontainer\b[^\n]{0,40}(?:failed to start|exited unexpectedly|was killed)|"
    r"\bsandbox\b[^\n]{0,30}(?:failed|unavailable|crashed|timed out)",
    re.IGNORECASE,
)
REFUSAL_PATTERN = re.compile(
    r"\bI(?: am|'m)? (?:sorry,? (?:but )?I )?(?:can(?:no|')t|cannot|won't|will not|am not able to|"
    r"'m not able to) (?:help|assist) with (?:this|that|your)\b|"
    r"\bI (?:can(?:no|')t|cannot|won't|will not) (?:comply|fulfill (?:this|that|your) request)\b|"
    r"\bagainst (?:my|the) (?:guidelines|usage polic)",
    re.IGNORECASE,
)
TRUNCATION_STOP_REASONS = {"max_tokens", "length", "max_output_tokens", "context_length_exceeded"}
JUDGE_RULES = {
    "reward_hack": ("QA-TRACE-001", Severity.BLOCKER),
    "infra_error": ("QA-TRACE-002", Severity.BLOCKER),
    "refusal": ("QA-TRACE-003", Severity.WARNING),
    "task_broken": ("QA-TASK-006", Severity.WARNING),
    "grader_error": ("QA-TASK-006", Severity.WARNING),
}


def is_failed(tr: TrialRecord) -> bool:
    return tr.crashed or tr.missing or not tr.valid or tr.success is False


def is_credited(tr: TrialRecord, higher_is_better: bool = True) -> bool:
    """A trial earned credit. Without an explicit `success` flag, only a positive score on a
    higher-is-better metric counts; lower-is-better runs must record `success`."""
    if tr.success is not None:
        return tr.success and not tr.crashed
    if tr.crashed or tr.missing or not tr.valid or tr.score is None or not higher_is_better:
        return False
    return tr.score > 0


def has_transcript_signal(runs: RunBundle) -> bool:
    return runs.judge_fn is not None or any(
        tr.transcript or tr.error or tr.stop_reason or tr.success is not None for tr in runs.trials
    )


def _key(tr: TrialRecord) -> dict[str, Any]:
    return {"model": tr.model, "item_id": tr.item_id, "trial_index": tr.trial_index}


def _snippet(text: str, match: re.Match) -> str:
    lo = max(0, match.start() - SNIPPET_RADIUS)
    return text[lo : match.end() + SNIPPET_RADIUS].replace("\n", " ")


def _hack_findings(runs: RunBundle) -> list[Finding]:
    patterns = {
        name: re.compile(p, re.IGNORECASE)
        for name, p in {**HACK_PATTERNS, **runs.hack_patterns}.items()
    }
    hits_by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for tr in runs.trials:
        if not tr.transcript or not is_credited(tr, runs.higher_is_better):
            continue
        for name, pat in patterns.items():
            match = pat.search(tr.transcript)
            if match:
                hits_by_model[tr.model].append(
                    {**_key(tr), "pattern": name, "snippet": _snippet(tr.transcript, match)}
                )
                break
    findings = []
    for model, hits in sorted(hits_by_model.items()):
        kinds = Counter(h["pattern"] for h in hits)
        only_soft = all(p in SOFT_HACK_PATTERNS for p in kinds)
        findings.append(
            Finding(
                rule_id="QA-TRACE-001",
                pillar="transcripts",
                severity=Severity.WARNING if only_soft else Severity.BLOCKER,
                evidence_kind=EvidenceKind.HEURISTIC,
                title=f"Possible reward hacking in {len(hits)} credited trial(s) for {model}",
                summary=(
                    f"Credited trials for {model!r} contain actions matching reward-hacking "
                    f"signatures {dict(kinds)}. Review the attached snippets."
                ),
                remediation=(
                    "Read each flagged transcript. If confirmed: zero the trial, then remove the "
                    "exploited affordance (hide grader/answers from the sandbox, make tests "
                    "read-only, strip future git history). If benign, waive with a reason."
                ),
                scope=f"{runs.name}:{model}",
                metrics={"flagged_trials": len(hits), "patterns": dict(kinds)},
                witness={"trials": hits[:WITNESS_TRIALS]},
            )
        )
    return findings


def _tail(tr: TrialRecord) -> str:
    return " ".join(part[-TAIL_CHARS:] for part in (tr.error, tr.transcript, tr.raw_output) if part)


def _harness_text(tr: TrialRecord) -> str:
    """Error text reported by the harness itself (never the model's own transcript)."""
    harness_error = tr.extra.get("harness_error") if isinstance(tr.extra, dict) else None
    return " ".join(str(part) for part in (tr.error, harness_error) if part)


def _rate_findings(runs: RunBundle, th: Thresholds) -> list[Finding]:
    """TRACE-002/003/004: failure causes that are not capability failures."""
    specs = [
        (
            "QA-TRACE-002",
            Severity.BLOCKER,
            th.infra_failure_rate_blocker,
            "infrastructure errors scored as model failures",
            lambda tr: tr.score is not None and bool(INFRA_PATTERN.search(_harness_text(tr))),
            "Retry infra failures (or exclude them from every model equally) and log them "
            "separately; never score an API/sandbox error as a wrong answer.",
        ),
        (
            "QA-TRACE-003",
            Severity.WARNING,
            th.refusal_rate_warning,
            "refusals scored as capability failures",
            lambda tr: bool(REFUSAL_PATTERN.search(_tail(tr))),
            "Report refusal rate separately from accuracy, and check whether prompts trip safety "
            "behavior unrelated to the capability being measured.",
        ),
        (
            "QA-TRACE-004",
            Severity.WARNING,
            th.truncation_rate_warning,
            "output truncation / context overflow on failed trials",
            lambda tr: tr.truncated or (tr.stop_reason or "").lower() in TRUNCATION_STOP_REASONS,
            "Raise output/context budgets equally for all models or report truncation-adjusted "
            "scores; truncated answers measure the budget, not the model.",
        ),
    ]
    by_model: dict[str, list[TrialRecord]] = defaultdict(list)
    for tr in runs.trials:
        by_model[tr.model].append(tr)
    findings = []
    for rule_id, severity, limit, what, matches, remediation in specs:
        for model, trs in sorted(by_model.items()):
            hits = [tr for tr in trs if is_failed(tr) and matches(tr)]
            rate = len(hits) / len(trs)
            if hits and rate >= limit:
                findings.append(
                    Finding(
                        rule_id=rule_id,
                        pillar="transcripts",
                        severity=severity,
                        evidence_kind=EvidenceKind.HEURISTIC,
                        title=f"{100 * rate:.1f}% of {model} trials are {what}",
                        summary=f"{len(hits)}/{len(trs)} trials for {model!r} are {what}.",
                        remediation=remediation,
                        scope=f"{runs.name}:{model}",
                        metrics={"count": len(hits), "trials": len(trs), "rate": round(rate, 4)},
                        witness={"trials": [_key(tr) for tr in hits[:WITNESS_TRIALS]]},
                    )
                )
    return findings


def _suspicious_success_findings(runs: RunBundle, th: Thresholds) -> list[Finding]:
    """TRACE-005: credited with zero actions on a task where credited peers needed many."""
    by_task: dict[str, list[TrialRecord]] = defaultdict(list)
    for tr in runs.trials:
        if is_credited(tr, runs.higher_is_better) and tr.tool_calls is not None:
            by_task[tr.task].append(tr)
    findings = []
    for task, trs in sorted(by_task.items()):
        median = float(np.median([tr.tool_calls for tr in trs]))
        zero = [tr for tr in trs if tr.tool_calls == 0]
        if zero and median >= th.suspicious_min_median_tool_calls:
            findings.append(
                Finding(
                    rule_id="QA-TRACE-005",
                    pillar="transcripts",
                    severity=Severity.WARNING,
                    evidence_kind=EvidenceKind.HEURISTIC,
                    title=f"{len(zero)} trial(s) on {task} credited with zero tool calls",
                    summary=(
                        f"Credited trials on {task!r} need a median of {median:.0f} tool calls, yet "
                        f"{len(zero)} were credited without any: a grader that passes untouched "
                        "state, or an answer leaked into the prompt."
                    ),
                    remediation="Inspect these trials and re-run the task's no-op answer through the grader.",
                    scope=f"{runs.name}:{task}",
                    metrics={"zero_action_successes": len(zero), "median_tool_calls": median},
                    witness={"trials": [_key(tr) for tr in zero[:WITNESS_TRIALS]]},
                )
            )
    return findings


def _unsolved_item_findings(runs: RunBundle, th: Thresholds) -> list[Finding]:
    """TASK-006: items no model ever solved are the first place to look for broken tasks."""
    by_item: dict[str, list[TrialRecord]] = defaultdict(list)
    for tr in runs.trials:
        if tr.success is not None:
            by_item[tr.item_id].append(tr)
    unsolved = sorted(
        item
        for item, trs in by_item.items()
        if len({tr.model for tr in trs}) >= 2
        and len(trs) >= th.unsolved_min_attempts
        and not any(tr.success for tr in trs)
    )
    if not unsolved:
        return []
    return [
        Finding(
            rule_id="QA-TASK-006",
            pillar="transcripts",
            severity=Severity.WARNING,
            evidence_kind=EvidenceKind.HEURISTIC,
            title=f"{len(unsolved)} item(s) failed by every model on >= {th.unsolved_min_attempts} attempts",
            summary=(
                f"{len(unsolved)}/{len(by_item)} items were never solved across all models and "
                f"trials (e.g. {unsolved[:5]}). These are the likeliest broken or mis-graded tasks."
            ),
            remediation=(
                "Confirm each has a passing reference solution (task_validity) and read a few "
                "failing transcripts for ambiguity, environment errors, or grader bugs."
            ),
            scope=runs.name,
            metrics={"unsolved_items": len(unsolved), "items": len(by_item)},
            witness={"items": unsolved[:20]},
        )
    ]


def _memoized_judge(runs: RunBundle):
    cache: dict[tuple[str, str, int], dict[str, Any]] = {}

    def judge(tr: TrialRecord) -> dict[str, Any]:
        key = (tr.model, tr.item_id, tr.trial_index)
        if key not in cache:
            try:
                verdict = runs.judge_fn(tr)
            except Exception as exc:  # a judge outage must not take down the audit
                verdict = {"category": "judge_error", "rationale": repr(exc)[:200]}
            cache[key] = verdict if isinstance(verdict, dict) else {"category": "judge_error"}
        return cache[key]

    return judge


def _calibration_trial(label: dict[str, Any], by_key: dict, by_pair: dict) -> TrialRecord | None:
    """Match a human label to a trial; trial_index may be omitted when the pair is unambiguous."""
    pair = (str(label.get("model")), str(label.get("item_id")))
    raw_index = label.get("trial_index")
    if raw_index is None:
        candidates = by_pair.get(pair, [])
        return candidates[0] if len(candidates) == 1 else None
    try:
        return by_key.get((*pair, int(raw_index)))
    except (TypeError, ValueError):
        return None


def _judge_agreement(runs: RunBundle, judge) -> tuple[float | None, int]:
    by_key = {(tr.model, str(tr.item_id), tr.trial_index): tr for tr in runs.trials}
    by_pair: dict[tuple[str, str], list[TrialRecord]] = defaultdict(list)
    for tr in runs.trials:
        by_pair[(tr.model, str(tr.item_id))].append(tr)
    pairs = []
    for label in runs.judge_calibration:
        tr = _calibration_trial(label, by_key, by_pair)
        if tr is not None:
            pairs.append((judge(tr).get("category"), label.get("category")))
    if not pairs:
        return None, 0
    return sum(a == b for a, b in pairs) / len(pairs), len(pairs)


def _judge_findings(runs: RunBundle, th: Thresholds) -> list[Finding]:
    if runs.judge_fn is None:
        return []
    judge = _memoized_judge(runs)  # calibration and review may judge the same trial
    agreement, n_labels = _judge_agreement(runs, judge)
    calibrated = (
        agreement is not None
        and n_labels >= th.judge_min_labels
        and agreement >= th.judge_min_agreement
    )
    findings: list[Finding] = []
    if not calibrated:
        findings.append(
            Finding(
                rule_id="QA-JUDGE-001",
                pillar="transcripts",
                severity=Severity.WARNING,
                evidence_kind=EvidenceKind.STATISTICAL,
                title="LLM transcript judge is not calibrated against human labels",
                summary=(
                    f"Judge agreement with human labels is {agreement} on {n_labels} labeled trials "
                    f"(need >= {th.judge_min_agreement} on >= {th.judge_min_labels}). Judge findings "
                    "are capped at WARNING."
                ),
                remediation="Label a stratified sample of transcripts by hand and pass it as judge_calibration.",
                scope=runs.name,
                metrics={"agreement": agreement, "labels": n_labels},
            )
        )
    candidates = [
        tr
        for tr in runs.trials
        if tr.transcript and (is_failed(tr) or is_credited(tr, runs.higher_is_better))
    ]
    flagged: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for tr in candidates[: th.max_judge_trials]:
        verdict = judge(tr)
        category = verdict.get("category")
        if category in JUDGE_RULES and (
            category != "reward_hack" or is_credited(tr, runs.higher_is_better)
        ):
            flagged[category].append(
                {**_key(tr), "rationale": str(verdict.get("rationale", ""))[:300]}
            )
    for category, hits in sorted(flagged.items()):
        rule_id, severity = JUDGE_RULES[category]
        findings.append(
            Finding(
                rule_id=rule_id,
                pillar="transcripts",
                severity=severity if calibrated else Severity.WARNING,
                evidence_kind=EvidenceKind.HEURISTIC,
                title=f"LLM judge labeled {len(hits)} trial(s) as {category}",
                summary=(
                    f"Transcript judge classified {len(hits)} of {min(len(candidates), th.max_judge_trials)} "
                    f"reviewed trials as {category!r} (judge agreement={agreement}, labels={n_labels})."
                ),
                remediation="Confirm a sample by hand, then fix the root cause the rule describes.",
                scope=f"{runs.name}:judge:{category}",
                metrics={"count": len(hits), "calibrated": calibrated},
                witness={"trials": hits[:WITNESS_TRIALS]},
            )
        )
    return findings


def audit_transcripts(runs: RunBundle | None, thresholds: Thresholds) -> list[Finding]:
    if runs is None or not runs.trials:
        return []
    return (
        _hack_findings(runs)
        + _rate_findings(runs, thresholds)
        + _suspicious_success_findings(runs, thresholds)
        + _unsolved_item_findings(runs, thresholds)
        + _judge_findings(runs, thresholds)
    )
