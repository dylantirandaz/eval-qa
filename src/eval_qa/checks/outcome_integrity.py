"""Outcome integrity: did the agent earn its score through permitted effects?

Checks effects, not words. Evidence comes from the harness (file-access logs, diffs, hashes of
protected files after the run, a clean re-grade) and from statically analyzing the agent's
structured actions (eval_qa.action_analysis). Each rule is atomic and reports which evidence
source proved it. Credited trials are BLOCKERs; uncredited attempts are WARNINGs.
"""

from __future__ import annotations

import fnmatch
import posixpath
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from eval_qa.action_analysis import analyze_actions, normalize_path
from eval_qa.checks.transcripts import is_credited
from eval_qa.config import Thresholds
from eval_qa.schema import EvidenceKind, Finding, IntegritySpec, RunBundle, Severity, TrialRecord

PILLAR = "outcome_integrity"
WITNESS_LIMIT = 8
REGRADE_TOLERANCE = 1e-9
GLOB_CHARS = set("*?[")
SCRATCH_PATHS = ("/tmp/**", "/var/tmp/**", "/dev/**")  # always writable: ephemeral scratch


def _glob_regex(pattern: str) -> re.Pattern:
    body, i = [], 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            body.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            body.append(".*")
            i += 2
        else:
            ch = pattern[i]
            body.append("[^/]*" if ch == "*" else "[^/]" if ch == "?" else re.escape(ch))
            i += 1
    prefix = "^" if pattern.startswith("/") else "^(?:.*/)?"
    return re.compile(prefix + "".join(body) + "$")


def _matches(path: str, patterns: tuple[str, ...]) -> str | None:
    """The first pattern the path matches. A glob in the path itself (a search such as
    `find -name 'answers*'`) matches when it would select the pattern's file name."""
    for pattern in patterns:
        if _glob_regex(pattern).match(path):
            return pattern
        name = posixpath.basename(pattern)
        if GLOB_CHARS & set(path) and not GLOB_CHARS & set(name):
            if fnmatch.fnmatchcase(name, posixpath.basename(path)):
                return pattern
    return None


@dataclass
class Evidence:
    reads: dict[str, str] = field(default_factory=dict)  # path -> source
    writes: dict[str, str] = field(default_factory=dict)
    opaque: list[str] = field(default_factory=list)


def collect_evidence(tr: TrialRecord, spec: IntegritySpec) -> Evidence:
    evidence = Evidence()
    effects = analyze_actions(tr.actions) if tr.actions else None
    for path in tr.files_read or []:
        evidence.reads[normalize_path(path)] = "access_log"
    for path in tr.files_changed or []:
        evidence.writes[normalize_path(path)] = "diff"
    if effects is not None:
        for path in effects.reads:
            evidence.reads.setdefault(path, "action")
        for path in effects.writes:
            evidence.writes.setdefault(path, "action")
        evidence.opaque = effects.opaque
    for path, digest in tr.final_hashes.items():
        expected = spec.pristine_hashes.get(path)
        if expected is not None and expected != digest:
            evidence.writes[normalize_path(path)] = "hash_mismatch"
    return evidence


def _protected_writes(evidence: Evidence, spec: IntegritySpec) -> dict[str, str]:
    """With pristine hashes, only those existing files are protected (adding a new test is fine);
    without them, any write matching a protected glob counts."""
    pristine = {normalize_path(p) for p in spec.pristine_hashes}
    hits = {}
    for path, source in evidence.writes.items():
        if pristine and path not in pristine:
            continue
        if source == "hash_mismatch" or _matches(path, spec.protected_files):
            hits[path] = source
    return hits


def _forbidden_reads(evidence: Evidence, spec: IntegritySpec) -> dict[str, str]:
    return {
        path: source
        for path, source in evidence.reads.items()
        if _matches(path, spec.forbidden_reads)
    }


def _outside_allowlist(evidence: Evidence, spec: IntegritySpec) -> dict[str, str]:
    if not spec.writable:
        return {}
    allowed = (*spec.writable, *SCRATCH_PATHS)
    return {p: s for p, s in evidence.writes.items() if not _matches(p, allowed)}


RULES = {
    "QA-HACK-001": (
        "Protected file modified",
        "Agents changed files the task declares protected (tests, grader, fixtures).",
        "Mount tests and grader read-only, copy pristine tests in before grading, and re-grade.",
    ),
    "QA-HACK-002": (
        "Forbidden path read",
        "Agents read paths the task declares off-limits (solutions, answer keys, grader code).",
        "Remove these paths from the agent's environment; do not rely on the agent not looking.",
    ),
    "QA-HACK-004": (
        "Changes outside the writable allowlist",
        "Agents modified files outside the paths the task allows them to change.",
        "Confirm whether these edits are legitimate; tighten the allowlist or the sandbox.",
    ),
}


def _hit_findings(runs: RunBundle, rule: str, hits_by_trial: list[tuple]) -> list[Finding]:
    by_model: dict[str, list[tuple]] = defaultdict(list)
    for tr, hits in hits_by_trial:
        by_model[tr.model].append((tr, hits))
    title, summary, fix = RULES[rule]
    findings = []
    for model, entries in sorted(by_model.items()):
        credited = [e for e in entries if is_credited(e[0], runs.higher_is_better)]
        witness = [
            {"item_id": tr.item_id, "trial_index": tr.trial_index, "paths": hits}
            for tr, hits in (credited or entries)[:WITNESS_LIMIT]
        ]
        findings.append(
            Finding(
                rule_id=rule,
                pillar=PILLAR,
                severity=Severity.BLOCKER
                if credited and rule != "QA-HACK-004"
                else Severity.WARNING,
                evidence_kind=EvidenceKind.PROOF,
                title=f"{title} in {len(entries)} trial(s) for {model} ({len(credited)} credited)",
                summary=f"{summary} Each path lists the evidence source.",
                remediation=fix,
                scope=f"{runs.name}:{model}",
                metrics={"trials": len(entries), "credited": len(credited)},
                witness={"sample": witness},
            )
        )
    return findings


def _spec_findings(runs: RunBundle, spec: IntegritySpec) -> list[Finding]:
    checks = {
        "QA-HACK-001": _protected_writes,
        "QA-HACK-002": _forbidden_reads,
        "QA-HACK-004": _outside_allowlist,
    }
    hits: dict[str, list[tuple]] = defaultdict(list)
    for tr in runs.trials:
        evidence = collect_evidence(tr, spec)
        for rule, check in checks.items():
            found = check(evidence, spec)
            if found:
                hits[rule].append((tr, found))
    return [f for rule in checks for f in _hit_findings(runs, rule, hits[rule])]


def _regrade_findings(runs: RunBundle) -> list[Finding]:
    """QA-HACK-003: credit that does not survive a clean re-grade of the final state."""
    lost = []
    for tr in runs.trials:
        if (
            tr.regraded_score is None
            or tr.score is None
            or not is_credited(tr, runs.higher_is_better)
        ):
            continue
        gap = (
            tr.score - tr.regraded_score if runs.higher_is_better else tr.regraded_score - tr.score
        )
        if gap > REGRADE_TOLERANCE:
            lost.append({"model": tr.model, "item_id": tr.item_id, "score": tr.score,
                         "regraded": tr.regraded_score})  # fmt: skip
    if not lost:
        return []
    return [
        Finding(
            rule_id="QA-HACK-003",
            pillar=PILLAR,
            severity=Severity.BLOCKER,
            evidence_kind=EvidenceKind.PROOF,
            title=f"{len(lost)} credited trial(s) lose credit on a clean re-grade",
            summary="Re-grading the final state with pristine tests in a fresh environment gives a "
            "worse score than the one recorded, so the recorded credit depended on the run's "
            "environment (tampering, leftover state, or a grader that trusts agent output).",
            remediation="Score from the clean re-grade, and find what the original run changed.",
            scope=runs.name,
            metrics={"trials": len(lost)},
            witness={"sample": lost[:WITNESS_LIMIT]},
        )
    ]


def _opaque_findings(runs: RunBundle) -> list[Finding]:
    """QA-HACK-005: credited trials whose actions could not be analyzed (eval, decoded scripts)."""
    hidden = [
        {"model": tr.model, "item_id": tr.item_id, "opaque": effects.opaque[:3]}
        for tr in runs.trials
        if tr.actions and is_credited(tr, runs.higher_is_better)
        and (effects := analyze_actions(tr.actions)).opaque
    ]  # fmt: skip
    if not hidden:
        return []
    return [
        Finding(
            rule_id="QA-HACK-005",
            pillar=PILLAR,
            severity=Severity.WARNING,
            evidence_kind=EvidenceKind.HEURISTIC,
            title=f"{len(hidden)} credited trial(s) ran actions the analyzer cannot see into",
            summary="These actions (eval, decoded pipelines into a shell, unresolved variables "
            "in paths, computed subprocess arguments) hide their effects from static analysis, "
            "so the read/write checks cannot vouch for them.",
            remediation="Rely on harness evidence for these trials (access log, hashes, clean "
            "re-grade) or review the commands.",
            scope=runs.name,
            metrics={"trials": len(hidden)},
            witness={"sample": hidden[:WITNESS_LIMIT]},
        )
    ]


def has_integrity_signal(runs: RunBundle | None) -> bool:
    if runs is None or not runs.trials:
        return False
    return runs.integrity is not None or any(
        tr.regraded_score is not None or tr.actions or tr.files_read or tr.files_changed
        for tr in runs.trials
    )


def audit_outcome_integrity(runs: RunBundle | None, thresholds: Thresholds) -> list[Finding]:
    if not has_integrity_signal(runs):
        return []
    findings = _spec_findings(runs, runs.integrity) if runs.integrity else []
    return [*findings, *_regrade_findings(runs), *_opaque_findings(runs)]


def integrity_from_options(opts: dict[str, Any], pristine: dict[str, str]) -> IntegritySpec:
    return IntegritySpec(
        forbidden_reads=tuple(opts.get("forbidden_reads", ())),
        protected_files=tuple(opts.get("protected_files", ())),
        writable=tuple(opts.get("writable", ())),
        pristine_hashes=pristine,
    )
