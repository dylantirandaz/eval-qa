"""Underspecified tasks: tests that demand knowledge the task statement never gives.

Static (from the test code, statement, and pre-task codebase):
* QA-SPEC-001 tests use project names that exist neither in the statement nor in the codebase,
  so the solver must guess an API name (needs the pre-task repo to be known).
* QA-SPEC-002 tests assert exact messages found neither in the statement nor in the codebase.
* QA-SPEC-003 tests require files the statement never names and the tests do not create.
With the reference solution as a patch (SWE-style tasks), no codebase is needed:
* QA-SPEC-005 tests use a function/class/method that only the reference solution introduces,
  and the statement never names it.
* QA-SPEC-006 tests assert a message that only the reference solution introduces.
Behavioral (from per-test results of model attempts):
* QA-SPEC-004 one test fails across attempts that pass nearly every other test of the task.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from eval_qa.config import Thresholds
from eval_qa.schema import (
    DatasetBundle,
    EvidenceKind,
    Finding,
    ItemRecord,
    RepoKnowledge,
    RunBundle,
    Severity,
)
from eval_qa.test_analysis import (
    TestFacts,
    analyze_tests,
    mentioned,
    patch_delta,
    statement_identifiers,
)

PILLAR = "task_spec"
WITNESS_LIMIT = 10
MIN_KNOWN_STRING = 8
MIN_OTHER_TESTS = 2

RULES = {
    "QA-SPEC-001": (
        "Tests use names the task never gives",
        "Tests call or import project names that appear neither in the task statement nor in "
        "the pre-task codebase, so a correct solution must guess them.",
        "Name the required functions/classes/methods in the statement, or test behavior "
        "through an interface the statement defines.",
    ),
    "QA-SPEC-002": (
        "Tests assert messages the task never states",
        "Tests require exact messages that appear neither in the statement nor in the codebase.",
        "Quote required messages in the statement, or assert on error type / substance.",
    ),
    "QA-SPEC-003": (
        "Tests require files the task never names",
        "Tests read or check paths that the statement never mentions, that do not exist "
        "before the task, and that the tests do not create.",
        "State every output path and format the tests check.",
    ),
    "QA-SPEC-007": (
        "Rubric scores a file the prompt never names",
        "The rubric checks a deliverable by file name that neither the prompt nor the task's "
        "files mention, so a correct deliverable under another name can lose credit.",
        "Name every required deliverable in the prompt, or make the rubric name-agnostic.",
    ),
    "QA-SPEC-005": (
        "Tests use names only the reference solution introduces",
        "Tests call functions, classes or methods that the reference solution adds and the "
        "statement never mentions, so a correct fix under any other name fails.",
        "Name the required API in the statement, or test through an existing interface.",
    ),
    "QA-SPEC-006": (
        "Tests assert messages only the reference solution introduces",
        "Tests require exact messages that the reference solution adds and the statement never "
        "states.",
        "Quote the message in the statement, or assert on the error type.",
    ),
}


DELIVERABLE_FILE = re.compile(
    r"(?<![\w.\-])[A-Za-z0-9][\w\-]*\.(?:xlsx|docx|pptx|csv|pdf)\b", re.IGNORECASE
)


def _rubric_gaps(item: ItemRecord) -> list[str]:
    """Deliverable files the rubric scores but neither the prompt nor the shipped files name."""
    shipped = {str(f).lower() for f in item.visible_metadata.get("files", [])}
    prompt = item.prompt.lower()
    named = {m.lower() for r in item.rubric for m in DELIVERABLE_FILE.findall(r.text)}
    return sorted(f for f in named if f not in prompt and f not in shipped)


def _python_sources(item: ItemRecord) -> dict[str, str]:
    return {p: s for p, s in item.test_sources.items() if p.endswith(".py")}


def _known_string(message: str, repo: RepoKnowledge | None) -> bool:
    if repo is None:
        return False
    lowered = message.lower()
    return any(
        len(s) >= MIN_KNOWN_STRING and (s.lower() in lowered or lowered in s.lower())
        for s in repo.strings
    )


HARNESS_PATH_PREFIXES = ("/logs", "/tests", "/proc", "/tmp", "/dev", "/sys", "/etc", "/usr", "/bin")
HARNESS_PATHS = ("/app", "/opt", "/run", "/var")


def _known_path(path: str, item: ItemRecord) -> bool:
    if path in HARNESS_PATHS or path.startswith(HARNESS_PATH_PREFIXES):
        return True
    bare = path.lstrip("./")
    name = bare.rsplit("/", 1)[-1]
    if mentioned(bare, item.prompt) or mentioned(name, item.prompt):
        return True
    repo_paths = item.repo.paths if item.repo else frozenset()
    if any(p.endswith(bare) or bare.endswith(p) for p in repo_paths):
        return True
    return bool(item.repo) and any(path in s for s in item.repo.strings)  # the codebase writes it


def _pre_existing_test_text(item: ItemRecord) -> str:
    """Test code as it was before the task: the test files minus the lines the test patch adds.
    A name the old tests already use is an existing API that the solution merely re-defines."""
    tests = patch_delta(item.test_patch or "")
    added = set(tests.added_text.splitlines())
    current = "\n".join(_python_sources(item).values()).splitlines()
    return "\n".join([tests.kept_text, *(line for line in current if line not in added)])


GENERIC_NAMES = frozenset(
    {"run", "main", "get", "post", "put", "patch", "delete", "read", "write", "open", "close",
     "start", "stop", "call", "setup", "init", "load", "save", "send", "update", "execute",
     "parse", "build", "create", "add", "remove", "name", "value", "data", "path", "id"}
)  # fmt: skip


def _solution_gaps(item: ItemRecord, facts: TestFacts) -> dict[str, list[str]]:
    """Names and messages the tests need that exist only because the reference solution adds them."""
    solution = patch_delta(item.solution_patch or "")
    before_tests = _pre_existing_test_text(item)
    stated = statement_identifiers(item.prompt)
    new_names = solution.added_defs - solution.removed_defs
    names = sorted(
        n
        for n in (facts.project_names | facts.referenced_names)
        & new_names - facts.defined_names - facts.guarded_names - GENERIC_NAMES
        if not (n.startswith("__") and n.endswith("__"))
        and n not in stated
        and not re.search(rf"\b{re.escape(n)}\b", before_tests)
    )
    messages = sorted(
        m
        for m in facts.asserted_messages
        if not mentioned(m, item.prompt)
        and m.lower() in solution.added_text.lower()
        and m.lower() not in solution.kept_text.lower()
        and m.lower() not in before_tests.lower()
    )
    return {k: v for k, v in (("QA-SPEC-005", names), ("QA-SPEC-006", messages)) if v}


def item_gaps(item: ItemRecord) -> dict[str, list[str]]:
    """Atomic facts about one item's tests that its statement does not support."""
    repo = item.repo
    facts = analyze_tests(_python_sources(item), repo.packages if repo else frozenset())
    gaps: dict[str, list[str]] = {}
    if unnamed := _rubric_gaps(item):
        gaps["QA-SPEC-007"] = unnamed
    if item.solution_patch:
        gaps.update(_solution_gaps(item, facts))
        if repo is None:  # without the codebase, pre-existing messages and paths look unstated
            return gaps
    if repo is not None:
        known = repo.symbols | statement_identifiers(item.prompt) | facts.defined_names
        unknown = sorted(facts.project_names - known)
        if unknown:
            gaps["QA-SPEC-001"] = unknown
    messages = sorted(
        m
        for m in facts.asserted_messages
        if not mentioned(m, item.prompt) and not _known_string(m, repo)
    )
    if messages:
        gaps["QA-SPEC-002"] = messages
    paths = sorted(p for p in facts.required_paths if not _known_path(p, item))
    if paths:
        gaps["QA-SPEC-003"] = paths
    return gaps


def _static_findings(dataset: DatasetBundle) -> list[Finding]:
    by_rule: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in dataset.items:
        if not _python_sources(item) and not item.rubric:
            continue
        for rule, values in item_gaps(item).items():
            by_rule[rule].append({"item_id": item.item_id, "missing": values[:WITNESS_LIMIT]})
    findings = []
    for rule, (title, summary, fix) in RULES.items():
        affected = by_rule.get(rule)
        if not affected:
            continue
        findings.append(
            Finding(
                rule_id=rule,
                pillar=PILLAR,
                severity=Severity.WARNING,
                evidence_kind=EvidenceKind.HEURISTIC,
                title=f"{title} ({len(affected)} task(s))",
                summary=summary,
                remediation=fix,
                scope=dataset.name,
                metrics={"tasks": len(affected)},
                witness={"sample": affected[:WITNESS_LIMIT]},
            )
        )
    return findings


def _suspicious_tests(attempts: list[dict[str, bool]], th: Thresholds) -> dict[str, dict]:
    """Tests that fail in most near-correct attempts (attempts passing almost all other tests)."""
    tests = sorted({t for a in attempts for t in a})
    flagged = {}
    for test in tests:
        near = []
        for attempt in attempts:
            others = [ok for t, ok in attempt.items() if t != test]
            if test in attempt and len(others) >= MIN_OTHER_TESTS:
                if sum(others) / len(others) >= th.spec_near_correct_share:
                    near.append(attempt[test])
        if len(near) >= th.spec_min_near_correct_attempts:
            fail_share = 1 - sum(near) / len(near)
            if fail_share >= th.spec_test_fail_share:
                flagged[test] = {"near_correct_attempts": len(near), "fail_share": fail_share}
    return flagged


def _behavioral_findings(runs: RunBundle, th: Thresholds) -> list[Finding]:
    attempts: dict[str, list[tuple[str, dict[str, bool]]]] = defaultdict(list)
    for tr in runs.trials:
        if tr.test_results:
            attempts[tr.item_id].append((tr.model, tr.test_results))
    affected = []
    for item_id, entries in sorted(attempts.items()):
        if len({model for model, _ in entries}) < 2:
            continue
        flagged = _suspicious_tests([results for _, results in entries], th)
        if flagged:
            affected.append({"item_id": item_id, "tests": flagged})
    if not affected:
        return []
    return [
        Finding(
            rule_id="QA-SPEC-004",
            pillar=PILLAR,
            severity=Severity.WARNING,
            evidence_kind=EvidenceKind.STATISTICAL,
            title=f"Tests that near-correct solutions consistently fail ({len(affected)} task(s))",
            summary="Across models, attempts that pass nearly every other test of the task fail "
            "these tests, the signature of a test checking behavior the statement does not "
            "specify (or a broken test).",
            remediation="Review each listed test against the statement; fix the test or state "
            "the behavior it requires.",
            scope=runs.name,
            metrics={"tasks": len(affected)},
            witness={"sample": affected[:WITNESS_LIMIT]},
        )
    ]


def has_spec_signal(dataset: DatasetBundle | None, runs: RunBundle | None) -> bool:
    has_tests = dataset is not None and any(
        _python_sources(it) or it.rubric for it in dataset.items
    )
    has_results = runs is not None and any(tr.test_results for tr in runs.trials)
    return has_tests or has_results


def audit_task_spec(
    dataset: DatasetBundle | None, runs: RunBundle | None, thresholds: Thresholds
) -> list[Finding]:
    findings = _static_findings(dataset) if dataset is not None else []
    if runs is not None:
        findings.extend(_behavioral_findings(runs, thresholds))
    return findings
