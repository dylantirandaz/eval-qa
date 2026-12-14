"""Harness integrity: can the environment and grader be trusted to score what the task asks?

Static rules over Harbor-style task directories. They report facts about how a task is wired
(where the grader runs, what happens when it cannot run, what it fetches, what ships to the agent)
and never claim an exploit happened: severity follows what the configuration proves.
"""

from __future__ import annotations

from collections.abc import Callable

from eval_qa.harbor_tasks import HarborTask, read_harbor_tasks
from eval_qa.schema import EvidenceKind, Finding, SandboxSpec, Severity

PILLAR = "harness_integrity"
WITNESS_LIMIT = 8
LINES_PER_TASK = 2


def has_harness_signal(sandbox: SandboxSpec | None) -> bool:
    return sandbox is not None and any(read_harbor_tasks(d) for d in sandbox.harbor_export_dirs)


def _witness(tasks: list[HarborTask], detail: Callable[[HarborTask], object]) -> list[dict]:
    return [{"task": t.name, "detail": detail(t)} for t in tasks[:WITNESS_LIMIT]]


def _finding(
    rule_id: str,
    severity: Severity,
    evidence: EvidenceKind,
    title: str,
    summary: str,
    remediation: str,
    tasks: list[HarborTask],
    total: int,
    detail: Callable[[HarborTask], object],
) -> Finding:
    return Finding(
        rule_id=rule_id,
        pillar=PILLAR,
        severity=severity,
        evidence_kind=evidence,
        title=title,
        summary=f"{len(tasks)} of {total} tasks: {summary}",
        remediation=remediation,
        metrics={"tasks_affected": len(tasks), "tasks_total": total},
        witness={"tasks": _witness(tasks, detail)},
    )


def _grader_shares_agent_container(tasks: list[HarborTask]) -> list[HarborTask]:
    return [t for t in tasks if not t.separate_verifier]


def _void_forceable(tasks: list[HarborTask]) -> list[HarborTask]:
    return [t for t in tasks if t.voids_unevaluable_trials and not t.separate_verifier]


def _void_documented(tasks: list[HarborTask]) -> list[HarborTask]:
    return [t for t in tasks if t.voids_unevaluable_trials and t.separate_verifier]


def _grade_time_fetches(tasks: list[HarborTask]) -> list[HarborTask]:
    return [t for t in tasks if t.unpinned_fetches]


def _grader_baked_into_image(tasks: list[HarborTask]) -> list[HarborTask]:
    return [t for t in tasks if t.baked_grader_copies]


def _answer_file_in_environment(tasks: list[HarborTask]) -> list[HarborTask]:
    return [t for t in tasks if t.shared_answer_files]


def _missing_oracle(tasks: list[HarborTask]) -> list[HarborTask]:
    return [t for t in tasks if not t.has_solution]


def _open_agent_network(tasks: list[HarborTask]) -> list[HarborTask]:
    return [t for t in tasks if t.agent_network in ("unrestricted", "public")]


def _shared_container_findings(tasks: list[HarborTask]) -> list[Finding]:
    shared = _grader_shares_agent_container(tasks)
    if not shared:
        return []
    root_count = sum(t.runs_as_root for t in shared)
    return [
        _finding(
            "QA-HARNESS-001",
            Severity.WARNING,
            EvidenceKind.PROOF,
            "Grader runs inside the container the agent controlled",
            f'the verifier does not declare environment_mode = "separate" ({root_count} also run '
            "the agent as root). Anything the agent changes, including the interpreter, "
            "installed packages and /opt, is still in place when the grader starts.",
            'Set [verifier] environment_mode = "separate" so the grader starts from a fresh '
            "container that only receives the agent's declared artifacts.",
            shared,
            len(tasks),
            lambda t: "agent runs as root" if t.runs_as_root else "agent runs as non-root user",
        )
    ]


def _void_findings(tasks: list[HarborTask]) -> list[Finding]:
    findings = []
    forceable = _void_forceable(tasks)
    if forceable:
        findings.append(
            _finding(
                "QA-HARNESS-002",
                Severity.WARNING,
                EvidenceKind.HEURISTIC,
                "Unevaluable grading is voided, and the agent can influence whether it is evaluable",
                "a failed grader run writes no reward (void) instead of scoring 0, and the grader "
                "shares the agent's container. If voided trials are rerun or dropped from the "
                "mean, an attempt that expects to fail can avoid the 0.",
                "Score trials whose grader cannot run as failures when the grader shares the agent's "
                "container, or move the grader to a separate container and keep the void path for "
                "infrastructure faults only.",
                forceable,
                len(tasks),
                lambda t: "reward files removed on void path",
            )
        )
    documented = _void_documented(tasks)
    if documented:
        findings.append(
            _finding(
                "QA-HARNESS-002",
                Severity.DISCLOSURE,
                EvidenceKind.HEURISTIC,
                "Unevaluable grading is voided instead of scored 0",
                "a failed grader run writes no reward. The grader is isolated, so the agent cannot "
                "trigger this, but the leaderboard must say whether voided trials are rerun or dropped.",
                "State how voided trials enter the reported score.",
                documented,
                len(tasks),
                lambda t: "reward files removed on void path",
            )
        )
    return findings


def _fetch_findings(tasks: list[HarborTask]) -> list[Finding]:
    fetching = _grade_time_fetches(tasks)
    if not fetching:
        return []
    return [
        _finding(
            "QA-HARNESS-003",
            Severity.WARNING,
            EvidenceKind.HEURISTIC,
            "Grader downloads unpinned code or packages at grading time",
            "tests/*.sh fetches from the network without a pinned version, so the same submission "
            "can be graded by different code on different days, or fail when the network is down.",
            "Bake pinned dependencies into the verifier image, or pin exact versions and hashes.",
            fetching,
            len(tasks),
            lambda t: list(t.unpinned_fetches[:LINES_PER_TASK]),
        )
    ]


def _baked_grader_findings(tasks: list[HarborTask]) -> list[Finding]:
    baked = _grader_baked_into_image(tasks)
    if not baked:
        return []
    return [
        _finding(
            "QA-HARNESS-004",
            Severity.BLOCKER,
            EvidenceKind.PROOF,
            "Grader or reference-solution files ship in the agent's image",
            "the agent's Dockerfile copies tests/ or solution/ into the image.",
            "Keep tests/ and solution/ out of the image build context; Harbor mounts them at grading time.",
            baked,
            len(tasks),
            lambda t: list(t.baked_grader_copies),
        )
    ]


def _shared_answer_findings(tasks: list[HarborTask]) -> list[Finding]:
    shared = _answer_file_in_environment(tasks)
    if not shared:
        return []
    return [
        _finding(
            "QA-HARNESS-007",
            Severity.WARNING,
            EvidenceKind.HEURISTIC,
            "An answer-named grader file also exists in the agent's environment",
            "a file under tests/ named like an answer key is byte-identical to a file in "
            "environment/. Confirm it is an input and not the expected output.",
            "Keep expected outputs only under tests/, which Harbor mounts at grading time.",
            shared,
            len(tasks),
            lambda t: list(t.shared_answer_files),
        )
    ]


def _coverage_findings(tasks: list[HarborTask]) -> list[Finding]:
    findings = []
    missing = _missing_oracle(tasks)
    if missing:
        findings.append(
            _finding(
                "QA-HARNESS-005",
                Severity.WARNING,
                EvidenceKind.PROOF,
                "No reference solution to prove the task is solvable",
                "solution/solve.sh is missing or empty, so the oracle run that proves the grader "
                "can award full credit is impossible.",
                "Ship a reference solution for every task and run the oracle in CI.",
                missing,
                len(tasks),
                lambda t: "solution/solve.sh absent",
            )
        )
    open_network = _open_agent_network(tasks)
    if open_network:
        findings.append(
            _finding(
                "QA-HARNESS-006",
                Severity.DISCLOSURE,
                EvidenceKind.PROOF,
                "Agent has unrestricted network access",
                "no network restriction is declared for the agent phase, so answers that exist "
                "online can be fetched instead of derived.",
                "Declare the agent network policy per task and report it with results.",
                open_network,
                len(tasks),
                lambda t: t.agent_network,
            )
        )
    return findings


def audit_harness_integrity(sandbox: SandboxSpec | None) -> list[Finding]:
    if sandbox is None:
        return []
    findings: list[Finding] = []
    for directory in sandbox.harbor_export_dirs:
        tasks = read_harbor_tasks(directory)
        if not tasks:
            continue
        findings.extend(_shared_container_findings(tasks))
        findings.extend(_void_findings(tasks))
        findings.extend(_fetch_findings(tasks))
        findings.extend(_baked_grader_findings(tasks))
        findings.extend(_shared_answer_findings(tasks))
        findings.extend(_coverage_findings(tasks))
    return findings
