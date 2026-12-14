"""Top-level audit orchestrator: runs selected pillars, applies signed waivers, and computes gate result."""

from __future__ import annotations

from dataclasses import replace
from typing import Callable

from eval_qa.checks import (
    audit_cohorts_and_ceilings,
    audit_contamination,
    audit_data_hygiene,
    audit_fairness_and_gaming,
    audit_scorer_and_verifier,
    audit_shortcuts_and_selection,
    audit_splits_and_leakage,
    audit_stats_and_provenance,
    audit_task_validity,
    audit_transcripts,
)
from eval_qa.checks.construct_validity import audit_construct_validity, has_validity_signal
from eval_qa.checks.contamination import has_contamination_signal
from eval_qa.checks.harness_integrity import audit_harness_integrity, has_harness_signal
from eval_qa.checks.item_analysis import audit_item_analysis, has_item_signal
from eval_qa.checks.outcome_integrity import audit_outcome_integrity, has_integrity_signal
from eval_qa.checks.pairwise import audit_pairwise, has_pairwise_signal
from eval_qa.checks.task_spec import audit_task_spec, has_spec_signal
from eval_qa.checks.transcripts import has_transcript_signal
from eval_qa.config import AuditConfig, Thresholds
from eval_qa.profiles import coverage
from eval_qa.schema import (
    AuditReport,
    DatasetBundle,
    EvidenceKind,
    Finding,
    RunBundle,
    SandboxSpec,
    ScorerSpec,
    Severity,
    TaskCheck,
    Waiver,
)


def apply_waivers(findings: list[Finding], waivers: list[Waiver]) -> list[Finding]:
    """Downgrade explicitly waived findings to logged DISCLOSUREs (never silently dropped)."""
    out: list[Finding] = []
    for f in findings:
        matched = next((w for w in waivers if w.matches(f)), None)
        if matched is not None and f.severity != Severity.DISCLOSURE:
            out.append(
                replace(
                    f,
                    severity=Severity.DISCLOSURE,
                    waived_by=matched.owner or "waiver",
                    waiver_reason=matched.reason,
                )
            )
        else:
            out.append(f)
    return out


def _primary_runs(runs: RunBundle | None) -> RunBundle | None:
    if runs is None or all(tr.condition == "full" for tr in runs.trials):
        return runs
    return replace(runs, trials=[tr for tr in runs.trials if tr.condition == "full"])


def _plan_pillars(
    dataset: DatasetBundle | None,
    scorers: list[ScorerSpec] | None,
    runs: RunBundle | None,
    sandbox: SandboxSpec | None,
    tasks: list[TaskCheck] | None,
    th: Thresholds,
) -> dict[str, tuple[str | None, Callable[[], list[Finding]]]]:
    """Map each pillar to (skip_reason or None, thunk). A pillar runs only when its inputs exist.
    Only construct_validity sees ablated/transformed trials; every other pillar audits the eval
    as specified (condition == "full")."""
    all_runs = runs
    runs = _primary_runs(runs)
    has_runs = runs is not None and bool(runs.trials)
    no_comparisons = (
        None
        if has_pairwise_signal(runs)
        else "no pairwise comparisons supplied (comparisons_jsonl)"
    )
    no_runs = None if has_runs else "no run trials supplied (trials_jsonl / RunBundle)"
    return {
        "data_hygiene": (
            None if dataset is not None and dataset.items else "no dataset items supplied",
            lambda: audit_data_hygiene(dataset, th),
        ),
        "scorer_fuzz": (
            None if scorers else "no scorer or verifier supplied",
            lambda: audit_scorer_and_verifier(scorers or []),
        ),
        "task_validity": (
            None if tasks else "no task checks supplied (reference solutions + grader)",
            lambda: audit_task_validity(tasks, th),
        ),
        "task_spec": (
            None
            if has_spec_signal(dataset, runs)
            else "no test sources on items (test_files / test_source) or per-test results",
            lambda: audit_task_spec(dataset, runs, th),
        ),
        "item_analysis": (
            None
            if has_item_signal(dataset, runs)
            else "needs gold labels and runs from at least 3 models",
            lambda: audit_item_analysis(dataset, runs, th),
        ),
        "shortcuts": (
            None
            if dataset is not None and (dataset.items or dataset.declared_baselines)
            else "no dataset items or declared baselines supplied",
            lambda: audit_shortcuts_and_selection(dataset, th),
        ),
        "splits_leakage": (
            None
            if (dataset is not None and dataset.items) or sandbox is not None
            else "no dataset items or sandbox spec supplied",
            lambda: audit_splits_and_leakage(dataset, sandbox, th),
        ),
        "harness_integrity": (
            None if has_harness_signal(sandbox) else "no Harbor task directories supplied",
            lambda: audit_harness_integrity(sandbox),
        ),
        "cohorts_ceilings": (no_runs, lambda: audit_cohorts_and_ceilings(runs, th)),
        "fairness_gaming": (no_runs, lambda: audit_fairness_and_gaming(runs, th)),
        "stats_provenance": (no_runs, lambda: audit_stats_and_provenance(runs, th)),
        "transcripts": (
            no_runs
            or (
                None
                if has_transcript_signal(runs)
                else "trials carry no transcript, error, stop_reason, or success fields"
            ),
            lambda: audit_transcripts(runs, th),
        ),
        "contamination": (
            no_runs
            or (
                None
                if has_contamination_signal(runs)
                else "no canary_guid or model_cutoffs supplied"
            ),
            lambda: audit_contamination(runs, th),
        ),
        "pairwise": (no_comparisons, lambda: audit_pairwise(runs, th)),
        "construct_validity": (
            None
            if has_validity_signal(all_runs)
            else "no [options.validity] spec with trials under ablated/transformed conditions",
            lambda: audit_construct_validity(all_runs, th),
        ),
        "outcome_integrity": (
            no_runs
            or (
                None
                if has_integrity_signal(runs)
                else "no [options.integrity] spec or trial evidence (actions, files_read, "
                "files_changed, regraded_score)"
            ),
            lambda: audit_outcome_integrity(runs, th),
        ),
    }


def _gate_findings(
    checks_run: list[str], skipped: dict[str, str], required: tuple[str, ...]
) -> list[Finding]:
    findings: list[Finding] = []
    if not checks_run:
        findings.append(
            Finding(
                rule_id="QA-GATE-001",
                pillar="gate",
                severity=Severity.BLOCKER,
                evidence_kind=EvidenceKind.PROOF,
                title="No QA checks executed",
                summary=(
                    "Every selected pillar was skipped because its inputs were missing, so a PASS "
                    f"would be vacuous. Skipped: {skipped}."
                ),
                remediation="Point the adapter at the benchmark's items, scorer, tasks, and/or run trials.",
                witness={"skipped": skipped},
            )
        )
    for pillar in required:
        if pillar in skipped:
            findings.append(
                Finding(
                    rule_id="QA-GATE-002",
                    pillar="gate",
                    severity=Severity.BLOCKER,
                    evidence_kind=EvidenceKind.PROOF,
                    title=f"Required pillar {pillar!r} did not run",
                    summary=f"{pillar!r} is listed in required_pillars but was skipped: {skipped[pillar]}.",
                    remediation=f"Supply the inputs {pillar!r} needs, or remove it from required_pillars.",
                    scope=pillar,
                    witness={"reason": skipped[pillar]},
                )
            )
    return findings


def run_audit(
    target: str = "benchmark",
    *,
    dataset: DatasetBundle | None = None,
    scorers: list[ScorerSpec] | None = None,
    runs: RunBundle | None = None,
    sandbox: SandboxSpec | None = None,
    tasks: list[TaskCheck] | None = None,
    config: AuditConfig | None = None,
) -> AuditReport:
    cfg = config or AuditConfig(target=target)
    th = cfg.thresholds if config else Thresholds()
    selected = set(cfg.pillars)
    findings: list[Finding] = []
    checks_run: list[str] = []
    skipped: dict[str, str] = {}

    plan = _plan_pillars(dataset, scorers, runs, sandbox, tasks, th)
    for pillar, (skip_reason, run_pillar) in plan.items():
        if pillar not in selected:
            continue
        if skip_reason is not None:
            skipped[pillar] = skip_reason
            continue
        checks_run.append(pillar)
        findings.extend(run_pillar())
    for pillar in sorted(selected - set(plan)):
        skipped[pillar] = "no inputs supplied for this pillar"

    findings.extend(_gate_findings(checks_run, skipped, cfg.required_pillars))
    eval_coverage = coverage(cfg.eval_type, checks_run, skipped) if cfg.eval_type else None
    findings = apply_waivers(findings, cfg.waivers)
    has_blocker = any(f.severity == Severity.BLOCKER for f in findings)
    has_warning = any(f.severity == Severity.WARNING for f in findings)
    passed = not has_blocker and not (cfg.fail_on_warning and has_warning)

    return AuditReport(
        target=cfg.target or target,
        passed=passed,
        findings=findings,
        checks_run=checks_run,
        metadata={
            "adapter": cfg.adapter,
            "fail_on_warning": cfg.fail_on_warning,
            "waivers_configured": len(cfg.waivers),
            "skipped_pillars": skipped,
            "required_pillars": list(cfg.required_pillars),
            "eval_type": cfg.eval_type,
            "coverage": eval_coverage,
        },
    )
