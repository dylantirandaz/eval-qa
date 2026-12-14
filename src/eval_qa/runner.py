"""Top-level audit orchestrator: runs selected pillars, applies signed waivers, and computes gate result."""

from __future__ import annotations

from dataclasses import replace

from eval_qa.checks import (
    audit_cohorts_and_ceilings,
    audit_fairness_and_gaming,
    audit_scorer_and_verifier,
    audit_shortcuts_and_selection,
    audit_splits_and_leakage,
    audit_stats_and_provenance,
)
from eval_qa.config import AuditConfig, Thresholds
from eval_qa.schema import (
    AuditReport,
    DatasetBundle,
    Finding,
    RunBundle,
    SandboxSpec,
    ScorerSpec,
    Severity,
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


def run_audit(
    target: str = "benchmark",
    *,
    dataset: DatasetBundle | None = None,
    scorers: list[ScorerSpec] | None = None,
    runs: RunBundle | None = None,
    sandbox: SandboxSpec | None = None,
    config: AuditConfig | None = None,
) -> AuditReport:
    cfg = config or AuditConfig(target=target)
    th = cfg.thresholds if config else Thresholds()
    selected = set(cfg.pillars)
    findings: list[Finding] = []
    checks_run: list[str] = []

    if "scorer_fuzz" in selected and scorers:
        checks_run.append("scorer_fuzz")
        findings.extend(audit_scorer_and_verifier(scorers))
    if "shortcuts" in selected and dataset is not None:
        checks_run.append("shortcuts")
        findings.extend(audit_shortcuts_and_selection(dataset, th))
    if "splits_leakage" in selected and (dataset is not None or sandbox is not None):
        checks_run.append("splits_leakage")
        findings.extend(audit_splits_and_leakage(dataset, sandbox, th))
    if "cohorts_ceilings" in selected and runs is not None:
        checks_run.append("cohorts_ceilings")
        findings.extend(audit_cohorts_and_ceilings(runs, th))
    if "fairness_gaming" in selected and runs is not None:
        checks_run.append("fairness_gaming")
        findings.extend(audit_fairness_and_gaming(runs, th))
    if "stats_provenance" in selected and runs is not None:
        checks_run.append("stats_provenance")
        findings.extend(audit_stats_and_provenance(runs, th))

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
        },
    )
