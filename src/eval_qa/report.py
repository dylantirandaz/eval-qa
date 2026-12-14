"""Report renderers: JSON, plain Markdown, and SARIF 2.1.0 (for GitHub Code Scanning)."""

from __future__ import annotations

import json
from typing import Any

from eval_qa import __version__
from eval_qa.schema import AuditReport, Severity


def to_json(report: AuditReport) -> str:
    return json.dumps(report.to_dict(), indent=2, sort_keys=True, default=str) + "\n"


def _coverage_lines(report: AuditReport) -> list[str]:
    rows = report.metadata.get("coverage")
    if not rows:
        return []
    checked = sum(r["checked"] for r in rows)
    lines = [
        f"## Coverage for eval type `{report.metadata.get('eval_type')}` ({checked}/{len(rows)})",
        "",
        "| Error class | Checked | By / needs |",
        "|---|---|---|",
    ]
    for r in rows:
        detail = ", ".join(r["pillars"]) if r["checked"] else f"needs {r['needs']}"
        lines.append(f"| {r['error_class']} | {'yes' if r['checked'] else '**no**'} | {detail} |")
    return [*lines, ""]


def to_markdown(report: AuditReport) -> str:
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"# Eval QA Report: {report.target} ({status})",
        "",
        f"- **Blockers:** {len(report.blockers)}",
        f"- **Warnings:** {len(report.warnings)}",
        f"- **Disclosures / Waivers:** {len(report.disclosures)}",
        f"- **Checks run:** {', '.join(report.checks_run) or 'none'}",
    ]
    skipped = report.metadata.get("skipped_pillars") or {}
    for pillar, reason in sorted(skipped.items()):
        lines.append(f"- **Skipped `{pillar}`:** {reason}")
    lines.append("")
    lines.extend(_coverage_lines(report))
    if not report.findings:
        lines.append("No issues found.")
        return "\n".join(lines) + "\n"

    for severity in (Severity.BLOCKER, Severity.WARNING, Severity.DISCLOSURE):
        group = [f for f in report.findings if f.severity == severity]
        if not group:
            continue
        lines.append(f"## {severity.value} ({len(group)})")
        lines.append("")
        for f in group:
            waive_note = f" *(waived: {f.waiver_reason})*" if f.waiver_reason else ""
            lines.append(
                f"### `{f.rule_id}` [{f.pillar} / {f.evidence_kind.value}] {f.title}{waive_note}"
            )
            lines.append(f"- **Scope:** `{f.scope}`")
            lines.append(f"- **Finding:** {f.summary}")
            if f.metrics:
                metric_str = ", ".join(f"`{k}={v}`" for k, v in sorted(f.metrics.items()))
                lines.append(f"- **Evidence:** {metric_str}")
            lines.append(f"- **Fix:** {f.remediation}")
            lines.append("")
    return "\n".join(lines) + "\n"


def to_sarif(report: AuditReport) -> str:
    """Render findings as SARIF 2.1.0 for native GitHub Actions PR annotations."""
    level_map = {
        Severity.BLOCKER: "error",
        Severity.WARNING: "warning",
        Severity.DISCLOSURE: "note",
    }
    rules: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []
    for f in report.findings:
        if f.rule_id not in rules:
            rules[f.rule_id] = {
                "id": f.rule_id,
                "name": f.title,
                "shortDescription": {"text": f.title},
                "help": {"text": f.remediation},
                "properties": {"pillar": f.pillar, "evidenceKind": f.evidence_kind.value},
            }
        results.append(
            {
                "ruleId": f.rule_id,
                "level": level_map[f.severity],
                "message": {"text": f"{f.summary} Suggested fix: {f.remediation}"},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {
                                "uri": f.scope if f.scope != "*" else "evalqa.toml"
                            }
                        }
                    }
                ],
                "properties": {"metrics": f.metrics, "waiver_reason": f.waiver_reason},
            }
        )
    sarif = {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "eval-qa",
                        "version": __version__,
                        "rules": list(rules.values()),
                    }
                },
                "results": results,
            }
        ],
    }
    return json.dumps(sarif, indent=2, default=str) + "\n"
