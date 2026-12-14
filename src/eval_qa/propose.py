"""Remediation planner and optional LLM fix proposer from deterministic QA JSON reports."""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Any

PRIORITY = {"BLOCKER": 0, "WARNING": 1, "DISCLOSURE": 2}


def build_plan(report_dict: dict[str, Any]) -> str:
    """Build a deterministic, prioritized remediation plan from an eval-qa JSON report."""
    findings = sorted(
        report_dict.get("findings", []),
        key=lambda f: (PRIORITY.get(f.get("severity", "DISCLOSURE"), 9), f.get("rule_id", "")),
    )
    target = report_dict.get("target", "benchmark")
    blockers = [f for f in findings if f.get("severity") == "BLOCKER"]
    warnings = [f for f in findings if f.get("severity") == "WARNING"]

    lines = [
        f"# Remediation Plan: {target}",
        "",
        f"Blockers to fix before release: **{len(blockers)}** | Warnings to review: **{len(warnings)}**",
        "",
    ]
    if not blockers and not warnings:
        lines.append("All QA gates passed with zero blockers or warnings.")
        return "\n".join(lines) + "\n"

    for idx, f in enumerate(blockers + warnings, 1):
        lines.append(f"## {idx}. [{f['severity']}] `{f['rule_id']}` ({f['pillar']}) — {f['title']}")
        lines.append(f"- **Scope:** `{f.get('scope', '*')}`")
        lines.append(f"- **Root issue:** {f['summary']}")
        lines.append(f"- **Action:** {f['remediation']}")
        if f.get("metrics"):
            lines.append(f"- **Observed evidence:** `{json.dumps(f['metrics'], sort_keys=True)}`")
        if f.get("witness"):
            lines.append(f"- **Witness:** `{json.dumps(f['witness'], sort_keys=True)[:400]}`")
        lines.append(
            "- **Verification:** Re-run `eval-qa check` after applying the fix and confirm "
            f"`{f['rule_id']}` clears on `{f.get('scope', '*')}`."
        )
        lines.append("")
    return "\n".join(lines) + "\n"


def propose_with_llm(
    report_dict: dict[str, Any],
    *,
    model: str,
    api_url: str = "https://openrouter.ai/api/v1/chat/completions",
    api_key_env: str = "OPENROUTER_API_KEY",
    timeout: int = 120,
) -> str:
    """Optional LLM fix-proposer: converts deterministic QA findings into concrete code/config patches.

    Never invoked automatically in CI; only runs when explicitly requested via `eval-qa propose --llm`.
    """
    key = os.environ.get(api_key_env)
    if not key:
        raise RuntimeError(f"Environment variable {api_key_env} is required for --llm mode")
    plan = build_plan(report_dict)
    prompt = (
        "You are an evaluation-integrity engineer reviewing a deterministic eval-qa audit report. "
        "Propose minimal, concrete code and config changes to fix every BLOCKER and WARNING without "
        "introducing false positives or breaking frozen benchmark reproducibility.\n\n" + plan
    )
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        api_url,
        data=body,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return str(data["choices"][0]["message"]["content"])
