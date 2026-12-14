"""Coverage Scorecard and zero-leakage self-attestation receipts.

Allows benchmark owners to audit private test sets locally and publish a strictly sanitized,
tamper-evident `attestation.json` receipt without ever exposing prompts, labels, raw outputs,
entity identifiers, transcripts, or local filesystem paths.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import subprocess
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from eval_qa import __version__
from eval_qa.config import PILLARS
from eval_qa.schema import AuditReport, Severity

ATTESTATION_SCHEMA_VERSION = "1"
_HASH_CHUNK_BYTES = 65_536


def _canonical_sha256(payload: dict[str, Any]) -> str:
    raw = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _git_provenance(repo_dir: Path | None) -> dict[str, Any]:
    """Read git HEAD commit and dirty state safely; returns None fields outside a git repo."""
    if repo_dir is None or not repo_dir.exists():
        return {"commit": None, "dirty": None}
    target = repo_dir if repo_dir.is_dir() else repo_dir.parent
    try:
        head = subprocess.run(
            ["git", "-C", str(target), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if head.returncode != 0:
            return {"commit": None, "dirty": None}
        commit = head.stdout.strip() or None
        status = subprocess.run(
            ["git", "-C", str(target), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


def _hash_artifacts(artifact_paths: Sequence[Path], repo_dir: Path | None = None) -> dict[str, str]:
    """Compute SHA-256 digests keyed by repo-relative POSIX path or basename (never absolute paths)."""
    base = repo_dir.resolve() if repo_dir is not None and repo_dir.exists() else None
    if base is not None and base.is_file():
        base = base.parent

    seen_resolved: set[Path] = set()
    digests: dict[str, str] = {}
    for raw_path in artifact_paths:
        try:
            resolved = Path(raw_path).resolve()
            if not resolved.is_file() or resolved in seen_resolved:
                continue
            seen_resolved.add(resolved)
            digest = _file_sha256(resolved)
        except OSError:
            continue

        key: str
        if base is not None:
            try:
                key = resolved.relative_to(base).as_posix()
            except ValueError:
                key = resolved.name
        else:
            key = resolved.name

        if key in digests and digests[key] != digest:
            key = f"{key}#{digest[:8]}"
        digests[key] = digest

    return dict(sorted(digests.items()))


def build_coverage(report: AuditReport) -> dict[str, Any]:
    """Build an explicit PASS / FAIL / UNVERIFIED scorecard over all 9 QA pillars."""
    executed = set(report.checks_run)
    skipped: dict[str, str] = dict(report.metadata.get("skipped_pillars") or {})
    fail_on_warning = bool(report.metadata.get("fail_on_warning", False))

    pillars_out: dict[str, dict[str, Any]] = {}
    ordered_pillars = list(PILLARS) + [p for p in report.checks_run if p not in PILLARS]

    passed_count = 0
    failed_count = 0
    unverified_count = 0

    for pillar in ordered_pillars:
        if pillar in executed:
            p_findings = [f for f in report.findings if f.pillar == pillar]
            blockers = sum(1 for f in p_findings if f.severity == Severity.BLOCKER)
            warnings = sum(1 for f in p_findings if f.severity == Severity.WARNING)
            disclosures = sum(1 for f in p_findings if f.severity == Severity.DISCLOSURE)
            failed = blockers > 0 or (fail_on_warning and warnings > 0)
            status = "FAIL" if failed else "PASS"
            if failed:
                failed_count += 1
            else:
                passed_count += 1
            pillars_out[pillar] = {
                "status": status,
                "blockers": blockers,
                "warnings": warnings,
                "disclosures": disclosures,
                "reason": None,
            }
        else:
            unverified_count += 1
            pillars_out[pillar] = {
                "status": "UNVERIFIED",
                "blockers": 0,
                "warnings": 0,
                "disclosures": 0,
                "reason": skipped.get(pillar, "not selected in audit configuration"),
            }

    return {
        "total_pillars": len(pillars_out),
        "verified_pillars": passed_count + failed_count,
        "passed_pillars": passed_count,
        "failed_pillars": failed_count,
        "unverified_pillars": unverified_count,
        "pillars": pillars_out,
    }


def build_attestation(
    report: AuditReport,
    *,
    repo_dir: Path | None = None,
    artifact_paths: Sequence[Path] = (),
    timestamp_utc: str | None = None,
) -> dict[str, Any]:
    """Build a strictly sanitized, tamper-evident attestation receipt.

    By construction, the receipt omits Finding.witness, Finding.summary, Finding.title,
    Finding.scope, Finding.metrics, Finding.remediation, Finding.waived_by, and all absolute
    local filesystem paths so private test items, entity IDs, prompts, labels, and transcripts
    cannot leak into the receipt.
    """
    coverage = build_coverage(report)
    sanitized_findings = [
        {
            "rule_id": f.rule_id,
            "pillar": f.pillar,
            "severity": f.severity.value,
            "evidence_kind": f.evidence_kind.value,
            "waived": f.waived_by is not None,
            "waiver_reason": f.waiver_reason,
        }
        for f in report.findings
    ]
    ts = timestamp_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    payload: dict[str, Any] = {
        "schema_version": ATTESTATION_SCHEMA_VERSION,
        "tool": {
            "name": "eval-qa",
            "version": __version__,
        },
        "timestamp_utc": ts,
        "target": report.target,
        "adapter": str(report.metadata.get("adapter", "generic")),
        "passed": bool(report.passed),
        "fail_on_warning": bool(report.metadata.get("fail_on_warning", False)),
        "git": _git_provenance(repo_dir),
        "artifact_sha256": _hash_artifacts(artifact_paths, repo_dir=repo_dir),
        "summary": {
            "blockers": len(report.blockers),
            "warnings": len(report.warnings),
            "disclosures": len(report.disclosures),
            "gate_blockers": sum(
                1 for f in report.findings if f.pillar == "gate" and f.severity == Severity.BLOCKER
            ),
        },
        "coverage": coverage,
        "findings": sanitized_findings,
    }
    payload["receipt_sha256"] = _canonical_sha256(payload)
    return payload


def verify_attestation(
    receipt: dict[str, Any],
    *,
    required_pillars: Sequence[str] = (),
    expected_commit: str | None = None,
    allow_dirty: bool = False,
    min_verified_pillars: int = 1,
    expected_artifacts: dict[str, str] | None = None,
    fail_on_warning: bool = False,
) -> list[str]:
    """Validate an attestation receipt against integrity and coverage policies.

    Returns an empty list if valid; otherwise returns human-readable failure messages.
    """
    problems: list[str] = []
    if not isinstance(receipt, dict):
        return ["attestation receipt must be a JSON object"]

    if receipt.get("schema_version") != ATTESTATION_SCHEMA_VERSION:
        problems.append(
            f"unsupported schema_version {receipt.get('schema_version')!r} "
            f"(expected {ATTESTATION_SCHEMA_VERSION!r})"
        )

    claimed_digest = receipt.get("receipt_sha256")
    if not isinstance(claimed_digest, str) or len(claimed_digest) != 64:
        problems.append("missing or malformed receipt_sha256")
    else:
        body = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
        try:
            actual_digest = _canonical_sha256(body)
        except (TypeError, ValueError) as exc:
            problems.append(f"receipt body is not canonical JSON: {exc}")
        else:
            if not hmac.compare_digest(actual_digest, claimed_digest.lower()):
                problems.append(
                    f"receipt_sha256 mismatch: receipt appears modified "
                    f"(expected {actual_digest[:12]}..., found {claimed_digest[:12]}...)"
                )

    if receipt.get("passed") is not True:
        problems.append("attestation records passed=false")

    summary = receipt.get("summary")
    findings = receipt.get("findings")
    if not isinstance(findings, list):
        problems.append("missing findings list")
    if not isinstance(summary, dict):
        problems.append("missing summary section")
    else:
        blockers = summary.get("blockers")
        if not isinstance(blockers, int) or isinstance(blockers, bool):
            problems.append("summary.blockers must be an integer")
        elif blockers != 0:
            problems.append(f"attestation has {blockers} blocker finding(s)")
        warnings = summary.get("warnings", 0)
        if not isinstance(warnings, int) or isinstance(warnings, bool):
            problems.append("summary.warnings must be an integer")
        elif fail_on_warning and warnings > 0:
            problems.append(f"attestation has {warnings} warning(s)")
        if (
            isinstance(findings, list)
            and isinstance(blockers, int)
            and not isinstance(blockers, bool)
        ):
            listed_blockers = sum(
                1 for f in findings if isinstance(f, dict) and f.get("severity") == "BLOCKER"
            )
            if listed_blockers != blockers:
                problems.append(
                    f"inconsistent blocker counts (summary={blockers}, findings={listed_blockers})"
                )

    git_info = receipt.get("git")
    if isinstance(git_info, dict):
        if not allow_dirty and git_info.get("dirty") is True:
            problems.append("git working tree was dirty when attestation was generated")
        if expected_commit:
            actual_commit = git_info.get("commit")
            if not isinstance(actual_commit, str) or not actual_commit:
                problems.append(
                    f"expected git commit {expected_commit!r}, but receipt has no git commit"
                )
            elif len(expected_commit) < 7:
                if actual_commit.lower() != expected_commit.lower():
                    problems.append(
                        f"git commit mismatch (expected {expected_commit!r}, got {actual_commit!r})"
                    )
            elif not actual_commit.lower().startswith(expected_commit.lower()):
                problems.append(
                    f"git commit mismatch (expected {expected_commit!r}, got {actual_commit!r})"
                )
    elif expected_commit:
        problems.append(f"expected git commit {expected_commit!r}, but receipt has no git section")

    coverage = receipt.get("coverage")
    pillars_map = coverage.get("pillars") if isinstance(coverage, dict) else None
    if not isinstance(pillars_map, dict):
        problems.append("missing coverage.pillars section")
    else:
        verified_actual = sum(
            1
            for entry in pillars_map.values()
            if isinstance(entry, dict) and entry.get("status") in ("PASS", "FAIL")
        )
        if verified_actual < min_verified_pillars:
            problems.append(
                f"only {verified_actual} pillar(s) verified (minimum required: {min_verified_pillars})"
            )
        failed_pillars = sorted(
            name
            for name, entry in pillars_map.items()
            if isinstance(entry, dict) and entry.get("status") == "FAIL"
        )
        if failed_pillars:
            problems.append(f"failed pillar(s) recorded in coverage: {', '.join(failed_pillars)}")
        for pillar in required_pillars:
            entry = pillars_map.get(pillar)
            if not isinstance(entry, dict):
                problems.append(f"required pillar {pillar!r} is missing from scorecard")
            elif entry.get("status") == "UNVERIFIED":
                reason = entry.get("reason") or "missing inputs"
                problems.append(f"required pillar {pillar!r} is UNVERIFIED ({reason})")
            elif entry.get("status") != "PASS":
                problems.append(
                    f"required pillar {pillar!r} has status {entry.get('status')!r} (expected PASS)"
                )

    if expected_artifacts:
        recorded = receipt.get("artifact_sha256")
        if not isinstance(recorded, dict):
            problems.append("missing artifact_sha256 section")
        else:
            for name, exp_hash in sorted(expected_artifacts.items()):
                got = recorded.get(name)
                if not isinstance(got, str) or got.lower() != exp_hash.lower():
                    problems.append(
                        f"artifact SHA-256 mismatch for {name!r} "
                        f"(expected {exp_hash[:12]}..., got {str(got)[:12]}...)"
                    )

    return problems


def render_scorecard_markdown(receipt: dict[str, Any]) -> str:
    """Render a Coverage Scorecard and receipt metadata as plain GitHub-flavored Markdown."""
    status = "PASS" if receipt.get("passed") else "FAIL"
    cov = receipt.get("coverage") or {}
    summary = receipt.get("summary") or {}
    git_info = receipt.get("git") or {}
    tool = receipt.get("tool") or {}

    commit = git_info.get("commit") or "unknown"
    dirty_label = (
        "dirty"
        if git_info.get("dirty") is True
        else ("clean" if git_info.get("dirty") is False else "unknown")
    )

    lines = [
        f"# Eval QA Coverage Scorecard: {receipt.get('target', 'benchmark')} ({status})",
        "",
        f"- **Tool:** `{tool.get('name', 'eval-qa')} {tool.get('version', 'unknown')}`",
        f"- **Timestamp (UTC):** `{receipt.get('timestamp_utc', 'unknown')}`",
        f"- **Git:** `{commit}` ({dirty_label})",
        (
            f"- **Pillar coverage:** {cov.get('verified_pillars', 0)} / {cov.get('total_pillars', 0)} "
            f"verified ({cov.get('passed_pillars', 0)} PASS, {cov.get('failed_pillars', 0)} FAIL, "
            f"{cov.get('unverified_pillars', 0)} UNVERIFIED)"
        ),
        (
            f"- **Findings:** {summary.get('blockers', 0)} blockers, "
            f"{summary.get('warnings', 0)} warnings, {summary.get('disclosures', 0)} disclosures"
        ),
        f"- **Receipt SHA-256:** `{receipt.get('receipt_sha256', '')}`",
        "",
        "| Pillar | Status | Blockers | Warnings | Disclosures | Notes |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]

    pillars_map = cov.get("pillars") or {}
    for pillar, entry in pillars_map.items():
        p_status = entry.get("status", "UNVERIFIED")
        reason = str(entry.get("reason") or "").replace("|", "\\|")
        lines.append(
            f"| `{pillar}` | **{p_status}** | {entry.get('blockers', 0)} | "
            f"{entry.get('warnings', 0)} | {entry.get('disclosures', 0)} | {reason} |"
        )

    artifacts = receipt.get("artifact_sha256") or {}
    if artifacts:
        lines.extend(["", "## Audited Artifacts (SHA-256)", ""])
        for name, digest in sorted(artifacts.items()):
            lines.append(f"- `{name}`: `{digest}`")

    findings = receipt.get("findings") or []
    if findings:
        lines.extend(
            [
                "",
                "## Sanitized Findings",
                "",
                "| Rule | Pillar | Severity | Evidence | Waived | Waiver Reason |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for f in findings:
            waived = "yes" if f.get("waived") else "no"
            w_reason = str(f.get("waiver_reason") or "").replace("|", "\\|")
            lines.append(
                f"| `{f.get('rule_id')}` | `{f.get('pillar')}` | {f.get('severity')} | "
                f"{f.get('evidence_kind')} | {waived} | {w_reason} |"
            )

    lines.append("")
    return "\n".join(lines)
