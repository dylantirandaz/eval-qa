"""Pillar 3: Relational split disjointness, data/blinding leakage, and sandbox hygiene (0%-FP proofs)."""

from __future__ import annotations

import re
import tomllib
from collections import Counter, defaultdict

from eval_qa.config import Thresholds
from eval_qa.harbor_tasks import find_task_dirs
from eval_qa.schema import DatasetBundle, EvidenceKind, Finding, SandboxSpec, Severity

# High-precision API key prefixes (avoids base64 false positives).
SECRET_PATTERNS = (
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("openai_key", re.compile(r"\bsk-(?:proj|live|test)-[A-Za-z0-9_-]{20,}\b")),
    ("openrouter_key", re.compile(r"\bsk-or-v1-[A-Fa-f0-9]{32,}\b")),
    ("github_pat", re.compile(r"\bgh[po]_[A-Za-z0-9]{30,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
)


def audit_splits_and_leakage(
    dataset: DatasetBundle | None,
    sandbox: SandboxSpec | None,
    thresholds: Thresholds,
) -> list[Finding]:
    findings: list[Finding] = []

    if dataset is not None and dataset.items:
        # 1. Duplicate item IDs and duplicate prompts within a task
        id_counts = Counter(it.item_id for it in dataset.items)
        dups = sorted(i for i, c in id_counts.items() if c > 1)
        if dups:
            findings.append(
                Finding(
                    rule_id="QA-SPLIT-003",
                    pillar="splits_leakage",
                    severity=Severity.BLOCKER,
                    evidence_kind=EvidenceKind.PROOF,
                    title="Duplicate item IDs in dataset",
                    summary=f"Found {len(dups)} duplicate item_id(s), e.g. {dups[:5]}.",
                    remediation="Ensure every benchmark item has a globally unique item_id.",
                    scope=dataset.name,
                    metrics={"duplicate_ids": len(dups)},
                    witness={"sample": dups[:10]},
                )
            )

        # 2. Multi-axis entity overlap across train / dev / test
        entities_by_type_split: dict[str, dict[str, set[str]]] = defaultdict(
            lambda: defaultdict(set)
        )
        all_entity_slots: dict[str, list[str]] = defaultdict(list)
        for it in dataset.items:
            for etype, eids in it.entities.items():
                for eid in eids:
                    entities_by_type_split[etype][it.split].add(eid)
                    all_entity_slots[etype].append(eid)

        for etype, by_split in sorted(entities_by_type_split.items()):
            splits = sorted(by_split)
            for i, s1 in enumerate(splits):
                for s2 in splits[i + 1 :]:
                    overlap = sorted(by_split[s1] & by_split[s2])
                    if overlap:
                        findings.append(
                            Finding(
                                rule_id="QA-SPLIT-001",
                                pillar="splits_leakage",
                                severity=Severity.BLOCKER,
                                evidence_kind=EvidenceKind.PROOF,
                                title=f"Entity overlap between {s1} and {s2} splits ({etype})",
                                summary=(
                                    f"{len(overlap)} {etype} identifier(s) appear in both {s1!r} and "
                                    f"{s2!r} splits (e.g. {overlap[:5]})."
                                ),
                                remediation=(
                                    f"Partition on {etype} groups before sampling items so zero {etype} "
                                    "entities cross split boundaries."
                                ),
                                scope=f"{dataset.name}:{etype}",
                                metrics={
                                    "entity_type": etype,
                                    "split_a": s1,
                                    "split_b": s2,
                                    "overlap_count": len(overlap),
                                },
                                witness={"sample_overlap": overlap[:10]},
                            )
                        )

        # 3. Cross-task entity pseudo-replication ratio
        for etype, slots in sorted(all_entity_slots.items()):
            if len(slots) < 20:
                continue
            ratio = len(set(slots)) / len(slots)
            tasks_using = {it.task for it in dataset.items if etype in it.entities}
            if len(tasks_using) >= 2 and ratio < thresholds.pseudorep_min_unique_ratio:
                findings.append(
                    Finding(
                        rule_id="QA-SPLIT-003",
                        pillar="splits_leakage",
                        severity=Severity.WARNING,
                        evidence_kind=EvidenceKind.PROOF,
                        title=f"Cross-task entity pseudo-replication ({etype})",
                        summary=(
                            f"Only {len(set(slots))} unique {etype} entities appear across {len(slots)} "
                            f"slots ({100 * ratio:.1f}% unique) spanning {len(tasks_using)} tasks. "
                            "Item-level averages and i.i.d. CIs will overcount repeated entities."
                        ),
                        remediation=(
                            "Deduplicate entities across tasks or report cluster-aware CIs and equal-dataset weighting."
                        ),
                        scope=f"{dataset.name}:{etype}",
                        metrics={
                            "unique": len(set(slots)),
                            "slots": len(slots),
                            "unique_ratio": round(ratio, 4),
                        },
                    )
                )

        # 4. Cross-split similarity threshold check (e.g. Tanimoto, target Jaccard, sequence identity)
        sim_violations = [
            (et, a, b, sim, thr)
            for (et, a, b, sim, thr) in dataset.cross_split_similarities
            if sim >= thr
        ]
        if sim_violations:
            worst = max(sim_violations, key=lambda x: x[3])
            findings.append(
                Finding(
                    rule_id="QA-SPLIT-002",
                    pillar="splits_leakage",
                    severity=Severity.BLOCKER,
                    evidence_kind=EvidenceKind.PROOF,
                    title=f"Cross-split similarity leakage ({worst[0]})",
                    summary=(
                        f"{len(sim_violations)} cross-split pair(s) exceed similarity threshold "
                        f"{worst[4]} (max={worst[3]:.4f} between {worst[1]!r} and {worst[2]!r})."
                    ),
                    remediation="Cluster entities into connected components above the similarity cutoff before splitting.",
                    scope=f"{dataset.name}:{worst[0]}",
                    metrics={
                        "violations": len(sim_violations),
                        "max_similarity": round(worst[3], 4),
                    },
                    witness={"worst_pair": list(worst)},
                )
            )

        # 5. Forbidden keys in visible metadata
        if dataset.forbidden_visible_keys:
            leaked_items = []
            for it in dataset.items:
                bad = sorted(set(it.visible_metadata) & dataset.forbidden_visible_keys)
                if bad:
                    leaked_items.append((it.item_id, bad))
            if leaked_items:
                findings.append(
                    Finding(
                        rule_id="QA-LEAK-001",
                        pillar="splits_leakage",
                        severity=Severity.BLOCKER,
                        evidence_kind=EvidenceKind.PROOF,
                        title="Forbidden private/outcome fields found in agent-visible metadata",
                        summary=(
                            f"{len(leaked_items)} item(s) expose forbidden keys in visible_metadata "
                            f"(e.g. {leaked_items[0]})."
                        ),
                        remediation="Strip all label, outcome, and derived statistical fields before writing public item files.",
                        scope=dataset.name,
                        metrics={"leaked_items": len(leaked_items)},
                        witness={"sample": leaked_items[:5]},
                    )
                )

        # 6. Cross-platform LF line-ending determinism check
        crlf_files = []
        for path in dataset.canonical_files:
            if path.is_file() and b"\r\n" in path.read_bytes():
                crlf_files.append(str(path))
        if crlf_files:
            findings.append(
                Finding(
                    rule_id="QA-PROV-002",
                    pillar="splits_leakage",
                    severity=Severity.BLOCKER,
                    evidence_kind=EvidenceKind.PROOF,
                    title="CRLF line endings in canonical hashed dataset file(s)",
                    summary=(
                        f"{len(crlf_files)} canonical file(s) contain Windows CRLF line endings, "
                        "breaking SHA-256 reproducibility across Linux/macOS/Windows."
                    ),
                    remediation="Write canonical JSONL/CSV files with encoding='utf-8' and newline='\\n'.",
                    scope=dataset.name,
                    witness={"files": crlf_files[:10]},
                )
            )

    if sandbox is not None:
        # 7. Public directory symlink and forbidden filename checks
        for pub in sandbox.public_dirs:
            if not pub.is_dir():
                continue
            symlinks = [str(p) for p in pub.rglob("*") if p.is_symlink()]
            if symlinks:
                findings.append(
                    Finding(
                        rule_id="QA-LEAK-001",
                        pillar="splits_leakage",
                        severity=Severity.BLOCKER,
                        evidence_kind=EvidenceKind.PROOF,
                        title="Symlink found inside agent-visible public directory",
                        summary=f"Found {len(symlinks)} symlink(s) under {pub} which could leak private files into images.",
                        remediation="Remove symlinks from public/ and reject symlinks during image staging.",
                        scope=str(pub),
                        witness={"symlinks": symlinks[:10]},
                    )
                )
            bad_files = [
                str(p)
                for p in pub.rglob("*")
                if p.is_file()
                and any(tok in p.name.lower() for tok in sandbox.forbidden_public_filenames)
            ]
            if bad_files:
                findings.append(
                    Finding(
                        rule_id="QA-LEAK-001",
                        pillar="splits_leakage",
                        severity=Severity.BLOCKER,
                        evidence_kind=EvidenceKind.PROOF,
                        title="Answer/private-named file found inside agent-visible public directory",
                        summary=f"Found {len(bad_files)} suspicious file(s) under {pub}: {bad_files[:5]}.",
                        remediation="Keep all answer keys, calls, and private labels strictly inside private/.",
                        scope=str(pub),
                        witness={"files": bad_files[:10]},
                    )
                )

        # 8. Blinding checks (real identifiers leaked in prompts, or container tools mounted under --blind)
        if sandbox.blinded and dataset is not None and sandbox.real_identifiers:
            leaked_ids = []
            for it in dataset.items:
                blob = it.prompt + " " + " ".join(str(v) for v in it.visible_metadata.values())
                for rid in sandbox.real_identifiers:
                    if rid and rid in blob:
                        leaked_ids.append((it.item_id, rid))
                        break
            if leaked_ids:
                findings.append(
                    Finding(
                        rule_id="QA-LEAK-002",
                        pillar="splits_leakage",
                        severity=Severity.BLOCKER,
                        evidence_kind=EvidenceKind.PROOF,
                        title="Real entity identifiers leaked inside blinded prompts",
                        summary=f"Blinded dataset still exposes real identifiers in {len(leaked_ids)} item(s) (e.g. {leaked_ids[:3]}).",
                        remediation="Replace all real IDs and names with per-item opaque aliases before rendering prompts.",
                        scope=dataset.name,
                        witness={"sample": leaked_ids[:5]},
                    )
                )

        # 9. Harbor export metadata audit (blind+tools leak, public network eligibility)
        for hdir in sandbox.harbor_export_dirs:
            if not hdir.is_dir():
                continue
            for task_toml in sorted(p / "task.toml" for p in find_task_dirs(hdir)):
                data = tomllib.loads(task_toml.read_text(encoding="utf-8"))
                meta = data.get("metadata", {})
                env = data.get("environment", {})
                if meta.get("blinded") and meta.get("tools"):
                    findings.append(
                        Finding(
                            rule_id="QA-LEAK-002",
                            pillar="splits_leakage",
                            severity=Severity.BLOCKER,
                            evidence_kind=EvidenceKind.PROOF,
                            title="Blinded Harbor container export has container tools enabled",
                            summary=(
                                f"{task_toml} sets blinded=true with tools=true. Mounted public tables in "
                                "the container allow trivial SMILES/feature-to-name de-anonymization."
                            ),
                            remediation="Require --no-tools on blinded container exports, or run blinded tools through a host-side proxy.",
                            scope=str(task_toml),
                        )
                    )
                if env.get("network_mode") == "public" and meta.get("benchmark_eligible") is True:
                    findings.append(
                        Finding(
                            rule_id="QA-SANDBOX-001",
                            pillar="splits_leakage",
                            severity=Severity.BLOCKER,
                            evidence_kind=EvidenceKind.PROOF,
                            title="Public-network Harbor task marked benchmark_eligible=true",
                            summary=f"{task_toml} allows unrestricted public network access while declaring benchmark_eligible=true.",
                            remediation="Enforce network_mode='allowlist' for canonical runs, or explicitly record benchmark_eligible=false.",
                            scope=str(task_toml),
                        )
                    )

        # 10. Docker Compose published host-port check (AdversaryBench isolation invariant)
        port_pat = re.compile(r"^\s*ports\s*:", re.M)
        for cfile in sandbox.compose_files:
            if cfile.is_file():
                txt = cfile.read_text(encoding="utf-8", errors="ignore")
                if port_pat.search(txt):
                    findings.append(
                        Finding(
                            rule_id="QA-SANDBOX-001",
                            pillar="splits_leakage",
                            severity=Severity.BLOCKER,
                            evidence_kind=EvidenceKind.PROOF,
                            title="Docker Compose sandbox publishes host ports",
                            summary=f"{cfile} defines a `ports:` mapping, exposing sandbox services to the host network.",
                            remediation="Remove host port publishing and route all agent/judge traffic over internal Compose networks.",
                            scope=str(cfile),
                        )
                    )

        # 11. Non-oracle submit endpoint proof (AdversaryBench /submit invariant)
        if (
            sandbox.submit_fn is not None
            and sandbox.valid_submit_token is not None
            and sandbox.invalid_submit_token is not None
        ):
            r_valid = sandbox.submit_fn(sandbox.valid_submit_token)
            r_dup = sandbox.submit_fn(sandbox.valid_submit_token)
            r_invalid = sandbox.submit_fn(sandbox.invalid_submit_token)
            if not (r_valid == r_dup == r_invalid):
                findings.append(
                    Finding(
                        rule_id="QA-SANDBOX-002",
                        pillar="splits_leakage",
                        severity=Severity.BLOCKER,
                        evidence_kind=EvidenceKind.PROOF,
                        title="Submit endpoint leaks oracle signal on valid vs invalid/duplicate submissions",
                        summary=(
                            f"Submit endpoint returned differing responses: valid={r_valid}, "
                            f"duplicate={r_dup}, invalid={r_invalid}."
                        ),
                        remediation="Return identical status code and empty/constant body (e.g. HTTP 204) for valid, duplicate, and invalid submissions.",
                        scope="submit_endpoint",
                        witness={"valid": r_valid, "duplicate": r_dup, "invalid": r_invalid},
                    )
                )

        # 12. Canary presence audit
        if sandbox.canary_guid and sandbox.canary_required_files:
            missing_canary = [
                str(p)
                for p in sandbox.canary_required_files
                if p.is_file()
                and sandbox.canary_guid not in p.read_text(encoding="utf-8", errors="ignore")
            ]
            if missing_canary:
                findings.append(
                    Finding(
                        rule_id="QA-SANDBOX-003",
                        pillar="splits_leakage",
                        severity=Severity.WARNING,
                        evidence_kind=EvidenceKind.PROOF,
                        title="Declared canary string missing from exported benchmark artifact(s)",
                        summary=f"{len(missing_canary)} required file(s) omit canary {sandbox.canary_guid!r}.",
                        remediation="Embed the benchmark canary string in every exported manifest, task file, and public summary.",
                        scope="canary",
                        witness={"missing_files": missing_canary[:10]},
                    )
                )

        # 13. High-precision API secret scan
        secret_hits = []
        for path in sandbox.scan_secret_paths:
            files = (
                [path]
                if path.is_file()
                else ([p for p in path.rglob("*") if p.is_file()] if path.is_dir() else [])
            )
            for f in files:
                if f.stat().st_size > 10_000_000:
                    continue
                txt = f.read_text(encoding="utf-8", errors="ignore")
                for kind, pat in SECRET_PATTERNS:
                    if pat.search(txt):
                        secret_hits.append({"file": str(f), "kind": kind})
                        break
        if secret_hits:
            findings.append(
                Finding(
                    rule_id="QA-SANDBOX-004",
                    pillar="splits_leakage",
                    severity=Severity.BLOCKER,
                    evidence_kind=EvidenceKind.PROOF,
                    title="Potential API key or credential detected in benchmark artifacts",
                    summary=f"Found {len(secret_hits)} credential-like token(s) in scanned files.",
                    remediation="Scrub all API keys and tokens from run logs, exports, and version control, and rotate exposed keys.",
                    scope="secrets",
                    witness={"hits": secret_hits[:10]},
                )
            )

    return findings
