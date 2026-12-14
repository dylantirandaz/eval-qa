"""Universal JSONL/JSON adapter: audits ANY benchmark with zero custom Python code.

Expected `evalqa.toml` `[options]` keys (all optional):
  items_jsonl          path to JSONL of items (item_id, task, split, kind, prompt, visible_metadata, entities, cluster, label, classes, dataset, reference_score, ceiling_score)
  trials_jsonl         path to JSONL of TrialRecord dicts
  published_scores     path to JSON {model: score}
  claimed_rankings     list of [better_model, worse_model]
  allowed_signal_fields list of visible_metadata keys that are intentional domain inputs
  forbidden_visible_keys list of keys that must never appear in visible_metadata
  public_dirs / private_dirs / compose_files / harbor_export_dirs / scan_secret_paths / canonical_files
  canary_guid / canary_required_files
  higher_is_better     bool (default true)
  self_contamination_domains / source_portal_domains
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from eval_qa.config import AuditConfig
from eval_qa.schema import DatasetBundle, ItemRecord, RunBundle, SandboxSpec, TrialRecord


def _resolve(base: Path, raw: str | Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (base / p).resolve()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def load(config: AuditConfig) -> dict[str, Any]:
    opts = config.adapter_options
    base = config.base_dir
    out: dict[str, Any] = {}

    if opts.get("items_jsonl"):
        p = _resolve(base, opts["items_jsonl"])
        items = []
        for r in _read_jsonl(p):
            cls = r.get("classes")
            items.append(
                ItemRecord(
                    item_id=str(r["item_id"]),
                    task=str(r["task"]),
                    split=str(r.get("split", "test")),
                    kind=str(r.get("kind", "binary")),
                    prompt=str(r.get("prompt", "")),
                    visible_metadata=dict(r.get("visible_metadata") or {}),
                    entities={k: list(v) for k, v in (r.get("entities") or {}).items()},
                    cluster=r.get("cluster"),
                    label=r.get("label"),
                    classes=tuple(cls) if cls else None,
                    dataset=r.get("dataset"),
                    reference_score=r.get("reference_score"),
                    ceiling_score=r.get("ceiling_score"),
                )
            )
        out["dataset"] = DatasetBundle(
            name=config.target,
            items=items,
            allowed_signal_fields=set(opts.get("allowed_signal_fields", [])),
            forbidden_visible_keys=set(opts.get("forbidden_visible_keys", [])),
            declared_baselines=dict(opts.get("declared_baselines", {})),
            canonical_files=[_resolve(base, f) for f in opts.get("canonical_files", [])],
        )

    if opts.get("trials_jsonl"):
        p = _resolve(base, opts["trials_jsonl"])
        trials = [
            TrialRecord(**{k: v for k, v in r.items() if k in TrialRecord.__dataclass_fields__})
            for r in _read_jsonl(p)
        ]
        pub = {}
        if opts.get("published_scores"):
            pub = json.loads(_resolve(base, opts["published_scores"]).read_text(encoding="utf-8"))
        out["runs"] = RunBundle(
            name=config.target,
            trials=trials,
            higher_is_better=bool(opts.get("higher_is_better", True)),
            published_scores=pub,
            claimed_rankings=[tuple(pair) for pair in opts.get("claimed_rankings", [])],
            self_contamination_domains=tuple(opts.get("self_contamination_domains", ())),
            source_portal_domains=tuple(opts.get("source_portal_domains", ())),
        )

    sandbox_keys = (
        "public_dirs",
        "private_dirs",
        "compose_files",
        "harbor_export_dirs",
        "canary_guid",
        "scan_secret_paths",
    )
    if any(opts.get(k) for k in sandbox_keys):
        out["sandbox"] = SandboxSpec(
            public_dirs=[_resolve(base, d) for d in opts.get("public_dirs", [])],
            private_dirs=[_resolve(base, d) for d in opts.get("private_dirs", [])],
            compose_files=[_resolve(base, d) for d in opts.get("compose_files", [])],
            harbor_export_dirs=[_resolve(base, d) for d in opts.get("harbor_export_dirs", [])],
            canary_guid=opts.get("canary_guid"),
            canary_required_files=[
                _resolve(base, f) for f in opts.get("canary_required_files", [])
            ],
            blinded=bool(opts.get("blinded", False)),
            scan_secret_paths=[_resolve(base, f) for f in opts.get("scan_secret_paths", [])],
        )
    return out
