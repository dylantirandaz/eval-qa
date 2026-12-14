"""Harbor export adapter: audits exported Harbor task directories, verifiers, and metric.py."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from eval_qa.config import AuditConfig
from eval_qa.harbor_tasks import HarborTask, find_task_root, read_harbor_tasks
from eval_qa.schema import DatasetBundle, ItemRecord, SandboxSpec, ScorerSpec, TaskCheck

PRIMARY_METRIC_BY_KIND = {
    "binary": ("auroc", True),
    "value": ("spearman", True),
    "continuous": ("spearman", True),
    "multiclass": ("log_loss", False),
    "quantiles": ("wis", False),
}


def _resolve(base: Path, raw: str | Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (base / p).resolve()


def _extract_oracle_answer(solve_sh: Path) -> Any:
    if not solve_sh.is_file():
        return None
    txt = solve_sh.read_text(encoding="utf-8", errors="ignore")
    if "<<'EOF'\n" in txt and "\nEOF" in txt:
        body = txt.split("<<'EOF'\n", 1)[1].split("\nEOF", 1)[0]
        try:
            return json.loads(body)
        except json.JSONDecodeError:
            return None
    return None


def _metric_script_aggregator(metric_py: Path):
    def agg(rows: list[dict[str, Any] | None]) -> dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix="evalqa-harbor-metric-") as td:
            inp = Path(td) / "rewards.jsonl"
            out = Path(td) / "metrics.json"
            inp.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            subprocess.run(
                [sys.executable, str(metric_py), "-i", str(inp), "-o", str(out)],
                check=True,
                capture_output=True,
                text=True,
                timeout=30,
            )
            return json.loads(out.read_text(encoding="utf-8"))

    return agg


def _item_from_task(task: HarborTask) -> ItemRecord:
    """Instruction only: task_spec's SWE-style heuristics were measured on terminal-bench and
    flagged 0 of 6 real problems, because Harbor verifiers generate their own inputs."""
    return ItemRecord(
        item_id=task.name,
        task=task.name,
        split="test",
        kind="agent",
        prompt=task.instruction,
    )


def _load_task_directories(export_dir: Path) -> dict[str, Any]:
    """Harbor tasks as published (task.toml + instruction.md): audit the instruction, the tests
    and how the task is wired, without needing a task-specific scorer."""
    tasks = read_harbor_tasks(export_dir)
    items = [_item_from_task(task) for task in tasks]
    sandbox = SandboxSpec(harbor_export_dirs=[export_dir])
    return {"dataset": DatasetBundle(name=export_dir.name, items=items), "sandbox": sandbox}


def load(config: AuditConfig) -> dict[str, Any]:
    opts = config.adapter_options
    export_dir = _resolve(config.base_dir, opts["export_dir"])
    if find_task_root(export_dir) is not None and not any(
        (d / "tests" / "score.py").is_file() for d in export_dir.iterdir() if d.is_dir()
    ):
        return _load_task_directories(export_dir)
    logs_env = str(opts.get("verifier_logs_env", "PHENOBENCH_VERIFIER_LOGS"))
    reward_schema = (
        _resolve(config.base_dir, opts["reward_schema"]) if opts.get("reward_schema") else None
    )

    metric_py = export_dir / "metric.py"
    agg_fn = _metric_script_aggregator(metric_py) if metric_py.is_file() else None

    scorers: list[ScorerSpec] = []
    tasks: list[TaskCheck] = []
    seen_kinds: set[tuple[str, str]] = set()
    canary_files: list[Path] = []
    pass_threshold = opts.get("task_pass_threshold")
    for task_dir in sorted(export_dir.iterdir()):
        score_py = task_dir / "tests" / "score.py"
        labels_json = task_dir / "tests" / "labels.json"
        if not (score_py.is_file() and labels_json.is_file()):
            continue
        canary_files.append(task_dir / "task.toml")
        canary_files.append(task_dir / "instruction.md")
        spec_data = json.loads(labels_json.read_text(encoding="utf-8"))
        kind = spec_data.get("kind", "binary")
        task = spec_data.get("task", task_dir.name)
        primary, higher = PRIMARY_METRIC_BY_KIND.get(kind, ("auroc", True))
        if "primary_metric" in opts:
            # An overridden metric must not inherit the per-kind default's direction.
            primary = str(opts["primary_metric"])
            higher = bool(opts.get("higher_is_better", True))
        oracle = _extract_oracle_answer(task_dir / "solution" / "solve.sh")
        spec = ScorerSpec(
            name=f"harbor:{task}",
            kind=kind,
            primary_metric=primary,
            higher_is_better=higher,
            verifier_cmd=[sys.executable, str(score_py)],
            verifier_logs_env=logs_env,
            sample_label=spec_data.get("labels"),
            sample_valid_answer=oracle,
            reward_schema_path=reward_schema,
            aggregate_fn=agg_fn,
        )
        if oracle is not None:
            tasks.append(
                TaskCheck(
                    item_id=task_dir.name,
                    task=f"harbor:{task}",
                    scorer=spec,
                    label=spec_data.get("labels"),
                    reference_answer=oracle,
                    pass_threshold=None if pass_threshold is None else float(pass_threshold),
                )
            )
        if (task, kind) not in seen_kinds:
            seen_kinds.add((task, kind))
            scorers.append(spec)

    sandbox = SandboxSpec(
        harbor_export_dirs=[export_dir],
        canary_guid=opts.get("canary_guid"),
        canary_required_files=canary_files,
        scan_secret_paths=[export_dir],
    )
    return {"scorers": scorers, "tasks": tasks, "sandbox": sandbox}
