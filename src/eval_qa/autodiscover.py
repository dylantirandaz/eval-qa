"""Zero-config repository autodiscovery for `eval-qa audit <path>`.

Detects benchmark layouts automatically without requiring an `evalqa.toml` file:
  1. Explicit `evalqa.toml` (or `.toml` config file)
  2. PhenoBench layout (`src/phenobench/core/itemscore.py` + `benchmarks/*/dataset.toml`)
  3. Harbor export directory (`<task>/tests/score.py` + `<task>/tests/labels.json`)
  4. Generic repository (Docker Compose files, `public/`/`private/` dirs, nested Harbor exports,
     API secret scan, plus any user-supplied `--items` / `--trials` / `--canary` overlays).
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eval_qa.adapters import generic as generic_adapter
from eval_qa.adapters import harbor as harbor_adapter
from eval_qa.adapters import load_target
from eval_qa.config import PILLARS, AuditConfig, load_config
from eval_qa.harbor_tasks import find_task_root
from eval_qa.schema import SandboxSpec

_IGNORED_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "env",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        "dist",
        "build",
    }
)

_COMPOSE_PREFIXES = ("docker-compose", "compose")
_COMPOSE_SUFFIXES = (".yml", ".yaml")
_MAX_SCAN_DEPTH = 3


@dataclass
class DiscoveryResult:
    mode: str  # evalqa_toml | phenobench | harbor | generic
    repo_dir: Path
    config: AuditConfig
    loaded: dict[str, Any]
    artifact_paths: list[Path]


def _is_harbor_export_dir(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    if find_task_root(directory) is not None:
        return True
    try:
        for child in directory.iterdir():
            if (
                child.is_dir()
                and (child / "tests" / "score.py").is_file()
                and (child / "tests" / "labels.json").is_file()
            ):
                return True
    except OSError:
        return False
    return False


def _is_phenobench_repo(root: Path) -> bool:
    return (root / "src" / "phenobench" / "core" / "itemscore.py").is_file() and (
        root / "benchmarks"
    ).is_dir()


def _discover_phenobench_targets(root: Path) -> list[str]:
    targets: list[str] = []
    seen: set[str] = set()
    bench_root = root / "benchmarks"
    for ds_dir in sorted(bench_root.iterdir()):
        ds_toml = ds_dir / "dataset.toml"
        if not ds_toml.is_file():
            continue
        try:
            spec = tomllib.loads(ds_toml.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError):
            continue
        defaults = spec.get("default_item_sets")
        candidates: list[str] = []
        if isinstance(defaults, dict) and defaults:
            candidates.extend(str(v) for v in defaults.values())
        elif isinstance(spec.get("item_sets"), list) and spec["item_sets"]:
            candidates.append(str(spec["item_sets"][-1]))
        for iset in candidates:
            if (ds_dir / "item_sets" / f"{iset}.toml").is_file():
                key = f"{ds_dir.name}/{iset}"
                if key not in seen:
                    seen.add(key)
                    targets.append(key)
    return targets


def _walk_limited(root: Path, max_depth: int = _MAX_SCAN_DEPTH):
    """Yield (dirpath, dirnames, filenames) up to max_depth while pruning ignored directories."""
    root = root.resolve()
    root_depth = len(root.parts)
    for current, dirnames, filenames in os.walk(root):
        cur_path = Path(current)
        depth = len(cur_path.parts) - root_depth
        dirnames[:] = sorted(
            d for d in dirnames if d not in _IGNORED_DIRS and not d.startswith(".")
        )
        yield cur_path, dirnames, sorted(filenames)
        if depth >= max_depth:
            dirnames[:] = []


def collect_artifact_paths(
    cfg: AuditConfig,
    loaded: dict[str, Any],
    *,
    config_path: Path | None = None,
    extra_paths: list[Path] | None = None,
) -> list[Path]:
    """Gather key audited file paths for SHA-256 recording in attestation receipts."""
    paths: list[Path] = []
    if config_path is not None and config_path.is_file():
        paths.append(config_path)

    opts = cfg.adapter_options
    for key in ("items_jsonl", "trials_jsonl", "published_scores"):
        val = opts.get(key)
        if isinstance(val, str) and val:
            p = Path(val)
            paths.append(p if p.is_absolute() else (cfg.base_dir / p).resolve())

    dataset = loaded.get("dataset")
    if dataset is not None:
        paths.extend(dataset.canonical_files)

    sandbox = loaded.get("sandbox")
    if sandbox is not None:
        paths.extend(sandbox.compose_files)
        paths.extend(sandbox.canary_required_files)

    if extra_paths:
        paths.extend(extra_paths)

    seen: set[Path] = set()
    out: list[Path] = []
    for p in paths:
        try:
            rp = p.resolve()
        except OSError:
            continue
        if rp.is_file() and rp not in seen:
            seen.add(rp)
            out.append(rp)
    return out


def _apply_cli_overlays(
    cfg: AuditConfig,
    loaded: dict[str, Any],
    *,
    items_jsonl: Path | None,
    trials_jsonl: Path | None,
    canary_guid: str | None,
    higher_is_better: bool,
) -> list[Path]:
    """Attach optional CLI-supplied items/trials/canary overlays to any discovered target."""
    extra_artifacts: list[Path] = []
    pillars = list(cfg.pillars)

    if items_jsonl is not None:
        items_path = items_jsonl.resolve()
        extra_artifacts.append(items_path)
        existing_ds = loaded.get("dataset")
        if existing_ds is None or not existing_ds.items:
            tmp_cfg = AuditConfig(
                target=cfg.target,
                adapter="generic",
                adapter_options={"items_jsonl": str(items_path)},
                base_dir=cfg.base_dir,
            )
            tmp_loaded = generic_adapter.load(tmp_cfg)
            if "dataset" in tmp_loaded:
                loaded["dataset"] = tmp_loaded["dataset"]
        for p in ("shortcuts", "splits_leakage"):
            if p not in pillars:
                pillars.append(p)

    if trials_jsonl is not None:
        trials_path = trials_jsonl.resolve()
        extra_artifacts.append(trials_path)
        run_opts: dict[str, Any] = {
            "trials_jsonl": str(trials_path),
            "higher_is_better": higher_is_better,
        }
        if canary_guid:
            run_opts["canary_guid"] = canary_guid
        runs = generic_adapter._build_runs(run_opts, cfg.base_dir, cfg.target)
        loaded["runs"] = runs
        for p in (
            "cohorts_ceilings",
            "fairness_gaming",
            "stats_provenance",
            "transcripts",
            "contamination",
        ):
            if p not in pillars:
                pillars.append(p)

    if canary_guid:
        sandbox = loaded.get("sandbox")
        if sandbox is not None and not sandbox.canary_guid:
            sandbox.canary_guid = canary_guid
        runs = loaded.get("runs")
        if runs is not None and not runs.canary_guid:
            runs.canary_guid = canary_guid
        if "contamination" not in pillars:
            pillars.append("contamination")

    cfg.pillars = tuple(pillars)
    return extra_artifacts


def _discover_generic(
    root: Path,
    *,
    items_jsonl: Path | None,
    trials_jsonl: Path | None,
    canary_guid: str | None,
    higher_is_better: bool,
) -> DiscoveryResult:
    compose_files: list[Path] = []
    public_dirs: list[Path] = []
    private_dirs: list[Path] = []
    harbor_dirs: list[Path] = []

    for cur, dirnames, filenames in _walk_limited(root, max_depth=_MAX_SCAN_DEPTH):
        for fn in filenames:
            low = fn.lower()
            if low.startswith(_COMPOSE_PREFIXES) and low.endswith(_COMPOSE_SUFFIXES):
                compose_files.append(cur / fn)
        for d in dirnames:
            sub = cur / d
            if d == "public":
                public_dirs.append(sub)
            elif d == "private":
                private_dirs.append(sub)
            elif _is_harbor_export_dir(sub):
                harbor_dirs.append(sub)

    scan_secret_paths: list[Path] = []
    for child in sorted(root.iterdir()):
        if child.name in _IGNORED_DIRS or child.name.startswith(".") or child.name == "data":
            continue
        scan_secret_paths.append(child)

    opts: dict[str, Any] = {
        "compose_files": [str(p) for p in compose_files],
        "public_dirs": [str(p) for p in public_dirs],
        "private_dirs": [str(p) for p in private_dirs],
        "harbor_export_dirs": [str(p) for p in harbor_dirs],
        "scan_secret_paths": [str(p) for p in scan_secret_paths],
        "higher_is_better": higher_is_better,
    }
    if items_jsonl is not None:
        opts["items_jsonl"] = str(items_jsonl.resolve())
    if trials_jsonl is not None:
        opts["trials_jsonl"] = str(trials_jsonl.resolve())
    if canary_guid:
        opts["canary_guid"] = canary_guid

    cfg = AuditConfig(
        target=root.name,
        adapter="generic",
        adapter_options=opts,
        pillars=PILLARS,
        required_pillars=(),
        base_dir=root,
    )
    loaded = generic_adapter.load(cfg)

    # Ensure SandboxSpec exists even if the repo only has source files (for secret scanning)
    if "sandbox" not in loaded and scan_secret_paths:
        loaded["sandbox"] = SandboxSpec(scan_secret_paths=scan_secret_paths)

    # Also auto-fuzz any nested Harbor export directories found inside the repo
    if harbor_dirs:
        scorers = list(loaded.get("scorers") or [])
        tasks = list(loaded.get("tasks") or [])
        for hdir in harbor_dirs:
            h_cfg = AuditConfig(
                target=f"{root.name}:{hdir.name}",
                adapter="harbor",
                adapter_options={
                    "export_dir": str(hdir),
                    **({"canary_guid": canary_guid} if canary_guid else {}),
                },
                base_dir=root,
            )
            h_loaded = harbor_adapter.load(h_cfg)
            scorers.extend(h_loaded.get("scorers") or [])
            tasks.extend(h_loaded.get("tasks") or [])
        if scorers:
            loaded["scorers"] = scorers
        if tasks:
            loaded["tasks"] = tasks

    artifacts = collect_artifact_paths(cfg, loaded)
    return DiscoveryResult(
        mode="generic",
        repo_dir=root,
        config=cfg,
        loaded=loaded,
        artifact_paths=artifacts,
    )


def discover_target(
    path: Path,
    *,
    items_jsonl: Path | None = None,
    trials_jsonl: Path | None = None,
    canary_guid: str | None = None,
    higher_is_better: bool = True,
) -> DiscoveryResult:
    """Auto-discover and load a benchmark repository or directory with zero prior configuration."""
    target_path = Path(path).resolve()
    if not target_path.exists():
        raise FileNotFoundError(f"Audit target does not exist: {target_path}")

    # 1. Explicit config file or evalqa.toml in target directory
    toml_path: Path | None = None
    if target_path.is_file() and target_path.suffix.lower() == ".toml":
        toml_path = target_path
        repo_dir = target_path.parent
    elif target_path.is_dir() and (target_path / "evalqa.toml").is_file():
        toml_path = target_path / "evalqa.toml"
        repo_dir = target_path
    else:
        repo_dir = target_path if target_path.is_dir() else target_path.parent

    if toml_path is not None:
        cfg = load_config(toml_path)
        loaded = load_target(cfg)
        extra = _apply_cli_overlays(
            cfg,
            loaded,
            items_jsonl=items_jsonl,
            trials_jsonl=trials_jsonl,
            canary_guid=canary_guid,
            higher_is_better=higher_is_better,
        )
        artifacts = collect_artifact_paths(cfg, loaded, config_path=toml_path, extra_paths=extra)
        return DiscoveryResult(
            mode="evalqa_toml",
            repo_dir=repo_dir,
            config=cfg,
            loaded=loaded,
            artifact_paths=artifacts,
        )

    if not target_path.is_dir():
        raise ValueError(
            f"Expected a benchmark directory or .toml config file, got file: {target_path}"
        )

    # 2. PhenoBench layout without evalqa.toml
    if _is_phenobench_repo(target_path):
        targets = _discover_phenobench_targets(target_path)
        if targets:
            cfg = AuditConfig(
                target=target_path.name,
                adapter="phenobench",
                adapter_options={"repo": ".", "targets": targets, "fuzz_verifier": True},
                pillars=PILLARS,
                required_pillars=(),
                base_dir=target_path,
            )
            loaded = load_target(cfg)
            extra = _apply_cli_overlays(
                cfg,
                loaded,
                items_jsonl=items_jsonl,
                trials_jsonl=trials_jsonl,
                canary_guid=canary_guid,
                higher_is_better=higher_is_better,
            )
            artifacts = collect_artifact_paths(cfg, loaded, extra_paths=extra)
            return DiscoveryResult(
                mode="phenobench",
                repo_dir=target_path,
                config=cfg,
                loaded=loaded,
                artifact_paths=artifacts,
            )

    # 3. Harbor export directory
    if _is_harbor_export_dir(target_path):
        opts: dict[str, Any] = {"export_dir": "."}
        if canary_guid:
            opts["canary_guid"] = canary_guid
        cfg = AuditConfig(
            target=target_path.name,
            adapter="harbor",
            adapter_options=opts,
            pillars=PILLARS,
            required_pillars=(),
            base_dir=target_path,
        )
        loaded = load_target(cfg)
        extra = _apply_cli_overlays(
            cfg,
            loaded,
            items_jsonl=items_jsonl,
            trials_jsonl=trials_jsonl,
            canary_guid=canary_guid,
            higher_is_better=higher_is_better,
        )
        harbor_extras = [
            p for p in (target_path / "metric.py", target_path / "job.json") if p.is_file()
        ]
        artifacts = collect_artifact_paths(cfg, loaded, extra_paths=extra + harbor_extras)
        return DiscoveryResult(
            mode="harbor",
            repo_dir=target_path,
            config=cfg,
            loaded=loaded,
            artifact_paths=artifacts,
        )

    # 4. Generic public repository
    return _discover_generic(
        target_path,
        items_jsonl=items_jsonl,
        trials_jsonl=trials_jsonl,
        canary_guid=canary_guid,
        higher_is_better=higher_is_better,
    )
