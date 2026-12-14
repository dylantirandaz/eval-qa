"""Built-in PhenoBench adapter: works in both full local mode (with built data/) and CI mode (no data/ required)."""

from __future__ import annotations

import atexit
import csv
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path
from typing import Any

from eval_qa.config import AuditConfig
from eval_qa.schema import DatasetBundle, ItemRecord, SandboxSpec, ScorerSpec


def _load_itemscore(repo: Path):
    path = repo / "src" / "phenobench" / "core" / "itemscore.py"
    mod_spec = importlib.util.spec_from_file_location("_phenobench_itemscore", path)
    assert mod_spec and mod_spec.loader
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    return mod


def _read_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    return {
        row["item_id"]: row
        for row in (
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }


def _metric_aggregator(metric_py: Path):
    def agg(rows: list[dict[str, Any] | None]) -> dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix="evalqa-pb-metric-") as td:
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


def _stage_verifier(repo: Path, labels_payload: dict[str, Any]) -> list[str]:
    """Create a temp verifier dir with real itemscore.py + verifier.py + labels.json for sandbox fuzzing."""
    td = Path(tempfile.mkdtemp(prefix="evalqa-pb-verifier-"))
    atexit.register(shutil.rmtree, td, ignore_errors=True)
    shutil.copy(repo / "src" / "phenobench" / "core" / "itemscore.py", td / "itemscore.py")
    shutil.copy(repo / "src" / "phenobench" / "harbor" / "verifier.py", td / "score.py")
    (td / "labels.json").write_text(json.dumps(labels_payload) + "\n", encoding="utf-8")
    return [sys.executable, str(td / "score.py")]


def load(config: AuditConfig) -> dict[str, Any]:
    opts = config.adapter_options
    repo_raw = opts.get("repo", ".")
    repo = Path(repo_raw)
    if not repo.is_absolute():
        repo = (config.base_dir / repo).resolve()
    else:
        repo = repo.resolve()

    if opts.get("targets"):
        targets = [tuple(t.split("/", 1)) for t in opts["targets"]]
    else:
        targets = [(str(opts.get("dataset", "mouse")), str(opts.get("item_set", "v1")))]

    data_base = Path(opts.get("data_root", repo / "data"))
    if not data_base.is_absolute():
        data_base = (config.base_dir / data_base).resolve()

    itemscore = _load_itemscore(repo)
    reward_schema = repo / "benchmarks" / "schema" / "reward.schema.json"
    metric_py = repo / "src" / "phenobench" / "harbor" / "metric.py"
    agg_fn = _metric_aggregator(metric_py) if metric_py.is_file() else None
    fuzz_verifier = bool(opts.get("fuzz_verifier", True))

    all_items: list[ItemRecord] = []
    declared_baselines: dict[str, dict[str, Any]] = {}
    scorers: list[ScorerSpec] = []
    seen_scorer_keys: set[str] = set()
    canonical_files: list[Path] = []
    public_dirs: list[Path] = []
    private_dirs: list[Path] = []

    for ds_name, item_set in targets:
        bench_dir = repo / "benchmarks" / ds_name
        iset_spec = tomllib.loads(
            (bench_dir / "item_sets" / f"{item_set}.toml").read_text(encoding="utf-8")
        )
        task_specs = {
            t: tomllib.loads((bench_dir / "tasks" / f"{t}.toml").read_text(encoding="utf-8"))
            for t in iset_spec["tasks"]
        }

        for t, refs in iset_spec.get("reference", {}).items():
            for bname in ("line_sensitivity", "tissue_sensitivity", "drug_potency"):
                if bname in refs and isinstance(refs[bname], dict) and "test" in refs[bname]:
                    declared_baselines.setdefault(f"{ds_name}/{item_set}/{t}", {})[bname] = {
                        "value": float(refs[bname]["test"]),
                        "chance": 0.5,
                        "is_confound": True,
                    }

        # Build ScorerSpecs (always runs, even in CI without data/)
        for t in iset_spec["tasks"]:
            skey = f"{ds_name}/{t}"
            if skey in seen_scorer_keys:
                continue
            seen_scorer_keys.add(skey)
            tspec = task_specs[t]
            kind = tspec.get("kind", "binary")
            field = tspec["output"].get("field")
            positive = tspec["output"].get("positive") or "kills"
            classes = tuple(tspec["output"]["classes"]) if tspec["output"].get("classes") else None

            def make_score_fn(_kind=kind, _task=t, _field=field, _pos=positive, _cls=classes):
                def _fn(raw, label, ctx):
                    ids = (
                        list(_cls)
                        if _kind == "multiclass"
                        else (
                            list(itemscore.QUANTILE_LEVELS)
                            if _kind == "quantiles"
                            else sorted(label)
                        )
                    )
                    preds = None
                    if isinstance(raw, str):
                        try:
                            preds = itemscore.parse(
                                _kind, itemscore.strict_json_loads(raw), ids, _field
                            )
                        except (json.JSONDecodeError, ValueError):
                            preds = None
                    return itemscore.score(_kind, _task, preds, label, positive=_pos, classes=_cls)

                return _fn

            if kind == "binary":
                sample_label = {"c1": positive, "c2": "spares"}
                valid_ans = {
                    "predictions": [
                        {"id": "c1", "p_kill": 0.9, "kills": True},
                        {"id": "c2", "p_kill": 0.1, "kills": False},
                    ]
                }
                worst_ans = {
                    "predictions": [
                        {"id": "c1", "p_kill": 0.1, "kills": False},
                        {"id": "c2", "p_kill": 0.9, "kills": True},
                    ]
                }
                primary, higher = "auroc", True
            elif kind == "value":
                sample_label = {"c1": 0.1, "c2": 0.9}
                valid_ans = {"predictions": [{"id": "c1", field: 0.1}, {"id": "c2", field: 0.9}]}
                worst_ans = {"predictions": [{"id": "c1", field: 0.9}, {"id": "c2", field: 0.1}]}
                primary, higher = "spearman", True
            elif kind == "multiclass":
                sample_label = classes[0]
                valid_ans = {
                    "probabilities": {c: (1.0 if c == classes[0] else 0.0) for c in classes}
                }
                worst_ans = {
                    "probabilities": {
                        c: (0.0 if c == classes[0] else 1.0 / (len(classes) - 1)) for c in classes
                    }
                }
                primary, higher = "log_loss", False
            else:
                sample_label = 0.8
                valid_ans = {"quantiles": {lv: 0.8 for lv in itemscore.QUANTILE_LEVELS}}
                worst_ans = {"quantiles": {lv: 5.0 for lv in itemscore.QUANTILE_LEVELS}}
                primary, higher = "wis", False

            vcmd = (
                _stage_verifier(
                    repo,
                    {
                        "task": t,
                        "kind": kind,
                        "field": field,
                        "classes": list(classes) if classes else None,
                        "labels": sample_label,
                        "positive": positive,
                    },
                )
                if fuzz_verifier
                and (repo / "src" / "phenobench" / "harbor" / "verifier.py").is_file()
                else None
            )
            scorers.append(
                ScorerSpec(
                    name=skey,
                    kind=kind,
                    primary_metric=primary,
                    higher_is_better=higher,
                    score_fn=make_score_fn(),
                    verifier_cmd=vcmd,
                    verifier_logs_env="PHENOBENCH_VERIFIER_LOGS",
                    sample_label=sample_label,
                    sample_valid_answer=valid_ans,
                    sample_worst_valid_answer=worst_ans,
                    reward_schema_path=reward_schema,
                    aggregate_fn=agg_fn,
                )
            )

        # Load built dataset files when present on disk (skipped gracefully in data-free CI)
        data_root = data_base / ds_name
        pub_items = data_root / "public" / "items" / item_set / "items-visible.jsonl"
        priv_dir = data_root / "private" / "items" / item_set
        priv_answers = priv_dir / "answers.jsonl"
        priv_index = priv_dir / "items-index.csv"
        if not (pub_items.is_file() and priv_answers.is_file() and priv_index.is_file()):
            continue

        public_dirs.append(data_root / "public")
        private_dirs.append(data_root / "private")
        canonical_files.extend([pub_items, priv_answers])

        vis = _read_jsonl(pub_items)
        ans = _read_jsonl(priv_answers)
        with priv_index.open(encoding="utf-8", newline="") as f:
            ix = {row["item_id"]: row for row in csv.DictReader(f)}

        for iid, item in vis.items():
            task = item["task"]
            tspec = task_specs[task]
            kind = tspec.get("kind", "binary")
            row = ix[iid]
            split = str(row["split"])
            cluster = str(row.get("cluster") or row.get("query") or iid)
            q = item.get("query") or {}
            entities: dict[str, list[str]] = {}
            meta = dict(q)
            if ds_name == "mouse":
                entities[f"{ds_name}/{item_set}:mgi_gene"] = [q["mgi_id"]]
                entities[f"{ds_name}/{item_set}:gene_symbol"] = [q["gene_symbol"]]
            elif ds_name == "yeast":
                qg = q["query_strain"].split("_", 1)[0]
                ag = q["array_strain"].split("_", 1)[0]
                entities[f"{ds_name}/{item_set}:yeast_gene"] = [qg, ag]
            elif ds_name == "prism":
                if task == "drug_to_lines":
                    entities[f"{ds_name}/{item_set}:drug"] = [q["drug"]]
                    entities[f"{ds_name}/{item_set}:cell_line"] = [
                        c["depmap_id"] for c in item["candidates"]
                    ]
                elif task == "line_to_drugs":
                    entities[f"{ds_name}/{item_set}:cell_line"] = [q["depmap_id"]]
                    entities[f"{ds_name}/{item_set}:drug"] = [c["drug"] for c in item["candidates"]]
                else:
                    entities[f"{ds_name}/{item_set}:drug"] = [c["drug"] for c in item["candidates"]]
            all_items.append(
                ItemRecord(
                    item_id=f"{ds_name}/{item_set}/{iid}",
                    task=f"{ds_name}/{item_set}/{task}",
                    split=split,
                    kind=kind,
                    visible_metadata=meta,
                    entities=entities,
                    cluster=cluster,
                    label=ans[iid]["labels"],
                    classes=tuple(tspec["output"]["classes"])
                    if tspec["output"].get("classes")
                    else None,
                    dataset=ds_name,
                )
            )

    allowed = {
        "mgi_id",
        "gene_symbol",
        "allele_id",
        "allele_symbol",
        "colony_id",
        "query_strain",
        "array_strain",
        "query_allele",
        "array_allele",
        "query_fitness",
        "array_fitness",
        "drug",
        "depmap_id",
        "ccle_name",
    }
    forbidden = {
        "label",
        "double_fitness",
        "double_sd",
        "epsilon",
        "p_value",
        "n_pups",
        "effect_size",
        "mp_term",
        "kills",
        "spares",
    }
    dataset = DatasetBundle(
        name=config.target,
        items=all_items,
        allowed_signal_fields=allowed,
        forbidden_visible_keys=forbidden,
        declared_baselines=declared_baselines,
        canonical_files=canonical_files,
    )
    sandbox = SandboxSpec(
        public_dirs=public_dirs,
        private_dirs=private_dirs,
        scan_secret_paths=[repo / "benchmarks", repo / "src"],
    )
    return {"dataset": dataset, "scorers": scorers, "sandbox": sandbox}
