"""Built-in PhenoBench adapter: audits live built PhenoBench datasets using stdlib only (no pandas/rdkit needed)."""

from __future__ import annotations

import csv
import importlib.util
import json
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


def load(config: AuditConfig) -> dict[str, Any]:
    opts = config.adapter_options
    repo = Path(opts["repo"]).resolve()
    ds_name = str(opts.get("dataset", "mouse"))
    item_set = str(opts.get("item_set", "v1"))

    data_root = Path(opts.get("data_root", repo / "data")) / ds_name
    pub_items = data_root / "public" / "items" / item_set / "items-visible.jsonl"
    priv_dir = data_root / "private" / "items" / item_set
    priv_answers = priv_dir / "answers.jsonl"
    priv_index = priv_dir / "items-index.csv"

    vis = _read_jsonl(pub_items)
    ans = _read_jsonl(priv_answers)
    with priv_index.open(encoding="utf-8", newline="") as f:
        ix = {row["item_id"]: row for row in csv.DictReader(f)}

    bench_dir = repo / "benchmarks" / ds_name
    iset_spec = tomllib.loads(
        (bench_dir / "item_sets" / f"{item_set}.toml").read_text(encoding="utf-8")
    )
    task_specs = {
        t: tomllib.loads((bench_dir / "tasks" / f"{t}.toml").read_text(encoding="utf-8"))
        for t in iset_spec["tasks"]
    }
    itemscore = _load_itemscore(repo)

    items: list[ItemRecord] = []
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
            entities["mgi_gene"] = [q["mgi_id"]]
            entities["gene_symbol"] = [q["gene_symbol"]]
        elif ds_name == "yeast":
            qg = q["query_strain"].split("_", 1)[0]
            ag = q["array_strain"].split("_", 1)[0]
            entities["yeast_gene"] = [qg, ag]
        elif ds_name == "prism":
            if task == "drug_to_lines":
                entities["drug"] = [q["drug"]]
                entities["cell_line"] = [c["depmap_id"] for c in item["candidates"]]
            elif task == "line_to_drugs":
                entities["cell_line"] = [q["depmap_id"]]
                entities["drug"] = [c["drug"] for c in item["candidates"]]
            else:
                entities["drug"] = [c["drug"] for c in item["candidates"]]
        items.append(
            ItemRecord(
                item_id=iid,
                task=task,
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

    declared_baselines: dict[str, dict[str, Any]] = {}
    for t, refs in iset_spec.get("reference", {}).items():
        for bname in ("line_sensitivity", "tissue_sensitivity", "drug_potency"):
            if bname in refs and isinstance(refs[bname], dict) and "test" in refs[bname]:
                declared_baselines.setdefault(t, {})[bname] = {
                    "value": float(refs[bname]["test"]),
                    "chance": 0.5,
                    "is_confound": True,
                }

    reward_schema = repo / "benchmarks" / "schema" / "reward.schema.json"
    scorers: list[ScorerSpec] = []
    for t in iset_spec["tasks"]:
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
                        list(itemscore.QUANTILE_LEVELS) if _kind == "quantiles" else sorted(label)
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
            valid_ans = {"probabilities": {c: (1.0 if c == classes[0] else 0.0) for c in classes}}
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

        scorers.append(
            ScorerSpec(
                name=f"{ds_name}/{t}",
                kind=kind,
                primary_metric=primary,
                higher_is_better=higher,
                score_fn=make_score_fn(),
                sample_label=sample_label,
                sample_valid_answer=valid_ans,
                sample_worst_valid_answer=worst_ans,
                reward_schema_path=reward_schema,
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
        name=f"phenobench/{ds_name}/{item_set}",
        items=items,
        allowed_signal_fields=allowed,
        forbidden_visible_keys=forbidden,
        declared_baselines=declared_baselines,
        canonical_files=[pub_items, priv_answers],
    )
    sandbox = SandboxSpec(
        public_dirs=[data_root / "public"],
        private_dirs=[data_root / "private"],
    )
    return {"dataset": dataset, "scorers": scorers, "sandbox": sandbox}
