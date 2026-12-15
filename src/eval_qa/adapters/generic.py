"""Universal JSONL/JSON adapter: audits ANY benchmark from `evalqa.toml` without custom adapter code.

Expected `[options]` keys (all optional):
  items_jsonl          JSONL of items (item_id, task, split, kind, prompt, visible_metadata, entities,
                       cluster, label, classes, choices, dataset, reference_score, ceiling_score, and for
                       task validity: reference_answer, alt_answers, cheat_answers, null_answers;
                       for task_spec: test_files or test_source, repo_dir, and for SWE-style
                       tasks solution_patch / test_patch as unified diffs)
  repo_dir             pre-task codebase to scan for names/strings/paths (per item or global)
  trials_jsonl         JSONL of TrialRecord dicts
  comparisons_jsonl    JSONL of pairwise judgments {item_id, first, second, winner, judge?}
  [options.validity]   necessary_conditions / invariant_conditions (trial `condition` values),
                       related_benchmarks / unrelated_benchmarks ({name: {model: score}} or JSON)
  [options.integrity]  forbidden_reads / protected_files / writable globs, pristine_hashes JSON
                       (trials may carry actions, files_read, files_changed, final_hashes,
                       regraded_score)
  published_scores     path to JSON {model: score}
  claimed_rankings     list of [better_model, worse_model]
  allowed_signal_fields / forbidden_visible_keys
  public_dirs / private_dirs / compose_files / harbor_export_dirs / scan_secret_paths / canonical_files
  canary_guid / canary_required_files / blinded
  higher_is_better     bool (default true)
  self_contamination_domains / source_portal_domains / model_cutoffs

`[options.scorer]` declares the real grader:
  callable             "path/to/grader.py:fn" or "package.module:fn", called fn(answer_text, label, ctx)
  verifier_cmd         alternatively, a CLI verifier (list of args) reading the answer file
  primary_metric       reward key of the headline metric (required)
  kind / higher_is_better / answer_format / answer_choices / equivalent_answers / pass_threshold
  sample_label / sample_valid_answer / sample_worst_valid_answer (derived from items if omitted)
  aggregate            optional "file.py:fn" aggregator over reward rows
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

from eval_qa.checks.outcome_integrity import integrity_from_options
from eval_qa.config import AuditConfig
from eval_qa.grading import GradeError, extract_primary, grade
from eval_qa.schema import (
    Comparison,
    DatasetBundle,
    IntegritySpec,
    ItemRecord,
    RepoKnowledge,
    RubricItem,
    RunBundle,
    SandboxSpec,
    ScorerSpec,
    TaskCheck,
    TrialRecord,
    ValiditySpec,
)
from eval_qa.test_analysis import scan_repo

SANDBOX_KEYS = (
    "public_dirs",
    "private_dirs",
    "compose_files",
    "harbor_export_dirs",
    "canary_guid",
    "scan_secret_paths",
)


def _resolve(base: Path, raw: str | Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (base / p).resolve()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def load_callable(ref: str, base: Path) -> Callable[..., Any]:
    """Import "file.py:fn" (relative to the config) or "package.module:fn"."""
    module_ref, sep, attr = ref.rpartition(":")
    if not sep or not module_ref or not attr:
        raise ValueError(f"Callable reference {ref!r} must look like 'module:function'")
    if module_ref.endswith(".py"):
        path = _resolve(base, module_ref)
        spec = importlib.util.spec_from_file_location(f"_evalqa_user_{path.stem}", path)
        if spec is None or spec.loader is None:
            raise ValueError(f"Cannot import {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    else:
        if str(base) not in sys.path:
            sys.path.insert(0, str(base))
        module = importlib.import_module(module_ref)
    fn = getattr(module, attr, None)
    if not callable(fn):
        raise ValueError(f"{ref!r} does not name a callable")
    return fn


def _test_sources(row: dict[str, Any], base: Path) -> dict[str, str]:
    if row.get("test_source"):
        return {str(row.get("test_path", "test_task.py")): str(row["test_source"])}
    return {
        str(f): _resolve(base, f).read_text(encoding="utf-8", errors="replace")
        for f in row.get("test_files") or []
    }


def _attach_task_code(
    items: list[ItemRecord], rows: list[dict[str, Any]], base: Path, opts: dict[str, Any]
) -> list[ItemRecord]:
    """Tests per item, plus what the pre-task repo defines (scanned once per directory)."""
    scans: dict[Path, RepoKnowledge] = {}
    out = []
    for item, row in zip(items, rows):
        repo_dir = row.get("repo_dir") or opts.get("repo_dir")
        repo = None
        if repo_dir:
            path = _resolve(base, repo_dir)
            if path not in scans:
                scans[path] = scan_repo(path)
            repo = scans[path]
        sources = _test_sources(row, base)
        patches = {k: row[k] for k in ("solution_patch", "test_patch") if row.get(k)}
        changed = sources or repo or patches
        out.append(replace(item, test_sources=sources, repo=repo, **patches) if changed else item)
    return out


def _rubric_from_row(r: dict[str, Any]) -> tuple[RubricItem, ...]:
    return tuple(
        RubricItem(
            text=" ".join([str(c.get("rubric", "")), *map(str, c.get("criterion", []))]).strip(),
            weight=c.get("weight", 0),
        )
        for c in r.get("rubric") or []
    )


def _item_from_row(r: dict[str, Any]) -> ItemRecord:
    cls = r.get("classes")
    return ItemRecord(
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
        choices=tuple(map(str, r["choices"])) if r.get("choices") else None,
        rubric=_rubric_from_row(r),
        dataset=r.get("dataset"),
        reference_score=r.get("reference_score"),
        ceiling_score=r.get("ceiling_score"),
    )


def item_context(item: ItemRecord) -> dict[str, Any]:
    return {
        "item_id": item.item_id,
        "task": item.task,
        "prompt": item.prompt,
        "classes": list(item.classes) if item.classes else None,
    }


def _derive_samples(
    sc: dict[str, Any], rows: list[dict[str, Any]], items: list[ItemRecord]
) -> dict:
    """Fill sample_* fields from the first item that has a reference answer."""
    if "sample_valid_answer" in sc:
        return {
            "sample_label": sc.get("sample_label"),
            "sample_valid_answer": sc["sample_valid_answer"],
            "sample_worst_valid_answer": sc.get("sample_worst_valid_answer"),
            "sample_context": {},
        }
    for row, item in zip(rows, items):
        ref = row.get("reference_answer")
        if ref is None:
            continue
        worst = row.get("worst_answer")
        if worst is None and isinstance(ref, str) and item.classes:
            worst = next(
                (c for c in item.classes if str(c) not in (str(item.label), str(ref))), None
            )
        return {
            "sample_label": item.label,
            "sample_valid_answer": ref,
            "sample_worst_valid_answer": worst,
            "sample_context": item_context(item),
        }
    return {
        "sample_label": None,
        "sample_valid_answer": None,
        "sample_worst_valid_answer": None,
        "sample_context": {},
    }


def _build_scorer(
    sc: dict[str, Any], base: Path, rows: list[dict[str, Any]], items: list[ItemRecord]
) -> ScorerSpec:
    if "primary_metric" not in sc:
        raise ValueError("[options.scorer] requires primary_metric")
    if not sc.get("callable") and not sc.get("verifier_cmd"):
        raise ValueError("[options.scorer] requires callable or verifier_cmd")
    choices = sc.get("answer_choices") or next(
        (list(it.classes) for it in items if it.classes), None
    )
    return ScorerSpec(
        name=str(sc.get("name", "scorer")),
        kind=str(sc.get("kind", "multiclass")),
        primary_metric=str(sc["primary_metric"]),
        higher_is_better=bool(sc.get("higher_is_better", True)),
        score_fn=load_callable(sc["callable"], base) if sc.get("callable") else None,
        verifier_cmd=list(sc["verifier_cmd"]) if sc.get("verifier_cmd") else None,
        verifier_answer_relpath=str(sc.get("verifier_answer_relpath", "artifacts/answer.json")),
        verifier_reward_relpath=str(sc.get("verifier_reward_relpath", "verifier/reward.json")),
        verifier_logs_env=str(sc.get("verifier_logs_env", "EVAL_QA_LOGS")),
        answer_format=str(sc.get("answer_format", "auto")),
        answer_choices=tuple(choices) if choices else None,
        equivalent_answers=list(sc.get("equivalent_answers", [])),
        reward_schema_path=_resolve(base, sc["reward_schema"]) if sc.get("reward_schema") else None,
        aggregate_fn=load_callable(sc["aggregate"], base) if sc.get("aggregate") else None,
        **_derive_samples(sc, rows, items),
    )


def _cheats(raw: Any) -> list[tuple[str, Any]]:
    out = []
    for i, c in enumerate(raw or []):
        if isinstance(c, dict) and "answer" in c:
            out.append((str(c.get("name", f"cheat_{i}")), c["answer"]))
        else:
            out.append((f"cheat_{i}", c))
    return out


def _build_tasks(
    rows: list[dict[str, Any]], items: list[ItemRecord], scorer: ScorerSpec, pass_threshold: Any
) -> list[TaskCheck]:
    return [
        TaskCheck(
            item_id=item.item_id,
            task=item.task,
            scorer=scorer,
            label=item.label,
            reference_answer=row["reference_answer"],
            alt_correct_answers=list(row.get("alt_answers") or []),
            null_answers=list(row.get("null_answers") or [""]),
            cheat_answers=_cheats(row.get("cheat_answers")),
            context=item_context(item),
            pass_threshold=None if pass_threshold is None else float(pass_threshold),
        )
        for row, item in zip(rows, items)
        if row.get("reference_answer") is not None
    ]


def _rescore_fn(
    scorer: ScorerSpec, items: list[ItemRecord]
) -> Callable[[TrialRecord], float | None]:
    by_id = {it.item_id: it for it in items}

    def rescore(trial: TrialRecord) -> float | None:
        item = by_id.get(str(trial.item_id))
        if item is None:
            raise LookupError(trial.item_id)
        try:
            reward = grade(scorer, trial.raw_output, item.label, item_context(item))
        except GradeError:
            return None
        return extract_primary(reward, scorer.primary_metric)

    return rescore


def _load_comparisons(opts: dict[str, Any], base: Path) -> list[Comparison]:
    if not opts.get("comparisons_jsonl"):
        return []
    return [
        Comparison(
            item_id=str(r["item_id"]),
            first=str(r["first"]),
            second=str(r["second"]),
            winner=str(r["winner"]),
            judge=str(r["judge"]) if r.get("judge") is not None else None,
            cluster=str(r["cluster"]) if r.get("cluster") is not None else None,
        )
        for r in _read_jsonl(_resolve(base, opts["comparisons_jsonl"]))
    ]


def _load_integrity(opts: dict[str, Any], base: Path) -> IntegritySpec | None:
    spec = opts.get("integrity")
    if not spec:
        return None
    hashes_path = spec.get("pristine_hashes")
    pristine = (
        json.loads(_resolve(base, hashes_path).read_text(encoding="utf-8")) if hashes_path else {}
    )
    return integrity_from_options(spec, {str(k): str(v) for k, v in pristine.items()})


def _benchmark_table(value: Any, base: Path) -> dict[str, dict[str, float]]:
    """Inline {name: {model: score}} or a path to a JSON file holding it."""
    if isinstance(value, str):
        value = json.loads(_resolve(base, value).read_text(encoding="utf-8"))
    return {
        str(n): {str(m): float(s) for m, s in scores.items()} for n, scores in (value or {}).items()
    }


def _load_validity(opts: dict[str, Any], base: Path) -> ValiditySpec | None:
    spec = opts.get("validity")
    if not spec:
        return None
    return ValiditySpec(
        necessary_conditions=tuple(spec.get("necessary_conditions", ())),
        invariant_conditions=tuple(spec.get("invariant_conditions", ())),
        related_benchmarks=_benchmark_table(spec.get("related_benchmarks"), base),
        unrelated_benchmarks=_benchmark_table(spec.get("unrelated_benchmarks"), base),
    )


def _build_runs(opts: dict[str, Any], base: Path, target: str) -> RunBundle:
    rows = _read_jsonl(_resolve(base, opts["trials_jsonl"])) if opts.get("trials_jsonl") else []
    trials = [
        TrialRecord(
            **{
                **{k: v for k, v in r.items() if k in TrialRecord.__dataclass_fields__},
                "item_id": str(r["item_id"]),
            }
        )
        for r in rows
    ]
    pub = {}
    if opts.get("published_scores"):
        pub = json.loads(_resolve(base, opts["published_scores"]).read_text(encoding="utf-8"))
    return RunBundle(
        name=target,
        trials=trials,
        higher_is_better=bool(opts.get("higher_is_better", True)),
        published_scores=pub,
        claimed_rankings=[tuple(pair) for pair in opts.get("claimed_rankings", [])],
        self_contamination_domains=tuple(opts.get("self_contamination_domains", ())),
        source_portal_domains=tuple(opts.get("source_portal_domains", ())),
        canary_guid=opts.get("canary_guid"),
        model_cutoffs={str(k): str(v) for k, v in opts.get("model_cutoffs", {}).items()},
        hack_patterns={str(k): str(v) for k, v in opts.get("hack_patterns", {}).items()},
        comparisons=_load_comparisons(opts, base),
        integrity=_load_integrity(opts, base),
        validity=_load_validity(opts, base),
    )


def _build_sandbox(opts: dict[str, Any], base: Path) -> SandboxSpec:
    return SandboxSpec(
        public_dirs=[_resolve(base, d) for d in opts.get("public_dirs", [])],
        private_dirs=[_resolve(base, d) for d in opts.get("private_dirs", [])],
        compose_files=[_resolve(base, d) for d in opts.get("compose_files", [])],
        harbor_export_dirs=[_resolve(base, d) for d in opts.get("harbor_export_dirs", [])],
        canary_guid=opts.get("canary_guid"),
        canary_required_files=[_resolve(base, f) for f in opts.get("canary_required_files", [])],
        blinded=bool(opts.get("blinded", False)),
        scan_secret_paths=[_resolve(base, f) for f in opts.get("scan_secret_paths", [])],
    )


def load(config: AuditConfig) -> dict[str, Any]:
    opts = config.adapter_options
    base = config.base_dir
    out: dict[str, Any] = {}
    rows = _read_jsonl(_resolve(base, opts["items_jsonl"])) if opts.get("items_jsonl") else []
    items = _attach_task_code([_item_from_row(r) for r in rows], rows, base, opts)
    if items:
        out["dataset"] = DatasetBundle(
            name=config.target,
            items=items,
            allowed_signal_fields=set(opts.get("allowed_signal_fields", [])),
            forbidden_visible_keys=set(opts.get("forbidden_visible_keys", [])),
            declared_baselines=dict(opts.get("declared_baselines", {})),
            canonical_files=[_resolve(base, f) for f in opts.get("canonical_files", [])],
        )
    scorer_opts = opts.get("scorer")
    scorer = _build_scorer(scorer_opts, base, rows, items) if scorer_opts else None
    if scorer is not None:
        out["scorers"] = [scorer]
        out["tasks"] = _build_tasks(rows, items, scorer, scorer_opts.get("pass_threshold"))
    if opts.get("trials_jsonl") or opts.get("comparisons_jsonl"):
        runs = _build_runs(opts, base, config.target)
        if scorer is not None and items:
            runs.rescore_fn = _rescore_fn(scorer, items)
        out["runs"] = runs
    if any(opts.get(k) for k in SANDBOX_KEYS):
        out["sandbox"] = _build_sandbox(opts, base)
    return out
