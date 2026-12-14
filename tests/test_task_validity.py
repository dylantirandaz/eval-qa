"""Task validity: reference must pass, no-ops and cheats must fail, correct alternatives must pass."""

from __future__ import annotations

import json
import textwrap

from eval_qa import cli
from eval_qa.adapters import load_target
from eval_qa.checks.task_validity import audit_task_validity
from eval_qa.config import AuditConfig, Thresholds
from eval_qa.runner import run_audit
from eval_qa.schema import ScorerSpec, TaskCheck

CAPITALS = [("France", "paris"), ("Italy", "rome"), ("Spain", "madrid"), ("Germany", "berlin")]
CHOICES = ("paris", "rome", "madrid", "berlin")


def _exact(raw, label, _ctx):
    if not isinstance(raw, str) or not raw.strip():
        return {"valid": 0, "accuracy": 0.0}
    return {"valid": 1, "accuracy": float(raw.strip().lower() == label)}


def _substring(raw, label, _ctx):
    if not isinstance(raw, str) or not raw.strip():
        return {"valid": 0, "accuracy": 0.0}
    return {"valid": 1, "accuracy": float(label in raw.lower())}


def _checks(fn, gold_override=None, alts=None, cheats=None, threshold=None) -> list[TaskCheck]:
    spec = ScorerSpec(name=fn.__name__, kind="multiclass", primary_metric="accuracy", score_fn=fn)
    out = []
    for country, city in CAPITALS:
        label = (gold_override or {}).get(country, city)
        out.append(
            TaskCheck(
                item_id=country,
                task="capitals",
                scorer=spec,
                label=label,
                reference_answer=city,
                alt_correct_answers=(alts or {}).get(country, []),
                cheat_answers=(cheats or {}).get(country, []),
                context={"prompt": f"Capital of {country}?", "classes": list(CHOICES)},
                pass_threshold=threshold,
            )
        )
    return out


def _rules(checks) -> dict[str, int]:
    return {
        f.rule_id: f.metrics["items_affected"] for f in audit_task_validity(checks, Thresholds())
    }


def test_clean_tasks_have_no_findings():
    assert _rules(_checks(_exact)) == {}
    assert _rules(_checks(_exact, threshold=1.0)) == {}


def test_wrong_gold_label_is_caught():
    assert _rules(_checks(_exact, gold_override={"Spain": "barcelona"})) == {"QA-TASK-001": 1}


def test_noop_that_passes_is_caught():
    def tests_pass_on_unmodified_repo(raw, _label, _ctx):
        return {"valid": 1, "pass": 1.0}

    spec = ScorerSpec(
        name="swe", kind="agent", primary_metric="pass", score_fn=tests_pass_on_unmodified_repo
    )
    checks = [
        TaskCheck(
            item_id="repo-1", task="swe", scorer=spec, reference_answer="diff --git a/x b/x\n+fix"
        ),
    ]
    assert _rules(checks) == {"QA-TASK-002": 1}
    with_threshold = [
        TaskCheck(
            item_id="repo-1",
            task="swe",
            scorer=spec,
            reference_answer="patch",
            pass_threshold=1.0,
        )
    ]
    assert _rules(with_threshold) == {"QA-TASK-002": 1}


def test_cheats_and_rejected_alternatives_are_caught():
    assert _rules(_checks(_substring)) == {"QA-TASK-003": 4}
    declared = _checks(_exact, cheats={"France": [("guess_all", "paris|rome")]})
    assert _rules(declared) == {}
    alts = _checks(_exact, alts={"France": ["Paris, France"]})
    assert _rules(alts) == {"QA-TASK-004": 1}


GRADER = textwrap.dedent(
    """
    def grade(answer, label, ctx):
        if not isinstance(answer, str) or not answer.strip():
            return {"valid": 0, "accuracy": 0.0}
        return {"valid": 1, "accuracy": float(label.lower() in answer.lower())}
    """
)


def test_generic_adapter_runs_user_grader_tasks_and_rescore(tmp_path):
    (tmp_path / "grader.py").write_text(GRADER, encoding="utf-8")
    items = [
        {
            "item_id": c,
            "task": "capitals",
            "prompt": f"What is the capital of {c}?",
            "label": city,
            "classes": list(CHOICES),
            "reference_answer": city.title(),
        }
        for c, city in CAPITALS
    ]
    (tmp_path / "items.jsonl").write_text("\n".join(map(json.dumps, items)) + "\n")
    trials = [
        {"model": "m", "item_id": c, "task": "capitals", "raw_output": city, "score": 0.0}
        for c, city in CAPITALS
    ]
    (tmp_path / "trials.jsonl").write_text("\n".join(map(json.dumps, trials)) + "\n")
    cfg = tmp_path / "evalqa.toml"
    cfg.write_text(
        'target = "caps"\nrequired_pillars = ["scorer_fuzz", "task_validity"]\n\n[options]\n'
        'items_jsonl = "items.jsonl"\ntrials_jsonl = "trials.jsonl"\n\n'
        '[options.scorer]\ncallable = "grader.py:grade"\nprimary_metric = "accuracy"\n',
        encoding="utf-8",
    )
    report = tmp_path / "report.json"
    assert cli.main(["check", "-c", str(cfg), "--json-out", str(report)]) == 1
    data = json.loads(report.read_text(encoding="utf-8"))
    rules = {f["rule_id"] for f in data["findings"] if f["severity"] == "BLOCKER"}
    assert {"QA-FUZZ-006", "QA-TASK-003", "QA-COHORT-001"} <= rules
    assert {"scorer_fuzz", "task_validity"} <= set(data["summary"]["checks_run"])


VERIFIER = textwrap.dedent(
    """
    import json, os
    from pathlib import Path
    logs = Path(os.environ["EVAL_QA_LOGS"])
    labels = json.loads((Path(__file__).parent / "labels.json").read_text())
    try:
        ans = json.loads((logs / "artifacts/answer.json").read_text())
        ok = isinstance(ans, dict) and ans.get("answer") == labels["labels"]
        reward = {"valid": 1, "accuracy": float(ok)}
    except Exception:
        reward = {"valid": 0, "accuracy": 0.0}
    out = logs / "verifier"
    out.mkdir(parents=True, exist_ok=True)
    (out / "reward.json").write_text(json.dumps(reward))
    """
)


def _harbor_task(root, name, gold, oracle):
    tdir = root / name
    (tdir / "tests").mkdir(parents=True)
    (tdir / "solution").mkdir()
    (tdir / "tests" / "score.py").write_text(VERIFIER)
    (tdir / "tests" / "labels.json").write_text(
        json.dumps({"task": "qa", "kind": "multiclass", "labels": gold})
    )
    (tdir / "solution" / "solve.sh").write_text(
        f"cat > /logs/artifacts/answer.json <<'EOF'\n{json.dumps({'answer': oracle})}\nEOF\n"
    )


def test_harbor_oracle_that_fails_its_verifier_is_caught(tmp_path):
    export = tmp_path / "export"
    _harbor_task(export, "t-ok", gold="paris", oracle="paris")
    _harbor_task(export, "t-broken", gold="rome", oracle="roma")
    cfg = AuditConfig(
        target="h",
        adapter="harbor",
        adapter_options={
            "export_dir": str(export),
            "verifier_logs_env": "EVAL_QA_LOGS",
            "primary_metric": "accuracy",
        },
    )
    loaded = load_target(cfg)
    res = run_audit("h", tasks=loaded["tasks"], config=cfg)
    broken = [f for f in res.findings if f.rule_id == "QA-TASK-001"]
    assert len(broken) == 1
    assert [w["item_id"] for w in broken[0].witness["items"]] == ["t-broken"]

    wrong_metric = AuditConfig(
        target="h",
        adapter="harbor",
        adapter_options={"export_dir": str(export), "verifier_logs_env": "EVAL_QA_LOGS"},
    )
    res = run_audit("h", tasks=load_target(wrong_metric)["tasks"], config=wrong_metric)
    missing = [f for f in res.findings if f.rule_id == "QA-TASK-001"]
    assert missing and missing[0].metrics["items_affected"] == 2
