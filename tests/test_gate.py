"""The gate must never report a vacuous PASS."""

from __future__ import annotations

import pytest

from eval_qa import cli
from eval_qa.config import AuditConfig, load_config
from eval_qa.runner import run_audit
from eval_qa.schema import DatasetBundle, ItemRecord


def test_empty_starter_project_fails_instead_of_vacuously_passing(tmp_path):
    cfg = tmp_path / "evalqa.toml"
    assert cli.main(["init", "--out", str(cfg)]) == 0
    assert cli.main(["check", "-c", str(cfg)]) == 1


def test_no_checks_executed_is_a_blocker():
    res = run_audit("empty", config=AuditConfig(target="empty"))
    assert not res.passed
    assert {f.rule_id for f in res.blockers} == {"QA-GATE-001"}
    assert "scorer_fuzz" in res.metadata["skipped_pillars"]


def test_required_pillar_skipped_is_a_blocker_but_optional_skip_is_not():
    items = [ItemRecord(item_id=f"i{i}", task="t", split="test", kind="binary") for i in range(3)]
    ds = DatasetBundle(name="d", items=items)
    optional = run_audit("d", dataset=ds, config=AuditConfig(target="d"))
    assert optional.passed

    required = run_audit(
        "d", dataset=ds, config=AuditConfig(target="d", required_pillars=("scorer_fuzz",))
    )
    assert not required.passed
    assert [f.scope for f in required.blockers] == ["scorer_fuzz"]


def test_shortcuts_pillar_runs_in_data_free_mode_when_declared_baselines_present():
    ds = DatasetBundle(
        name="ci-only",
        items=[],
        declared_baselines={
            "drug_to_lines": {
                "tissue_sensitivity": {"value": 0.609, "chance": 0.5, "is_confound": True}
            }
        },
    )
    res = run_audit(
        "ci-only",
        dataset=ds,
        config=AuditConfig(
            target="ci-only", pillars=("shortcuts",), required_pillars=("shortcuts",)
        ),
    )
    assert "shortcuts" in res.checks_run
    assert {f.rule_id for f in res.blockers} == {"QA-SHORTCUT-004"}


def test_config_rejects_unknown_or_unselected_pillars(tmp_path):
    bad = tmp_path / "bad.toml"
    bad.write_text('pillars = ["shortcutz"]\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown pillar"):
        load_config(bad)
    bad.write_text(
        'pillars = ["shortcuts"]\nrequired_pillars = ["scorer_fuzz"]\n', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="not listed"):
        load_config(bad)
