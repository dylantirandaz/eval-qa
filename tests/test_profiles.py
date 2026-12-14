"""Eval-type profiles: default required pillars, coverage reporting, and starter configs."""

from __future__ import annotations

import pytest

from eval_qa import cli
from eval_qa.config import PILLARS, AuditConfig, load_config
from eval_qa.profiles import PROFILES, coverage
from eval_qa.runner import run_audit
from eval_qa.schema import DatasetBundle, ItemRecord


@pytest.mark.parametrize("eval_type", sorted(PROFILES))
def test_profiles_reference_real_pillars(eval_type):
    profile = PROFILES[eval_type]
    assert set(profile.required_pillars) <= set(PILLARS)
    assert all(set(ec.pillars) <= set(PILLARS) for ec in profile.error_classes)
    assert profile.error_classes


@pytest.mark.parametrize("eval_type", sorted(PROFILES))
def test_init_type_writes_loadable_config(tmp_path, eval_type):
    out = tmp_path / "evalqa.toml"
    assert cli.main(["init", "--out", str(out), "--type", eval_type]) == 0
    cfg = load_config(out)
    assert cfg.eval_type == eval_type
    assert cfg.required_pillars == PROFILES[eval_type].required_pillars
    assert set(cfg.pillars) == set(PILLARS)


def test_explicit_required_pillars_override_profile(tmp_path):
    out = tmp_path / "evalqa.toml"
    out.write_text('eval_type = "mcq"\nrequired_pillars = ["shortcuts"]\n', encoding="utf-8")
    assert load_config(out).required_pillars == ("shortcuts",)


def test_unknown_eval_type_is_rejected(tmp_path):
    out = tmp_path / "evalqa.toml"
    out.write_text('eval_type = "vibes"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown eval_type"):
        load_config(out)


def test_coverage_marks_checked_classes_and_explains_the_rest():
    rows = {
        r["error_class"]: r for r in coverage("mcq", ["data_hygiene"], {"scorer_fuzz": "no scorer"})
    }
    assert rows["duplicate_or_mislabeled_items"]["checked"]
    assert rows["train_test_overlap"]["checked"]  # data_hygiene covers it too
    missing = rows["grader_accepts_wrong_answers"]
    assert not missing["checked"]
    assert missing["reasons"] == {"scorer_fuzz": "no scorer"}
    assert "scorer" in missing["needs"]


def test_report_carries_coverage_for_typed_config():
    items = [
        ItemRecord(f"q{i}", "t", "test", "multiclass", prompt=f"question number {i}?", label="A")
        for i in range(30)
    ]
    cfg = AuditConfig(target="t", eval_type="pairwise", required_pillars=())
    report = run_audit("t", dataset=DatasetBundle("d", items), config=cfg)
    rows = {r["error_class"]: r["checked"] for r in report.metadata["coverage"]}
    assert rows["duplicate_or_mislabeled_items"] is True
    assert rows["judge_position_bias"] is False
