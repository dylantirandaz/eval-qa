"""eval-qa must catch every seeded defect, stay silent on clean controls, and hold its null FP rate."""

from __future__ import annotations

from eval_qa import cli
from eval_qa.selftest import run_selftest, selftest_passed


def test_seeded_defect_corpus_full_recall_and_no_false_positives():
    result = run_selftest(null_seeds=60)
    assert result["missed"] == []
    assert result["clean_false_positives"] == []
    assert result["null_false_positive_rate"] <= result["alpha"]
    assert len(result["per_class"]) >= 12
    assert selftest_passed(result)


def test_selftest_cli_exit_code(tmp_path):
    assert cli.main(["selftest", "--null-seeds", "5", "--json-out", str(tmp_path / "s.json")]) == 0
