"""Underspecified-task detection from test code, statement, codebase, and per-test results."""

from __future__ import annotations

import json
import random
import textwrap

from eval_qa.adapters import generic
from eval_qa.checks.task_spec import audit_task_spec, item_gaps
from eval_qa.config import AuditConfig, Thresholds
from eval_qa.schema import DatasetBundle, ItemRecord, RubricItem, RunBundle, Severity, TrialRecord
from eval_qa.test_analysis import scan_repo

TH = Thresholds()
REPO_CORE = textwrap.dedent(
    """
    class Parser:
        def parse(self, text):
            if not text:
                raise ValueError("invalid expression: empty input")
            return text.split()

    def add(a, b):
        return a + b
    """
)
STATEMENT = (
    "Add a `subtract(a, b)` function to `calc.core`. It must raise "
    "ValueError('cannot subtract None values') if either argument is None. Parser.parse "
    "should keep working on empty input."
)
GOOD_TEST = textwrap.dedent(
    """
    import pytest
    from calc.core import Parser, subtract

    def test_subtract(tmp_path):
        assert subtract(5, 3) == 2
        tokens = Parser().parse("1 + 2")
        tokens.append("x")
        with pytest.raises(ValueError, match="cannot subtract None values"):
            subtract(None, 1)
        with pytest.raises(ValueError, match="invalid expression: empty input"):
            Parser().parse("")
        out = open("out/report.txt", "w")
        out.write("ok")
    """
)
BAD_TEST = textwrap.dedent(
    """
    import pytest
    from calc import core

    def test_subtract():
        calc = core.Calculator(precision=2)
        assert calc.subtract_numbers(5, 3) == 2
        with pytest.raises(ValueError, match="Subtraction requires two numeric operands"):
            core.subtract(None, 1)
        assert open("/app/results/summary.csv").read()
    """
)


def _repo(tmp_path):
    pkg = tmp_path / "repo" / "calc"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "core.py").write_text(REPO_CORE)
    return scan_repo(tmp_path / "repo")


def _item(test, repo, item_id="t1") -> ItemRecord:
    return ItemRecord(
        item_id, "swe", "test", "agent", prompt=STATEMENT, test_sources={"tests/test_t.py": test},
        repo=repo,
    )  # fmt: skip


def test_well_specified_task_has_no_gaps(tmp_path):
    assert item_gaps(_item(GOOD_TEST, _repo(tmp_path))) == {}


def test_underspecified_task_reports_each_atomic_gap(tmp_path):
    gaps = item_gaps(_item(BAD_TEST, _repo(tmp_path)))
    assert set(gaps["QA-SPEC-001"]) == {"Calculator", "subtract_numbers"}
    assert gaps["QA-SPEC-002"] == ["Subtraction requires two numeric operands"]
    assert gaps["QA-SPEC-003"] == ["/app/results/summary.csv"]


def test_api_name_check_needs_the_codebase():
    item = _item(BAD_TEST, repo=None)
    assert "QA-SPEC-001" not in item_gaps(item)  # cannot tell project from third-party names
    assert "QA-SPEC-003" in item_gaps(item)


def test_non_python_tests_are_skipped(tmp_path):
    item = ItemRecord("t", "tb", "test", "agent", prompt="x", test_sources={"run.sh": "exit 1"})
    assert audit_task_spec(DatasetBundle("d", [item]), None, TH) == []


def _attempts(seed: int, broken_test: str | None) -> list[TrialRecord]:
    rng = random.Random(seed)
    trials = []
    for model in ("a", "b", "c"):
        for k in range(3):
            results = {f"t{j}": rng.random() < 0.95 for j in range(6)}
            if broken_test:
                results[broken_test] = False
            trials.append(
                TrialRecord(model=model, item_id="task", task="swe", trial_index=k,
                            score=float(all(results.values())), test_results=results)
            )  # fmt: skip
    return trials


def test_test_failed_by_near_correct_attempts_is_flagged():
    findings = audit_task_spec(None, RunBundle("r", _attempts(1, "t5")), TH)
    assert findings[0].rule_id == "QA-SPEC-004" and findings[0].severity == Severity.WARNING
    assert set(findings[0].witness["sample"][0]["tests"]) == {"t5"}


def test_scattered_failures_are_not_flagged():
    assert audit_task_spec(None, RunBundle("r", _attempts(2, None)), TH) == []


def test_generic_adapter_reads_tests_and_scans_repo(tmp_path):
    _repo(tmp_path)
    (tmp_path / "test_bad.py").write_text(BAD_TEST)
    row = {"item_id": "t1", "task": "swe", "kind": "agent", "prompt": STATEMENT, "label": None,
           "test_files": ["test_bad.py"], "repo_dir": "repo"}  # fmt: skip
    (tmp_path / "items.jsonl").write_text(json.dumps(row) + "\n")
    cfg = AuditConfig(target="t", base_dir=tmp_path, adapter_options={"items_jsonl": "items.jsonl"})
    dataset = generic.load(cfg)["dataset"]
    rules = {f.rule_id for f in audit_task_spec(dataset, None, TH)}
    assert rules == {"QA-SPEC-001", "QA-SPEC-002", "QA-SPEC-003"}


SOLUTION_PATCH = """diff --git a/pvcalc/humidity.py b/pvcalc/humidity.py
--- a/pvcalc/humidity.py
+++ b/pvcalc/humidity.py
@@ -1,3 +1,12 @@
 import numpy as np
+def rh_from_tdew(temp_air, temp_dew):
+    if temp_dew > temp_air:
+        raise ValueError("dew point cannot exceed air temperature")
+    return 100.0
+
+class Grid:
+    def isel(self, index):
+        return index
"""
TEST_PATCH = """diff --git a/tests/test_humidity.py b/tests/test_humidity.py
--- a/tests/test_humidity.py
+++ b/tests/test_humidity.py
@@ -1,2 +1,8 @@
 from pvcalc import humidity
+def test_rh(grid):
+    assert humidity.rh_from_tdew(20, 10) == 100.0
+    with pytest.raises(ValueError, match="dew point cannot exceed air temperature"):
+        humidity.rh_from_tdew(10, 20)
+    assert grid.isel(1) == 1
"""
TEST_FILE = (
    "import pytest\nfrom pvcalc import humidity\n\ndef test_existing(grid):\n    grid.isel(0)\n\n"
    "def test_rh(grid):\n    assert humidity.rh_from_tdew(20, 10) == 100.0\n"
    '    with pytest.raises(ValueError, match="dew point cannot exceed air temperature"):\n'
    "        humidity.rh_from_tdew(10, 20)\n    assert grid.isel(1) == 1\n"
)


def _swe_item(statement: str) -> ItemRecord:
    return ItemRecord("swe-1", "pv", "test", "agent", prompt=statement,
                      test_sources={"tests/test_humidity.py": TEST_FILE},
                      solution_patch=SOLUTION_PATCH, test_patch=TEST_PATCH)  # fmt: skip


def test_names_and_messages_only_the_solution_introduces_are_flagged():
    gaps = item_gaps(_swe_item("Implement a conversion from dew point to relative humidity."))
    assert gaps == {
        "QA-SPEC-005": ["rh_from_tdew"],  # isel is re-defined, but the old tests already use it
        "QA-SPEC-006": ["dew point cannot exceed air temperature"],
    }


def test_stated_names_and_messages_are_not_flagged():
    statement = (
        "Add rh_from_tdew(temp_air, temp_dew). Raise ValueError('dew point cannot exceed air "
        "temperature') when the dew point is higher."
    )
    assert item_gaps(_swe_item(statement)) == {}


def _item_with_tests(test_file: str, test_patch: str = TEST_PATCH) -> ItemRecord:
    return ItemRecord("swe-2", "pv", "test", "agent", prompt="Implement dew point conversion.",
                      test_sources={"tests/test_humidity.py": test_file},
                      solution_patch=SOLUTION_PATCH, test_patch=test_patch)  # fmt: skip


def test_names_behind_a_feature_check_are_not_flagged():
    guarded = (
        "from pvcalc import humidity\n\ndef test_rh():\n"
        "    try:\n        fn = humidity.rh_from_tdew\n    except AttributeError:\n        fn = None\n"
        "    assert hasattr(humidity, 'Grid')\n"
    )
    assert "QA-SPEC-005" not in item_gaps(_item_with_tests(guarded))


def test_generic_method_names_are_not_flagged():
    patch = SOLUTION_PATCH.replace("def rh_from_tdew", "def run").replace("class Grid", "class Job")
    item = ItemRecord("swe-3", "pv", "test", "agent", prompt="Implement dew point conversion.",
                      test_sources={"tests/test_humidity.py": "def test_x(job):\n    job.run()\n"},
                      solution_patch=patch, test_patch=TEST_PATCH)  # fmt: skip
    assert "QA-SPEC-005" not in item_gaps(item)


def test_messages_the_old_tests_already_assert_are_not_flagged():
    old_assert = (
        "import pytest\nfrom pvcalc import humidity\n\n"
        "def test_old():\n    with pytest.raises(ValueError, match='dew point cannot exceed air temperature'):\n"
        "        humidity.rh_from_tdew(10, 20)\n"
    )
    test_patch = (
        TEST_PATCH.replace(
            "+def test_rh(grid):\n",
            "+def test_rh(grid):\n+    pass\n",
        )
        + ' def test_old():\n     with pytest.raises(ValueError, match="dew point cannot exceed air temperature"):\n'
    )
    assert "QA-SPEC-006" not in item_gaps(_item_with_tests(old_assert, test_patch))


def test_attributes_the_test_assigns_and_hyphenated_statement_words_are_not_flagged():
    patch = SOLUTION_PATCH.replace("def rh_from_tdew", "def text_to_video").replace(
        "class Grid", "class Client"
    )
    tests = "def test_x(mock):\n    mock.isel = 3\n    assert mock.text_to_video() == 1\n"
    item = ItemRecord("swe-4", "pv", "test", "agent", prompt="Add text-to-video support.",
                      test_sources={"tests/test_humidity.py": tests},
                      solution_patch=patch, test_patch=TEST_PATCH)  # fmt: skip
    assert "QA-SPEC-005" not in item_gaps(item)


def _rubric_item(prompt, rubric, files=()):
    return ItemRecord("job-1", "jobs", "test", "agent", prompt=prompt,
                      visible_metadata={"files": list(files)},
                      rubric=tuple(RubricItem(t, w) for t, w in rubric))  # fmt: skip


def test_rubric_scoring_an_unnamed_deliverable_is_flagged():
    item = _rubric_item(
        "Deliver a corrected version of the billing data and an error log.",
        [("Does the response produce a corrected_billing_data.csv fixing all errors?", 8)],
    )
    assert item_gaps(item) == {"QA-SPEC-007": ["corrected_billing_data.csv"]}


def test_rubric_files_named_in_the_prompt_or_shipped_are_not_flagged():
    item = _rubric_item(
        'Write "report.xlsx" using cases.csv.',
        [("Does report.xlsx total the cases in cases.csv?", 5), ("Is notes.pdf cited?", 2)],
        files=["notes.pdf"],
    )
    assert item_gaps(item) == {}
