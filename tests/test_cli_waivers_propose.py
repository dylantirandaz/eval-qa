"""Tests for CLI commands, JSON/Markdown/SARIF outputs, signed waivers, and remediation proposer."""

from __future__ import annotations

import json

from eval_qa import cli


def test_cli_init_check_waivers_sarif_and_propose(tmp_path):
    # Create a tiny generic JSONL dataset with an intentional split overlap
    items_path = tmp_path / "items.jsonl"
    items_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "item_id": "a",
                        "task": "t",
                        "prompt": "Is G1 essential in liver?",
                        "label": 1,
                        "split": "dev",
                        "kind": "binary",
                        "entities": {"gene": ["G1"]},
                    }
                ),
                json.dumps(
                    {
                        "item_id": "b",
                        "task": "t",
                        "prompt": "Is G1 essential in lung?",
                        "label": 1,
                        "split": "test",
                        "kind": "binary",
                        "entities": {"gene": ["G1"]},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # 1. `eval-qa init`
    starter = tmp_path / "starter.toml"
    assert cli.main(["init", "--out", str(starter)]) == 0
    assert starter.is_file()

    # 2. `eval-qa check` fails with exit code 1 on QA-SPLIT-001 and emits JSON + MD + SARIF
    cfg_path = tmp_path / "evalqa.toml"
    cfg_path.write_text(
        'target = "demo"\nadapter = "generic"\n\n[options]\nitems_jsonl = "items.jsonl"\n',
        encoding="utf-8",
    )
    rep_json = tmp_path / "report.json"
    rep_md = tmp_path / "report.md"
    rep_sarif = tmp_path / "report.sarif"
    rc = cli.main(
        [
            "check",
            "-c",
            str(cfg_path),
            "--json-out",
            str(rep_json),
            "--md-out",
            str(rep_md),
            "--sarif-out",
            str(rep_sarif),
        ]
    )
    assert rc == 1
    data = json.loads(rep_json.read_text(encoding="utf-8"))
    assert data["passed"] is False and data["summary"]["blockers"] == 1
    sarif = json.loads(rep_sarif.read_text(encoding="utf-8"))
    assert sarif["runs"][0]["results"][0]["ruleId"] == "QA-SPLIT-001"

    # 3. `eval-qa propose` generates deterministic remediation plan
    plan_md = tmp_path / "plan.md"
    assert cli.main(["propose", str(rep_json), "--out", str(plan_md)]) == 0
    assert "QA-SPLIT-001" in plan_md.read_text(encoding="utf-8")

    # 4. Signed waiver downgrades BLOCKER to logged DISCLOSURE and passes CI (exit 0)
    cfg_waived = tmp_path / "evalqa-waived.toml"
    cfg_waived.write_text(
        'target = "demo"\nadapter = "generic"\n\n[options]\nitems_jsonl = "items.jsonl"\n\n'
        '[[waivers]]\nrule_id = "QA-SPLIT-001"\nscope = "demo:gene"\nowner = "qa"\nreason = "Intentional paired test"\n',
        encoding="utf-8",
    )
    rep_waived = tmp_path / "report-waived.json"
    assert cli.main(["check", "-c", str(cfg_waived), "--json-out", str(rep_waived)]) == 0
    wdata = json.loads(rep_waived.read_text(encoding="utf-8"))
    assert wdata["passed"] is True
    assert wdata["summary"]["blockers"] == 0
    assert wdata["summary"]["disclosures"] == 1
    assert wdata["findings"][0]["waiver_reason"] == "Intentional paired test"
