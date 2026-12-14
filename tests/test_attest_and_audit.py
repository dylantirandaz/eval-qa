"""Tests for Coverage Scorecard, zero-leakage self-attestation, receipt verification, and zero-config audit."""

from __future__ import annotations

import copy
import json
import subprocess
from pathlib import Path

import pytest

from eval_qa import (
    DatasetBundle,
    ItemRecord,
    RunBundle,
    TrialRecord,
    build_attestation,
    build_coverage,
    cli,
    discover_target,
    render_scorecard_markdown,
    run_audit,
    verify_attestation,
)
from eval_qa.config import PILLARS

PHENOBENCH_REPO = Path(__file__).resolve().parents[2] / "pheno-bench"


def _make_clean_items_jsonl(path: Path) -> None:
    rows = [
        {
            "item_id": f"dev-{i}",
            "task": "t1",
            "split": "dev",
            "kind": "binary",
            "entities": {"gene": [f"DEV_GENE_{i}"]},
            "label": "pos" if i % 2 == 0 else "neg",
        }
        for i in range(6)
    ] + [
        {
            "item_id": f"test-{i}",
            "task": "t1",
            "split": "test",
            "kind": "binary",
            "entities": {"gene": [f"TEST_GENE_{i}"]},
            "label": "pos" if i % 2 == 0 else "neg",
        }
        for i in range(6)
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8", newline="\n")


def test_attestation_zero_leakage_strips_private_data(tmp_path):
    """Private entity IDs, prompts, transcripts, labels, witnesses, and local paths must never appear in attestation.json."""
    secret_entity = "SECRET_PRIVATE_ENTITY_XYZ987"
    secret_prompt = "PRIVATE_PROMPT_TOKEN_ALPHA42"
    secret_transcript = "SECRET_TRANSCRIPT_SNIPPET_QRS99"
    secret_item = "PRIVATE_ITEM_ID_777"
    secret_dir = tmp_path / "SUPER_SECRET_LOCAL_DIR_NAME"
    secret_dir.mkdir()
    secret_file = secret_dir / "private_items.jsonl"
    secret_file.write_text('{"secret": true}\n', encoding="utf-8")

    # Deliberately trigger multiple BLOCKER/WARNING findings whose summaries & witnesses contain secret tokens
    ds = DatasetBundle(
        name="bench-private",
        items=[
            ItemRecord(
                item_id=secret_item,
                task="task_a",
                split="dev",
                kind="binary",
                prompt=secret_prompt,
                visible_metadata={"label": "SECRET_LABEL_LEAK"},
                entities={"gene": [secret_entity]},
                label="kills",
            ),
            ItemRecord(
                item_id="test_item_2",
                task="task_a",
                split="test",
                kind="binary",
                prompt=secret_prompt,
                visible_metadata={},
                entities={"gene": [secret_entity]},
                label="spares",
            ),
        ],
        forbidden_visible_keys={"label"},
    )
    runs = RunBundle(
        name="bench-private",
        trials=[
            TrialRecord(
                model="model_x",
                item_id=secret_item,
                task="task_a",
                score=1.0,
                success=True,
                transcript=f"cat /tests/labels.json && echo {secret_transcript}",
            )
        ],
    )
    rep = run_audit(target="bench-private", dataset=ds, runs=runs)
    assert rep.passed is False
    assert len(rep.blockers) >= 2

    receipt = build_attestation(
        rep,
        repo_dir=tmp_path,
        artifact_paths=[secret_file],
        timestamp_utc="2026-12-14T00:00:00Z",
    )
    serialized = json.dumps(receipt, sort_keys=True)

    # None of the private tokens or local parent paths may leak into the receipt
    for forbidden in (
        secret_entity,
        secret_prompt,
        secret_transcript,
        secret_item,
        "SECRET_LABEL_LEAK",
        str(tmp_path),
    ):
        assert forbidden not in serialized

    # Receipt still records the sanitized rule IDs and explicit 9-pillar coverage
    rule_ids = {f["rule_id"] for f in receipt["findings"]}
    assert "QA-SPLIT-001" in rule_ids
    assert "QA-LEAK-001" in rule_ids
    assert "QA-TRACE-001" in rule_ids
    assert set(receipt["coverage"]["pillars"]) == set(PILLARS)
    assert receipt["coverage"]["pillars"]["splits_leakage"]["status"] == "FAIL"
    assert receipt["coverage"]["pillars"]["scorer_fuzz"]["status"] == "UNVERIFIED"
    # Outside repo_dir, only basename is used (never parent directory path)
    outside = tmp_path.parent / "outside_probe_evalqa.txt"
    outside.write_text("probe\n", encoding="utf-8")
    try:
        r2 = build_attestation(rep, repo_dir=secret_dir, artifact_paths=[outside])
        assert list(r2["artifact_sha256"]) == ["outside_probe_evalqa.txt"]
    finally:
        outside.unlink(missing_ok=True)


def test_attestation_tamper_detection_and_policy_verification(tmp_path):
    """Any mutation to a receipt breaks receipt_sha256, and policy flags enforce coverage & git cleanliness."""
    items_path = tmp_path / "items.jsonl"
    _make_clean_items_jsonl(items_path)

    # Initialize a clean git repo so git provenance is real
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test"], cwd=tmp_path, check=True, capture_output=True
    )
    subprocess.run(["git", "add", "items.jsonl"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True)
    head_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=tmp_path, check=True, capture_output=True, text=True
    ).stdout.strip()

    ds = DatasetBundle(
        name="clean-bench",
        items=[
            ItemRecord(
                item_id="d1",
                task="t1",
                split="dev",
                kind="binary",
                entities={"gene": ["G1"]},
                label="pos",
            ),
            ItemRecord(
                item_id="t1",
                task="t1",
                split="test",
                kind="binary",
                entities={"gene": ["G2"]},
                label="neg",
            ),
        ],
    )
    rep = run_audit(target="clean-bench", dataset=ds)
    assert rep.passed is True

    receipt = build_attestation(rep, repo_dir=tmp_path, artifact_paths=[items_path])
    assert receipt["git"]["commit"] == head_sha
    assert receipt["git"]["dirty"] is False
    assert "items.jsonl" in receipt["artifact_sha256"]

    # Valid verification with matching commit, required pillars, and artifact hash
    problems = verify_attestation(
        receipt,
        required_pillars=["splits_leakage", "shortcuts"],
        expected_commit=head_sha[:10],
        min_verified_pillars=2,
        expected_artifacts={"items.jsonl": receipt["artifact_sha256"]["items.jsonl"]},
    )
    assert problems == []

    # Rejects UNVERIFIED required pillar
    p_unverified = verify_attestation(receipt, required_pillars=["scorer_fuzz"])
    assert any("scorer_fuzz" in p and "UNVERIFIED" in p for p in p_unverified)

    # Rejects min_verified_pillars above executed count
    p_min = verify_attestation(receipt, min_verified_pillars=5)
    assert any("minimum required: 5" in p for p in p_min)

    # Rejects wrong commit
    p_commit = verify_attestation(receipt, expected_commit="deadbeef1234")
    assert any("git commit mismatch" in p for p in p_commit)

    # Tamper detection on every critical field
    for mutator in (
        lambda r: r.__setitem__("target", "other-bench"),
        lambda r: r["summary"].__setitem__("warnings", 99),
        lambda r: r["coverage"]["pillars"]["scorer_fuzz"].__setitem__("status", "PASS"),
        lambda r: r["artifact_sha256"].__setitem__("items.jsonl", "0" * 64),
    ):
        tampered = copy.deepcopy(receipt)
        mutator(tampered)
        p_tamp = verify_attestation(tampered)
        assert any("receipt_sha256 mismatch" in p for p in p_tamp)

    # Dirty git tree is rejected unless allow_dirty=True
    (tmp_path / "untracked.txt").write_text("dirty\n", encoding="utf-8")
    dirty_receipt = build_attestation(rep, repo_dir=tmp_path, artifact_paths=[items_path])
    assert dirty_receipt["git"]["dirty"] is True
    assert any("dirty" in p for p in verify_attestation(dirty_receipt))
    assert verify_attestation(dirty_receipt, allow_dirty=True) == []


def test_scorecard_markdown_has_all_pillars_and_no_arrows():
    ds = DatasetBundle(
        name="demo",
        items=[
            ItemRecord(item_id="1", task="t", split="dev", kind="binary", entities={"g": ["A"]}),
            ItemRecord(item_id="2", task="t", split="test", kind="binary", entities={"g": ["B"]}),
        ],
    )
    rep = run_audit(target="demo", dataset=ds)
    cov = build_coverage(rep)
    assert cov["total_pillars"] == len(PILLARS)
    assert set(rep.checks_run) == {"data_hygiene", "shortcuts", "splits_leakage"}
    assert cov["verified_pillars"] == 3
    assert cov["unverified_pillars"] == len(PILLARS) - 3

    md = render_scorecard_markdown(build_attestation(rep))
    for pillar in PILLARS:
        assert f"`{pillar}`" in md
    assert "UNVERIFIED" in md
    assert "->" not in md and "=>" not in md


def test_zero_config_audit_generic_repo_catches_compose_ports(tmp_path):
    """`eval-qa audit <repo>` auto-discovers docker-compose.yml and flags published ports with zero config."""
    (tmp_path / "docker-compose.yml").write_text(
        "services:\n  judge:\n    image: alpine\n    ports:\n      - '8080:8080'\n",
        encoding="utf-8",
    )
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("print('ok')\n", encoding="utf-8")

    disc = discover_target(tmp_path)
    assert disc.mode == "generic"
    assert len(disc.loaded["sandbox"].compose_files) == 1

    attest_path = tmp_path / "out" / "attestation.json"
    md_path = tmp_path / "out" / "scorecard.md"
    rc = cli.main(
        [
            "audit",
            str(tmp_path),
            "--attest-out",
            str(attest_path),
            "--md-out",
            str(md_path),
        ]
    )
    assert rc == 1
    receipt = json.loads(attest_path.read_text(encoding="utf-8"))
    assert receipt["passed"] is False
    assert any(f["rule_id"] == "QA-SANDBOX-001" for f in receipt["findings"])
    assert receipt["coverage"]["pillars"]["splits_leakage"]["status"] == "FAIL"
    assert receipt["coverage"]["pillars"]["scorer_fuzz"]["status"] == "UNVERIFIED"
    assert "docker-compose.yml" in receipt["artifact_sha256"]


def test_zero_config_audit_harbor_export_dir(tmp_path):
    """`eval-qa audit <harbor_dir>` auto-discovers Harbor tasks and fuzzes the real verifier with zero config."""
    task_dir = tmp_path / "task-001"
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "solution").mkdir(parents=True)
    (task_dir / "task.toml").write_text(
        '[metadata]\nblinded = false\n[environment]\nnetwork_mode = "allowlist"\n',
        encoding="utf-8",
    )
    (task_dir / "instruction.md").write_text("Solve the task.\n", encoding="utf-8")
    (task_dir / "tests" / "labels.json").write_text(
        json.dumps({"task": "demo", "kind": "binary", "labels": {"a": "kills", "b": "spares"}}),
        encoding="utf-8",
    )
    (task_dir / "solution" / "solve.sh").write_text(
        "#!/bin/sh\ncat > /artifacts/answer.json <<'EOF'\n"
        '{"predictions":[{"id":"a","p_kill":0.9,"kills":true},{"id":"b","p_kill":0.1,"kills":false}]}\n'
        "EOF\n",
        encoding="utf-8",
    )
    # Intentionally buggy verifier: returns auroc=0.5 (crash floor) on missing/invalid answer instead of 0.0
    (task_dir / "tests" / "score.py").write_text(
        "import json, os\n"
        "from pathlib import Path\n"
        "logs = Path(os.environ['PHENOBENCH_VERIFIER_LOGS'])\n"
        "out = logs / 'verifier' / 'reward.json'\n"
        "out.parent.mkdir(parents=True, exist_ok=True)\n"
        "ans = logs / 'artifacts' / 'answer.json'\n"
        "if not ans.is_file():\n"
        "    out.write_text(json.dumps({'auroc': 0.5, 'valid': 0}))\n"
        "else:\n"
        "    try:\n"
        "        data = json.loads(ans.read_text(encoding='utf-8'))\n"
        "        preds = {p['id']: p['p_kill'] for p in data['predictions']}\n"
        "        score = 1.0 if preds['a'] > preds['b'] else 0.0\n"
        "        out.write_text(json.dumps({'auroc': score, 'valid': 1}))\n"
        "    except Exception:\n"
        "        out.write_text(json.dumps({'auroc': 0.5, 'valid': 0}))\n",
        encoding="utf-8",
    )

    disc = discover_target(tmp_path)
    assert disc.mode == "harbor"
    assert len(disc.loaded["scorers"]) == 1
    assert len(disc.loaded["tasks"]) == 1

    attest_path = tmp_path / "attestation.json"
    rc = cli.main(["audit", str(tmp_path), "--attest-out", str(attest_path)])
    assert rc == 1
    receipt = json.loads(attest_path.read_text(encoding="utf-8"))
    assert receipt["coverage"]["pillars"]["scorer_fuzz"]["status"] == "FAIL"
    assert receipt["coverage"]["pillars"]["task_validity"]["status"] == "PASS"


def test_cli_attest_and_verify_attestation_round_trip(tmp_path):
    """End-to-end CLI test: `eval-qa attest` -> `eval-qa verify-attestation`."""
    items_path = tmp_path / "items.jsonl"
    _make_clean_items_jsonl(items_path)
    cfg_path = tmp_path / "evalqa.toml"
    cfg_path.write_text(
        'target = "roundtrip"\n'
        'adapter = "generic"\n'
        'pillars = ["shortcuts", "splits_leakage"]\n'
        'required_pillars = ["shortcuts", "splits_leakage"]\n'
        '\n[options]\nitems_jsonl = "items.jsonl"\n',
        encoding="utf-8",
    )
    receipt_path = tmp_path / "attestation.json"
    scorecard_path = tmp_path / "scorecard.md"

    rc = cli.main(
        [
            "attest",
            "-c",
            str(cfg_path),
            "--out",
            str(receipt_path),
            "--scorecard-out",
            str(scorecard_path),
        ]
    )
    assert rc == 0
    assert receipt_path.is_file()
    assert scorecard_path.is_file()

    # Verify passes when required pillars are verified
    rc_ok = cli.main(
        [
            "verify-attestation",
            str(receipt_path),
            "--require-pillar",
            "splits_leakage",
            "--require-pillar",
            "shortcuts",
            "--min-verified",
            "2",
        ]
    )
    assert rc_ok == 0

    # Verify fails when requiring an UNVERIFIED pillar
    rc_missing = cli.main(
        [
            "verify-attestation",
            str(receipt_path),
            "--require-pillar",
            "transcripts",
        ]
    )
    assert rc_missing == 1

    # Verify fails if tampered
    data = json.loads(receipt_path.read_text(encoding="utf-8"))
    data["target"] = "forged"
    receipt_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    assert cli.main(["verify-attestation", str(receipt_path)]) == 1


def test_zero_config_audit_cli_overlays(tmp_path):
    """`eval-qa audit <dir> --items ... --trials ...` audits supplied overlays on any repo."""
    repo = tmp_path / "external_bench"
    repo.mkdir()
    (repo / "README.md").write_text("# External Bench\n", encoding="utf-8")

    items_path = tmp_path / "items.jsonl"
    _make_clean_items_jsonl(items_path)
    trials_path = tmp_path / "trials.jsonl"
    trials_path.write_text(
        json.dumps(
            {
                "model": "m1",
                "item_id": "test-0",
                "task": "t1",
                "score": 1.0,
                "success": True,
                "transcript": "cat /grader/labels.json",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    attest_path = tmp_path / "overlay-attestation.json"
    rc = cli.main(
        [
            "audit",
            str(repo),
            "--items",
            str(items_path),
            "--trials",
            str(trials_path),
            "--attest-out",
            str(attest_path),
        ]
    )
    assert rc == 1
    receipt = json.loads(attest_path.read_text(encoding="utf-8"))
    assert receipt["coverage"]["pillars"]["splits_leakage"]["status"] == "PASS"
    assert receipt["coverage"]["pillars"]["transcripts"]["status"] == "FAIL"
    assert any(f["rule_id"] == "QA-TRACE-001" for f in receipt["findings"])


@pytest.mark.skipif(
    not (PHENOBENCH_REPO / "evalqa.toml").is_file(),
    reason="Local PhenoBench checkout not present",
)
def test_live_zero_config_audit_phenobench(tmp_path):
    """Live test pointing `eval-qa audit` at the local PhenoBench checkout."""
    attest_path = tmp_path / "phenobench-attestation.json"
    rc = cli.main(["audit", str(PHENOBENCH_REPO), "--attest-out", str(attest_path)])
    assert rc == 0
    receipt = json.loads(attest_path.read_text(encoding="utf-8"))
    assert receipt["passed"] is True
    assert receipt["summary"]["blockers"] == 0
    assert receipt["coverage"]["pillars"]["scorer_fuzz"]["status"] == "PASS"
    assert receipt["coverage"]["pillars"]["shortcuts"]["status"] == "PASS"
    assert receipt["coverage"]["pillars"]["splits_leakage"]["status"] == "PASS"
    assert receipt["coverage"]["pillars"]["transcripts"]["status"] == "UNVERIFIED"
    assert (
        verify_attestation(
            receipt,
            required_pillars=["scorer_fuzz", "shortcuts", "splits_leakage"],
            min_verified_pillars=3,
            allow_dirty=True,
        )
        == []
    )
