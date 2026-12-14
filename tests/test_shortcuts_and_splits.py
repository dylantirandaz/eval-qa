"""Pillars 2 & 3 proofs: 0% FP on clean datasets, 100% catch on shortcuts, splits, leakage & sandbox bugs."""

from __future__ import annotations

import numpy as np

from eval_qa.checks.shortcuts import audit_shortcuts_and_selection
from eval_qa.checks.splits_leakage import audit_splits_and_leakage
from eval_qa.config import Thresholds
from eval_qa.schema import DatasetBundle, ItemRecord, SandboxSpec


def test_clean_balanced_dataset_has_zero_shortcut_or_split_false_positives():
    rng = np.random.default_rng(42)
    items = []
    for split, n in (("dev", 200), ("test", 200)):
        for i in range(n):
            label = "increased" if i % 2 == 0 else "decreased"
            param = f"PARAM_{i // 2 % 10}"  # exact 1:1 per parameter
            items.append(
                ItemRecord(
                    item_id=f"{split}-{i}",
                    task="direction",
                    split=split,
                    kind="multiclass",
                    prompt=f"Predict direction for gene {split}_G{i} on {param}.",
                    visible_metadata={
                        "parameter": param,
                        "center": f"C{int(rng.integers(0, 4))}",
                        "noise_num": float(rng.normal(0, 1)),
                        "gene_id": f"{split}_G{i}",
                    },
                    entities={"gene": [f"{split}_G{i}"]},
                    cluster=f"{split}_G{i}",
                    label=label,
                    classes=("increased", "decreased"),
                )
            )
    ds = DatasetBundle(name="clean_ds", items=items, allowed_signal_fields={"gene_id"})
    assert audit_shortcuts_and_selection(ds, Thresholds()) == []
    assert audit_splits_and_leakage(ds, None, Thresholds()) == []


def test_catches_metadata_shortcuts_spikiness_and_weak_reference_baseline():
    rng = np.random.default_rng(7)
    # 1. Mouse-style parameter shortcut + Yeast-style numeric shortcut
    items = []
    for split, n in (("dev", 150), ("test", 200)):
        for i in range(n):
            param = "P_INC" if i % 2 == 0 else "P_DEC"
            # 85% skewed per parameter -> strong out-of-sample shortcut
            is_inc = (param == "P_INC") ^ (rng.random() < 0.15)
            items.append(
                ItemRecord(
                    item_id=f"m-{split}-{i}",
                    task="ko_dir",
                    split=split,
                    kind="multiclass",
                    visible_metadata={
                        "parameter_stable_id": param,
                        "score_x": 1.0 if is_inc else -1.0,
                    },
                    entities={"gene": [f"{split}_g{i}"]},
                    cluster=f"{split}_g{i}",
                    label="increased" if is_inc else "decreased",
                    classes=("increased", "decreased"),
                )
            )
    # 2. RNAKnowledgeBench-style spiky ts_celltype + weak reference beaten by uniform 1/K
    for i in range(50):
        # 5 categories; ground truth is 0.96 on one category, reference_tv = 0.88 > uniform_tv = 0.76
        gt = {f"c{k}": (0.96 if k == 0 else 0.01) for k in range(5)}
        items.append(
            ItemRecord(
                item_id=f"ts-{i}",
                task="ts_celltype",
                split="test",
                kind="distribution",
                label=gt,
                reference_score=0.88,
                cluster=f"gene_{i}",
            )
        )
    ds = DatasetBundle(
        name="leaky_ds",
        items=items,
        declared_baselines={
            "drug_to_lines": {
                "tissue_sensitivity": {"value": 0.609, "chance": 0.5, "is_confound": True}
            }
        },
    )
    findings = audit_shortcuts_and_selection(ds, Thresholds())
    rules = {f.rule_id for f in findings}
    assert {"QA-SHORTCUT-001", "QA-SHORTCUT-002", "QA-SHORTCUT-003", "QA-SHORTCUT-004"} <= rules


def test_regression_shortcuts_zero_fp_and_true_positive():
    rng = np.random.default_rng(11)
    # Clean numeric target independent of metadata -> 0 findings
    clean_items = [
        ItemRecord(
            item_id=f"c-{sp}-{i}",
            task="reg_clean",
            split=sp,
            kind="continuous",
            visible_metadata={"batch": f"B{i % 4}", "noise": float(rng.normal(0, 1))},
            cluster=f"c-{sp}-{i}",
            label=float(rng.normal(0, 1)),
        )
        for sp in ("dev", "test")
        for i in range(100)
    ]
    assert (
        audit_shortcuts_and_selection(
            DatasetBundle(name="clean_reg", items=clean_items), Thresholds()
        )
        == []
    )

    # Leaky numeric target correlated with batch metadata -> catches QA-SHORTCUT-001
    leaky_items = [
        ItemRecord(
            item_id=f"l-{sp}-{i}",
            task="reg_leaky",
            split=sp,
            kind="continuous",
            visible_metadata={"batch": "HIGH" if i % 2 == 0 else "LOW"},
            cluster=f"l-{sp}-{i}",
            label=(2.0 if i % 2 == 0 else -2.0) + float(rng.normal(0, 0.3)),
        )
        for sp in ("dev", "test")
        for i in range(100)
    ]
    findings = audit_shortcuts_and_selection(
        DatasetBundle(name="leaky_reg", items=leaky_items), Thresholds()
    )
    assert any(f.rule_id == "QA-SHORTCUT-001" for f in findings)


def test_catches_splits_leakage_blinding_sandbox_oracle_canary_and_secrets(tmp_path):
    pub = tmp_path / "public"
    pub.mkdir()
    (pub / "answers.jsonl").write_text("{}\n")
    compose = tmp_path / "docker-compose.yml"
    compose.write_text("services:\n  web:\n    image: nginx\n    ports:\n      - '8080:80'\n")
    canonical = tmp_path / "items.jsonl"
    canonical.write_bytes(b'{"item_id": "1"}\r\n')
    canary_doc = tmp_path / "manifest.json"
    canary_doc.write_text('{"items": []}\n')
    secret_log = tmp_path / "run.log"
    secret_log.write_text("Authorization: Bearer sk-ant-api03-abcdefghijklmnopqrstuvwxyz123456\n")

    items = [
        ItemRecord(
            item_id="i1",
            task="t1",
            split="dev",
            kind="binary",
            prompt="Compound idasanutlin on ACH-000001",
            visible_metadata={"label": "kills"},
            entities={"cell_line": ["ACH-000001"]},
        ),
        ItemRecord(
            item_id="i2",
            task="t1",
            split="test",
            kind="binary",
            prompt="Compound drug2 on ACH-000001",
            visible_metadata={},
            entities={"cell_line": ["ACH-000001"]},
        ),
    ]
    ds = DatasetBundle(
        name="bad_splits",
        items=items,
        forbidden_visible_keys={"label"},
        cross_split_similarities=[("drug", "d1", "d2", 0.72, 0.50)],
        canonical_files=[canonical],
    )
    sandbox = SandboxSpec(
        public_dirs=[pub],
        compose_files=[compose],
        canary_guid="CANARY-GUID-123",
        canary_required_files=[canary_doc],
        blinded=True,
        real_identifiers={"idasanutlin", "ACH-000001"},
        submit_fn=lambda tok: (200, "accepted") if tok == "FLAG{ok}" else (400, "wrong"),
        valid_submit_token="FLAG{ok}",
        invalid_submit_token="FLAG{bad}",
        scan_secret_paths=[secret_log],
    )
    findings = audit_splits_and_leakage(ds, sandbox, Thresholds())
    rules = {f.rule_id for f in findings}
    assert {
        "QA-SPLIT-001",
        "QA-SPLIT-002",
        "QA-LEAK-001",
        "QA-LEAK-002",
        "QA-SANDBOX-001",
        "QA-SANDBOX-002",
        "QA-SANDBOX-003",
        "QA-SANDBOX-004",
        "QA-PROV-002",
    } <= rules
