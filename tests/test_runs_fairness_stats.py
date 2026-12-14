"""Pillars 4, 5 & 6 proofs: 0% FP on clean runs, 100% catch on RNAKnowledgeBench & AdversaryBench bugs."""

from __future__ import annotations

import json

import numpy as np

from eval_qa.checks.cohorts_ceilings import audit_cohorts_and_ceilings
from eval_qa.checks.fairness_gaming import audit_fairness_and_gaming
from eval_qa.checks.stats_provenance import audit_stats_and_provenance
from eval_qa.config import Thresholds
from eval_qa.schema import RunBundle, TrialRecord


def test_clean_multi_model_run_bundle_has_zero_blockers_or_warnings():
    rng = np.random.default_rng(1)
    trials = []
    for m, base in (("model_a", 0.85), ("model_b", 0.65)):
        for i in range(40):
            for t_idx in range(3):
                sc = float(np.clip(base + rng.normal(0, 0.03), 0.0, 0.98))
                trials.append(
                    TrialRecord(
                        model=m,
                        item_id=f"item-{i}",
                        task="t1" if i < 20 else "t2",
                        dataset="d1" if i < 20 else "d2",
                        trial_index=t_idx,
                        valid=True,
                        score=sc,
                        higher_is_better=True,
                        reference_score=0.50,
                        ceiling_score=0.99,
                        cluster=f"c-{i}",
                        requested_model=m,
                        resolved_model=m,
                        git_commit="abc123",
                        git_dirty=False,
                        manifest_sha256="sha1",
                        scoring_version="v2",
                        timeout_sec=1800,
                        max_output_tokens=16384,
                        schema_enforced=True,
                        search_queries=3,
                    )
                )
    rb = RunBundle(
        name="clean_runs",
        trials=trials,
        higher_is_better=True,
        claimed_rankings=[("model_a", "model_b")],
    )
    th = Thresholds()
    all_findings = (
        audit_cohorts_and_ceilings(rb, th)
        + audit_fairness_and_gaming(rb, th)
        + audit_stats_and_provenance(rb, th)
    )
    gating = [f for f in all_findings if f.severity.value in ("BLOCKER", "WARNING")]
    assert gating == []
    assert {f.rule_id for f in all_findings} <= {"QA-STATS-006"}  # resolution disclosure only


def test_catches_rnaknowledgebench_and_adversarybench_run_defects():
    rng = np.random.default_rng(0)
    trials = []
    # Model A ("gemini_web"): 9 queries/item, opaque vertexaisearch URLs, misses 2 hard items, beats ceiling 20%
    # Model B ("fable_web"): 3 queries/item, 100% top-1 accuracy on spiky targets but softer probs (0.7 vs 0.9)
    # Model C ("gpt_web"): 40% exact uniform punts, 30% off-sum rescaled raw responses, self-contamination URL
    for i in range(40):
        gold = {"c0": 0.96, "c1": 0.02, "c2": 0.02}
        # Model A
        if i >= 2:  # misses items 0 and 1 (which are harder for peers!)
            pred_a = {"c0": 0.88, "c1": 0.06, "c2": 0.06}
            tv_a = 0.5 * sum(abs(pred_a[k] - gold[k]) for k in gold)  # 0.08
            trials.append(
                TrialRecord(
                    model="model_a",
                    item_id=f"item-{i}",
                    task="ts_celltype" if i < 20 else "temporal",
                    dataset="ts" if i < 20 else "embryo",
                    parsed_prediction=pred_a,
                    raw_output=json.dumps(pred_a),
                    score=tv_a,
                    higher_is_better=False,
                    reference_score=0.88 if i < 20 else 0.30,
                    ceiling_score=0.15 if i < 20 else 0.14,  # model_a (0.08) beats ceiling 0.15!
                    cluster=f"g-{i}",
                    scoring_version="v2",
                    timeout_sec=1800,
                    max_output_tokens=16384,
                    schema_enforced=True,
                    search_queries=9,
                    urls=["https://vertexaisearch.cloud.google.com/grounding-api-redirect/xyz"],
                    extra={"gold_distribution": gold},
                )
            )
        # Model B (better argmax 100%, worse unsharpened TV 0.24 vs A's 0.08; hits schema drop + dirty tree)
        pred_b = {"c0": 0.72, "c1": 0.14, "c2": 0.14}
        tv_b = 0.5 * sum(abs(pred_b[k] - gold[k]) for k in gold) + (0.40 if i < 2 else 0.0)
        trials.append(
            TrialRecord(
                model="model_b",
                item_id=f"item-{i}",
                task="ts_celltype" if i < 20 else "temporal",
                dataset="ts" if i < 20 else "embryo",
                parsed_prediction=pred_b,
                raw_output=json.dumps(pred_b),
                score=tv_b,
                higher_is_better=False,
                reference_score=0.88 if i < 20 else 0.30,
                ceiling_score=0.15 if i < 20 else 0.14,
                cluster=f"g-{i}",
                scoring_version="v1" if i == 0 else "v2",  # mixed scoring version!
                timeout_sec=3600 if i == 0 else 1800,  # mixed timeout!
                max_output_tokens=8192,  # unequal token cap!
                schema_enforced=(i >= 10),  # schema dropped on 25% of items!
                git_dirty=True,
                requested_model="claude-b",
                resolved_model="claude-fallback" if i == 0 else "claude-b",
                search_queries=3,
                urls=["https://www.immgen.org/gene/xyz"],
                extra={"gold_distribution": gold},
            )
        )
        # Model C (uniform punts + silent off-sum raw rescaling + self-contamination)
        is_punt = i < 16
        pred_c = (
            {"c0": 1 / 3, "c1": 1 / 3, "c2": 1 / 3}
            if is_punt
            else {"c0": 0.70, "c1": 0.15, "c2": 0.15}
        )
        raw_c = {"c0": 0.50, "c1": 0.10, "c2": 0.10} if i < 12 else pred_c  # sum=0.70!
        tv_c = 0.5 * sum(abs(pred_c[k] - gold[k]) for k in gold) + (0.40 if i < 2 else 0.0)
        trials.append(
            TrialRecord(
                model="model_c",
                item_id=f"item-{i}",
                task="ts_celltype" if i < 20 else "temporal",
                dataset="ts" if i < 20 else "embryo",
                parsed_prediction=pred_c,
                raw_output=json.dumps(raw_c),
                score=tv_c + float(rng.normal(0, 0.001)),
                higher_is_better=False,
                reference_score=0.88 if i < 20 else 0.30,
                ceiling_score=0.15 if i < 20 else 0.14,
                cluster=f"g-{i}",
                scoring_version="v2",
                timeout_sec=1800,
                max_output_tokens=16384,
                schema_enforced=True,
                search_queries=3,
                urls=["https://expression-recall-atlas.vercel.app/named/ts.json"] if i == 0 else [],
                extra={"gold_distribution": gold},
            )
        )

    # Also add one sparse task (only 2 items vs 20) to verify sparse-task weight warning
    for m in ("model_a", "model_b"):
        trials.append(
            TrialRecord(
                model=m,
                item_id="sparse-1",
                task="sparse_h2h",
                dataset="sparse",
                score=0.20,
                higher_is_better=False,
                scoring_version="v2",
                timeout_sec=1800,
            )
        )

    rb = RunBundle(
        name="buggy_runs",
        trials=trials,
        higher_is_better=False,
        published_scores={"model_a": 0.01},  # stale published score!
        claimed_rankings=[("model_c", "model_b")],  # reversed/unsupported ranking claim
        self_contamination_domains=("expression-recall-atlas.vercel.app",),
        source_portal_domains=("immgen.org",),
    )
    th = Thresholds()
    findings = (
        audit_cohorts_and_ceilings(rb, th)
        + audit_fairness_and_gaming(rb, th)
        + audit_stats_and_provenance(rb, th)
    )
    rules = {f.rule_id for f in findings}
    assert {
        "QA-COHORT-001",
        "QA-COHORT-002",
        "QA-COHORT-003",
        "QA-COHORT-004",
        "QA-CEILING-001",
        "QA-FAIR-001",
        "QA-FAIR-002",
        "QA-GAME-001",
        "QA-GAME-002",
        "QA-GAME-003",
        "QA-WEB-001",
        "QA-WEB-002",
        "QA-WEB-003",
        "QA-STATS-001",
        "QA-STATS-002",
        "QA-STATS-004",
        "QA-STATS-005",
    } <= rules
