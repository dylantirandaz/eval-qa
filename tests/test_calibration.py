"""Statistical probes must hold their family-wise error rate on null data and keep power on real effects."""

from __future__ import annotations

import random

from eval_qa.checks.shortcuts import audit_shortcuts_and_selection
from eval_qa.checks.stats_provenance import audit_stats_and_provenance
from eval_qa.config import Thresholds
from eval_qa.schema import DatasetBundle, ItemRecord, RunBundle, TrialRecord

N_NULL_SEEDS = 120
TH = Thresholds()


def _dataset(seed: int, n: int, n_cat: int, skew: float = 0.0) -> DatasetBundle:
    """Labels are noise unless `skew` > 0, in which case `cat0` shifts P(yes) by +/- skew."""
    rng = random.Random(seed)
    items = []
    for i in range(n):
        meta = {f"cat{j}": rng.choice("abcd") for j in range(n_cat)}
        meta["num0"] = rng.gauss(0, 1)
        p_yes = 0.5 + (skew if meta["cat0"] in "ab" else -skew)
        items.append(
            ItemRecord(
                item_id=f"i{i}",
                task="t",
                split="test",
                kind="multiclass",
                prompt="x" * rng.randint(50, 400) + f" item {i}",
                visible_metadata=meta,
                label="yes" if rng.random() < p_yes else "no",
                classes=("yes", "no"),
            )
        )
    return DatasetBundle(name="d", items=items)


def test_shortcut_family_wise_false_positive_rate_on_null_data():
    fired = sum(
        bool(audit_shortcuts_and_selection(_dataset(seed, 150, 10), TH))
        for seed in range(N_NULL_SEEDS)
    )
    assert fired / N_NULL_SEEDS <= TH.significance_alpha


def test_shortcut_probe_keeps_power_on_moderate_effect():
    detected = sum(
        any(
            f.rule_id == "QA-SHORTCUT-001"
            for f in audit_shortcuts_and_selection(_dataset(seed, 300, 10, skew=0.2), TH)
        )
        for seed in range(20)
    )
    assert detected >= 16


def test_majority_class_and_surface_text_shortcuts_are_caught():
    rng = random.Random(3)
    mcq = [
        ItemRecord(
            item_id=f"m{i}",
            task="mcq",
            split="test",
            kind="multiclass",
            label="C" if rng.random() < 0.85 else rng.choice("ABD"),
            classes=("A", "B", "C", "D"),
        )
        for i in range(200)
    ]
    nli = []
    for i in range(200):
        label = rng.choice(["entail", "contradict"])
        cue = "not" if label == "contradict" else "now"
        nli.append(
            ItemRecord(
                item_id=f"n{i}",
                task="nli",
                split="test",
                kind="multiclass",
                prompt=f"The cat does {cue} sit on mat number {i}.",
                label=label,
                classes=("entail", "contradict"),
            )
        )
    rules = {f.rule_id for f in audit_shortcuts_and_selection(DatasetBundle("d", mcq + nli), TH)}
    assert {"QA-SHORTCUT-005", "QA-SHORTCUT-006"} <= rules


def _ranking_trials(cluster_of, edge: float) -> list[TrialRecord]:
    rng = random.Random(11)
    trials = []
    for i in range(80):
        base = rng.random()
        for model, bump in (("A", edge), ("B", 0.0)):
            trials.append(
                TrialRecord(
                    model=model,
                    item_id=f"i{i}",
                    task="t",
                    cluster=cluster_of(i),
                    score=base + bump + rng.gauss(0, 0.1),
                )
            )
    return trials


def _stats_rules(trials, claims) -> set[str]:
    runs = RunBundle(name="r", trials=trials, claimed_rankings=claims)
    return {f.rule_id for f in audit_stats_and_provenance(runs, TH)}


def test_ranking_claim_needs_enough_independent_clusters():
    real_edge = _ranking_trials(lambda i: f"c{i}", edge=0.15)
    assert "QA-STATS-002" not in _stats_rules(real_edge, [("A", "B")])
    one_cluster = _ranking_trials(lambda i: "same", edge=0.15)
    assert "QA-STATS-002" in _stats_rules(one_cluster, [("A", "B")])


def test_ranking_claim_on_unknown_model_or_noise_is_unsupported():
    noise = _ranking_trials(lambda i: f"c{i}", edge=0.0)
    assert "QA-STATS-002" in _stats_rules(noise, [("A", "B")])
    assert "QA-STATS-002" in _stats_rules(noise, [("A", "ghost-model")])
