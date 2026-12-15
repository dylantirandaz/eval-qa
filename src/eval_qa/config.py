"""Configuration loader for `evalqa.toml` (thresholds, adapters, and signed waivers)."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from eval_qa.profiles import get_profile
from eval_qa.schema import Waiver


@dataclass
class Thresholds:
    # Agent tasks whose statement is shorter than this cannot specify the work (QA-DATA-006)
    min_statement_chars: int = 40
    # A rubric criterion above this share of the total weight decides the task on its own
    max_rubric_item_share: float = 0.5
    min_rubric_items_for_share: int = 3
    """Calibrated defaults chosen to suppress random-noise false positives while catching real defects."""

    # Task validity: cap on end-to-end task checks per run (each may spawn a verifier)
    max_task_checks: int = 5000

    # Pillar 2: Shortcuts & selection bias
    shortcut_min_auroc_gain: float = 0.05
    shortcut_min_logloss_gain: float = 0.03
    shortcut_min_acc_gain: float = 0.08
    spikiness_mean_max_prob: float = 0.90
    spikiness_one_hot_fraction: float = 0.80
    majority_class_margin: float = 0.15
    lexical_hash_dims: int = 256
    lexical_min_logloss_gain: float = 0.03

    # Inference shared by every STATISTICAL probe (family-wise alpha, Holm-corrected)
    min_clusters_for_inference: int = 10

    # Dataset hygiene: character 5-gram Jaccard at or above which two items are near-duplicates
    near_duplicate_jaccard: float = 0.8

    # Pillar 3: Splits & leakage
    pseudorep_min_unique_ratio: float = 0.90

    # Pillar 4: Cohorts & ceilings
    recompute_tolerance: float = 1e-6
    ceiling_exceed_rate_blocker: float = 0.05

    # Pillar 5: Fairness & gaming
    query_budget_ratio_blocker: float = 1.5
    opaque_url_fraction_warning: float = 0.20
    uniform_punt_rate_warning: float = 0.15
    rescaled_rate_warning: float = 0.05
    sharpening_gain_blocker: float = 0.01

    # Transcripts & contamination
    infra_failure_rate_blocker: float = 0.01
    refusal_rate_warning: float = 0.02
    truncation_rate_warning: float = 0.02
    suspicious_min_median_tool_calls: float = 3.0
    unsolved_min_attempts: int = 5
    judge_min_agreement: float = 0.8
    judge_min_labels: int = 20
    max_judge_trials: int = 200
    contamination_gap_margin: float = 0.05

    # Task specification: a test is suspicious when, among at least spec_min_near_correct_attempts
    # attempts that pass spec_near_correct_share of the task's other tests, it fails in
    # spec_test_fail_share of them
    spec_min_near_correct_attempts: int = 3
    spec_near_correct_share: float = 0.8
    spec_test_fail_share: float = 0.8

    # Item analysis: a likely wrong gold label needs consensus_min_models of the strongest
    # consensus_strong_models models (never the weaker half) agreeing on one non-gold answer,
    # being consensus_min_share of those answering; negative
    # discrimination is screened at false-discovery rate discrimination_fdr
    consensus_min_models: int = 3
    consensus_strong_models: int = 10
    consensus_min_share: float = 0.7
    discrimination_min_models: int = 15
    discrimination_fdr: float = 0.05

    # Construct validity: an ablation must provably cost at least necessary_min_drop; invariant
    # transformations may shift scores by less than invariance_margin; correlation bounds across
    # models (with at least validity_min_models shared models)
    necessary_min_drop: float = 0.10
    invariance_margin: float = 0.03
    convergent_min_rho: float = 0.3
    discriminant_max_rho: float = 0.9
    validity_min_models: int = 6

    # Pairwise / preference evals
    pairwise_position_margin: float = 0.05
    pairwise_counterbalanced_share: float = 0.9
    pairwise_order_confound_share: float = 0.9
    pairwise_swap_inconsistency_warning: float = 0.25
    pairwise_min_swapped_pairs: int = 20
    pairwise_bootstrap_resamples: int = 500
    self_preference_margin: float = 0.10

    # Pillar 6: Stats & provenance
    significance_alpha: float = 0.05
    # Power analysis: resolution is always disclosed. Set max_detectable_difference (0-1 score
    # scale, e.g. 0.05) to make an eval that cannot resolve that gap a WARNING.
    power_target: float = 0.8
    max_detectable_difference: float | None = None
    headroom_weight_ratio_blocker: float = 2.5
    sparse_weight_ratio_blocker: float = 5.0
    bootstrap_resamples: int = 2000
    bootstrap_seed: int = 0


PILLARS: tuple[str, ...] = (
    "data_hygiene",
    "scorer_fuzz",
    "task_validity",
    "task_spec",
    "item_analysis",
    "shortcuts",
    "splits_leakage",
    "harness_integrity",
    "cohorts_ceilings",
    "fairness_gaming",
    "stats_provenance",
    "transcripts",
    "outcome_integrity",
    "construct_validity",
    "contamination",
    "pairwise",
)


@dataclass
class AuditConfig:
    target: str = "benchmark"
    adapter: str = "generic"
    # Optional eval-type profile (see eval_qa.profiles): default required pillars + coverage table
    eval_type: str | None = None
    adapter_options: dict[str, Any] = field(default_factory=dict)
    pillars: tuple[str, ...] = PILLARS
    required_pillars: tuple[str, ...] = ()
    fail_on_warning: bool = False
    thresholds: Thresholds = field(default_factory=Thresholds)
    waivers: list[Waiver] = field(default_factory=list)
    # Optional [judge] table: model, api_url, api_key_env, calibration_jsonl
    judge: dict[str, Any] = field(default_factory=dict)
    base_dir: Path = field(default_factory=Path.cwd)


def load_config(path: Path) -> AuditConfig:
    path = Path(path).resolve()
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    th_raw = raw.get("thresholds", {})
    valid_th = set(Thresholds.__dataclass_fields__)
    unknown_th = set(th_raw) - valid_th
    if unknown_th:
        raise ValueError(f"Unknown threshold keys in {path}: {sorted(unknown_th)}")
    thresholds = Thresholds(**th_raw)

    waivers: list[Waiver] = []
    for idx, w in enumerate(raw.get("waivers", [])):
        if not w.get("rule_id") or not str(w.get("reason", "")).strip():
            raise ValueError(f"Waiver #{idx + 1} in {path} requires non-empty rule_id and reason")
        waivers.append(
            Waiver(
                rule_id=str(w["rule_id"]),
                scope=str(w.get("scope", "*")),
                reason=str(w["reason"]).strip(),
                owner=str(w.get("owner", "")).strip(),
            )
        )

    pillars = tuple(raw.get("pillars", PILLARS))
    eval_type = raw.get("eval_type")
    if eval_type is not None:
        eval_type = str(eval_type)
        profile_required = get_profile(eval_type).required_pillars
    else:
        profile_required = ()
    required = tuple(raw.get("required_pillars", profile_required))
    unknown_pillars = (set(pillars) | set(required)) - set(PILLARS)
    if unknown_pillars:
        raise ValueError(f"Unknown pillar names in {path}: {sorted(unknown_pillars)}")
    not_selected = set(required) - set(pillars)
    if not_selected:
        raise ValueError(
            f"required_pillars not listed in pillars in {path}: {sorted(not_selected)}"
        )
    return AuditConfig(
        target=str(raw.get("target", path.parent.name)),
        adapter=str(raw.get("adapter", "generic")),
        eval_type=eval_type,
        adapter_options=dict(raw.get("options", {})),
        pillars=pillars,
        required_pillars=required,
        fail_on_warning=bool(raw.get("fail_on_warning", False)),
        thresholds=thresholds,
        waivers=waivers,
        judge=dict(raw.get("judge", {})),
        base_dir=path.parent,
    )
