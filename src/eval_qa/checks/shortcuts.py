"""Pillar 2: Dataset metadata shortcuts, selection-bias spikiness, and baseline dominance.

Uses strictly out-of-sample evaluation (dev -> test, or cluster-grouped K-fold CV) combined with
cluster-aware 95% bootstrap CIs + minimum effect margins so random noise does not trigger false positives.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import minimize

from eval_qa.config import Thresholds
from eval_qa.schema import DatasetBundle, EvidenceKind, Finding, ItemRecord, Severity


def _cluster_bootstrap_ci(
    diffs: np.ndarray, clusters: list[str], n: int = 2000, seed: int = 0
) -> tuple[float, float]:
    by_c: dict[str, list[float]] = defaultdict(list)
    for d, c in zip(diffs, clusters):
        by_c[c].append(float(d))
    sums = np.array([sum(vs) for vs in by_c.values()], dtype=float)
    counts = np.array([len(vs) for vs in by_c.values()], dtype=float)
    m = len(sums)
    if m < 2:
        val = float(np.mean(diffs))
        return val, val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, (n, m))
    means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _fit_softmax_l2(
    X_tr: np.ndarray, y_tr: np.ndarray, n_cls: int, X_te: np.ndarray, l2: float = 0.25
) -> np.ndarray:
    n_feat = X_tr.shape[1]

    def loss(w: np.ndarray) -> float:
        W = w.reshape(n_feat, n_cls)
        logits = X_tr @ W
        logits -= logits.max(axis=1, keepdims=True)
        ex = np.exp(logits)
        p = ex / ex.sum(axis=1, keepdims=True)
        return float(
            -np.mean(np.log(np.clip(p[np.arange(len(y_tr)), y_tr], 1e-12, 1.0)))
            + l2 * np.sum(W[1:] ** 2)
        )

    W = minimize(loss, np.zeros(n_feat * n_cls), method="BFGS").x.reshape(n_feat, n_cls)
    logits = X_te @ W
    logits -= logits.max(axis=1, keepdims=True)
    ex = np.exp(logits)
    return ex / ex.sum(axis=1, keepdims=True)


def _split_train_eval(items: list[ItemRecord]) -> list[tuple[list[ItemRecord], list[ItemRecord]]]:
    """Use dev->test when both exist; otherwise cluster-grouped 5-fold CV."""
    dev = [it for it in items if it.split in ("dev", "train", "val")]
    test = [it for it in items if it.split == "test"]
    if len(dev) >= 20 and len(test) >= 20:
        return [(dev, test)]
    # Cluster-grouped 5-fold CV
    clusters = sorted({it.cluster or it.item_id for it in items})
    if len(clusters) < 5:
        return []
    fold_of = {c: idx % 5 for idx, c in enumerate(clusters)}
    folds = []
    for k in range(5):
        te = [it for it in items if fold_of[it.cluster or it.item_id] == k]
        tr = [it for it in items if fold_of[it.cluster or it.item_id] != k]
        if tr and te:
            folds.append((tr, te))
    return folds


def _extract_meta_features(
    items: list[ItemRecord], allowed_signal: set[str]
) -> tuple[list[str], list[str]]:
    cat_cols: set[str] = set()
    num_cols: set[str] = set()
    for it in items:
        for k, v in it.visible_metadata.items():
            if k in allowed_signal or v is None:
                continue
            if isinstance(v, bool) or isinstance(v, str):
                cat_cols.add(k)
            elif isinstance(v, (int, float)) and math.isfinite(float(v)):
                num_cols.add(k)
    # Remove any column appearing as both numeric and string -> treat as categorical
    num_cols -= cat_cols
    return sorted(cat_cols), sorted(num_cols)


def _audit_classification_shortcuts(
    task: str,
    items: list[ItemRecord],
    allowed_signal: set[str],
    th: Thresholds,
) -> list[Finding]:
    findings: list[Finding] = []
    labeled = [it for it in items if isinstance(it.label, str)]
    if len(labeled) < 30:
        return findings
    classes = list(labeled[0].classes or sorted({it.label for it in labeled}))
    if len(classes) < 2:
        return findings
    cls_to_i = {c: idx for idx, c in enumerate(classes)}
    folds = _split_train_eval(labeled)
    if not folds:
        return findings

    cat_cols, num_cols = _extract_meta_features(labeled, allowed_signal)
    # Also include prompt_length as a universal non-content meta-feature if prompts are populated
    has_prompts = any(it.prompt for it in labeled)

    # 1. Per-column Laplace-smoothed categorical shortcut probe
    for col in cat_cols:
        ll_gains: list[float] = []
        acc_gains: list[float] = []
        eval_clusters: list[str] = []
        eval_ll_model: list[float] = []
        eval_ll_prior: list[float] = []
        for tr, te in folds:
            prior_c = Counter(it.label for it in tr)
            prior_tot = len(tr) + len(classes)
            prior_p = {c: (prior_c[c] + 1.0) / prior_tot for c in classes}
            prior_top = max(classes, key=lambda c: prior_p[c])

            by_val: dict[str, Counter] = defaultdict(Counter)
            for it in tr:
                by_val[str(it.visible_metadata.get(col, ""))][it.label] += 1
            for it in te:
                val = str(it.visible_metadata.get(col, ""))
                c = by_val.get(val)
                if c:
                    tot = sum(c.values()) + len(classes)
                    p = {cl: (c[cl] + 1.0) / tot for cl in classes}
                else:
                    p = prior_p
                y = it.label
                ll_m = -math.log(max(p[y], 1e-12))
                ll_b = -math.log(max(prior_p[y], 1e-12))
                eval_ll_model.append(ll_m)
                eval_ll_prior.append(ll_b)
                ll_gains.append(ll_b - ll_m)  # positive = model beats prior
                top_m = max(classes, key=lambda cl: p[cl])
                acc_gains.append(float(top_m == y) - float(prior_top == y))
                eval_clusters.append(it.cluster or it.item_id)

        if not ll_gains:
            continue
        mean_ll_gain = float(np.mean(ll_gains))
        mean_acc_gain = float(np.mean(acc_gains))
        ll_lo, ll_hi = _cluster_bootstrap_ci(
            np.array(ll_gains), eval_clusters, n=th.bootstrap_resamples, seed=th.bootstrap_seed
        )
        acc_lo, acc_hi = _cluster_bootstrap_ci(
            np.array(acc_gains), eval_clusters, n=th.bootstrap_resamples, seed=th.bootstrap_seed
        )
        if (ll_lo > 0 and mean_ll_gain >= th.shortcut_min_logloss_gain) or (
            acc_lo > 0 and mean_acc_gain >= th.shortcut_min_acc_gain
        ):
            findings.append(
                Finding(
                    rule_id="QA-SHORTCUT-001",
                    pillar="shortcuts",
                    severity=Severity.BLOCKER,
                    evidence_kind=EvidenceKind.STATISTICAL,
                    title=f"Metadata shortcut on {task}: field {col!r} beats prior out-of-sample",
                    summary=(
                        f"A content-agnostic classifier using only visible field {col!r} improves "
                        f"log loss by {mean_ll_gain:.4f} (95% CI [{ll_lo:.4f}, {ll_hi:.4f}]; "
                        f"{np.mean(eval_ll_model):.4f} vs prior {np.mean(eval_ll_prior):.4f}) and "
                        f"accuracy by {mean_acc_gain:+.3f} (95% CI [{acc_lo:+.3f}, {acc_hi:+.3f}])."
                    ),
                    remediation=(
                        f"Balance or stratify labels within each value of {col!r} (or filter to a single "
                        "stratum), or if this field is an intentional domain signal, add it to allowed_signal_fields."
                    ),
                    scope=f"{task}:{col}",
                    metrics={
                        "field": col,
                        "model_log_loss": round(float(np.mean(eval_ll_model)), 4),
                        "prior_log_loss": round(float(np.mean(eval_ll_prior)), 4),
                        "log_loss_gain": round(mean_ll_gain, 4),
                        "log_loss_gain_ci95": [round(ll_lo, 4), round(ll_hi, 4)],
                        "acc_gain": round(mean_acc_gain, 4),
                    },
                )
            )

    # 2. Joint numeric + low-cardinality categorical L2 softmax shortcut probe
    low_card_cats = [
        col
        for col in cat_cols
        if 2 <= len({str(it.visible_metadata.get(col, "")) for it in labeled}) <= 15
    ]
    if num_cols or low_card_cats or has_prompts:
        # Build design matrix per fold cleanly
        ll_gains = []
        eval_clusters = []
        eval_ll_model = []
        eval_ll_prior = []
        for tr, te in folds:
            cat_vocab = {
                col: sorted({str(it.visible_metadata.get(col, "")) for it in tr})[1:]
                for col in low_card_cats
            }
            num_stats = {}
            for col in num_cols:
                vals = [
                    float(it.visible_metadata[col])
                    for it in tr
                    if col in it.visible_metadata and it.visible_metadata[col] is not None
                ]
                mu = float(np.mean(vals)) if vals else 0.0
                sd = float(np.std(vals)) if vals else 1.0
                num_stats[col] = (mu, sd if sd > 1e-9 else 1.0)
            plen_mu = float(np.mean([len(it.prompt) for it in tr])) if has_prompts else 0.0
            plen_sd = float(np.std([len(it.prompt) for it in tr])) if has_prompts else 1.0
            plen_sd = plen_sd if plen_sd > 1e-9 else 1.0

            def encode(subset: list[ItemRecord]) -> np.ndarray:
                rows = []
                for it in subset:
                    vec = [1.0]
                    for col in num_cols:
                        mu, sd = num_stats[col]
                        raw = it.visible_metadata.get(col)
                        v = (float(raw) - mu) / sd if raw is not None else 0.0
                        vec.append(v)
                    if has_prompts:
                        vec.append((len(it.prompt) - plen_mu) / plen_sd)
                    for col in low_card_cats:
                        val = str(it.visible_metadata.get(col, ""))
                        for v_opt in cat_vocab[col]:
                            vec.append(1.0 if val == v_opt else 0.0)
                    rows.append(vec)
                return np.asarray(rows, dtype=float)

            X_tr, X_te = encode(tr), encode(te)
            if X_tr.shape[1] <= 1:
                continue
            y_tr = np.array([cls_to_i[it.label] for it in tr], dtype=int)
            probs = _fit_softmax_l2(X_tr, y_tr, len(classes), X_te, l2=0.25)

            prior_c = Counter(it.label for it in tr)
            prior_tot = len(tr) + len(classes)
            prior_p = {c: (prior_c[c] + 1.0) / prior_tot for c in classes}

            for row_i, it in enumerate(te):
                yi = cls_to_i[it.label]
                ll_m = -math.log(max(float(probs[row_i, yi]), 1e-12))
                ll_b = -math.log(max(prior_p[it.label], 1e-12))
                eval_ll_model.append(ll_m)
                eval_ll_prior.append(ll_b)
                ll_gains.append(ll_b - ll_m)
                eval_clusters.append(it.cluster or it.item_id)

        if ll_gains:
            mean_ll_gain = float(np.mean(ll_gains))
            ll_lo, ll_hi = _cluster_bootstrap_ci(
                np.array(ll_gains), eval_clusters, n=th.bootstrap_resamples, seed=th.bootstrap_seed
            )
            if ll_lo > 0 and mean_ll_gain >= th.shortcut_min_logloss_gain:
                used = [*num_cols, *low_card_cats] + (["prompt_length"] if has_prompts else [])
                findings.append(
                    Finding(
                        rule_id="QA-SHORTCUT-001",
                        pillar="shortcuts",
                        severity=Severity.BLOCKER,
                        evidence_kind=EvidenceKind.STATISTICAL,
                        title=f"Joint metadata shortcut on {task} beats prior out-of-sample",
                        summary=(
                            f"A joint L2 softmax over non-content metadata ({', '.join(used[:8])}) improves "
                            f"log loss by {mean_ll_gain:.4f} (95% CI [{ll_lo:.4f}, {ll_hi:.4f}]; "
                            f"{np.mean(eval_ll_model):.4f} vs prior {np.mean(eval_ll_prior):.4f})."
                        ),
                        remediation=(
                            "Jointly match or stratify labels across the predictive metadata strata "
                            "(e.g. matched sampling across panel and continuous covariates)."
                        ),
                        scope=f"{task}:joint_metadata",
                        metrics={
                            "features": used,
                            "model_log_loss": round(float(np.mean(eval_ll_model)), 4),
                            "prior_log_loss": round(float(np.mean(eval_ll_prior)), 4),
                            "log_loss_gain": round(mean_ll_gain, 4),
                            "log_loss_gain_ci95": [round(ll_lo, 4), round(ll_hi, 4)],
                        },
                    )
                )

    return findings


def _audit_distribution_selection_and_baselines(
    task: str, items: list[ItemRecord], th: Thresholds
) -> list[Finding]:
    findings: list[Finding] = []
    dist_items = [
        it
        for it in items
        if it.kind == "distribution" and isinstance(it.label, dict) and len(it.label) >= 2
    ]
    if not dist_items:
        return findings

    max_probs = [max(float(v) for v in it.label.values()) for it in dist_items]
    mean_max = float(np.mean(max_probs))
    frac_spiky = float(np.mean([m >= 0.80 for m in max_probs]))
    if mean_max >= th.spikiness_mean_max_prob and frac_spiky >= th.spikiness_one_hot_fraction:
        findings.append(
            Finding(
                rule_id="QA-SHORTCUT-002",
                pillar="shortcuts",
                severity=Severity.BLOCKER,
                evidence_kind=EvidenceKind.STATISTICAL,
                title=f"Selection-bias spikiness on {task} collapses distribution task to 1-hot spikes",
                summary=(
                    f"Ground-truth distributions on {task!r} have mean max(p)={mean_max:.3f} with "
                    f"{100 * frac_spiky:.1f}% of items having max(p)>=0.80. Under L1/TV loss, post-hoc "
                    "argmax/power sharpening can reverse rankings without adding domain knowledge."
                ),
                remediation=(
                    "Sample items stratified across specificity/entropy quantiles instead of top-N highest "
                    "reference divergence, and report a proper scoring rule (JSD/log-loss) alongside TV."
                ),
                scope=task,
                metrics={
                    "mean_max_prob": round(mean_max, 4),
                    "frac_above_0.80": round(frac_spiky, 4),
                    "n_items": len(dist_items),
                },
            )
        )

    # Check if exact-uniform (1/K) beats the declared reference_score
    ref_diffs = []
    clusters = []
    unif_tvs = []
    ref_tvs = []
    for it in dist_items:
        if it.reference_score is None:
            continue
        k = len(it.label)
        u = 1.0 / k
        unif_tv = 0.5 * sum(abs(float(v) - u) for v in it.label.values())
        unif_tvs.append(unif_tv)
        ref_tvs.append(float(it.reference_score))
        ref_diffs.append(
            float(it.reference_score) - unif_tv
        )  # positive = uniform beats reference (lower TV)
        clusters.append(it.cluster or it.item_id)

    if len(ref_diffs) >= 10:
        mean_diff = float(np.mean(ref_diffs))
        lo, hi = _cluster_bootstrap_ci(
            np.array(ref_diffs), clusters, n=th.bootstrap_resamples, seed=th.bootstrap_seed
        )
        if lo > 0:
            findings.append(
                Finding(
                    rule_id="QA-SHORTCUT-003",
                    pillar="shortcuts",
                    severity=Severity.BLOCKER,
                    evidence_kind=EvidenceKind.STATISTICAL,
                    title=f"Zero-knowledge uniform (1/K) beats published reference baseline on {task}",
                    summary=(
                        f"On {task!r}, pure Uniform 1/K achieves TV={np.mean(unif_tvs):.4f}, beating the "
                        f"declared reference baseline TV={np.mean(ref_tvs):.4f} by {mean_diff:.4f} "
                        f"(95% CI [{lo:.4f}, {hi:.4f}]). A model that punts to 1/K gets positive skill."
                    ),
                    remediation=(
                        "Use min(reference, uniform) or an empirical-Bayes constant baseline so zero-knowledge "
                        "uniform punting always receives <= 0 skill."
                    ),
                    scope=task,
                    metrics={
                        "uniform_tv": round(float(np.mean(unif_tvs)), 4),
                        "reference_tv": round(float(np.mean(ref_tvs)), 4),
                        "gain_over_reference": round(mean_diff, 4),
                        "ci95": [round(lo, 4), round(hi, 4)],
                    },
                )
            )
    return findings


def _audit_regression_shortcuts(
    task: str,
    items: list[ItemRecord],
    allowed_signal: set[str],
    th: Thresholds,
) -> list[Finding]:
    """Out-of-sample ridge shortcut check for numeric/quantile targets (0% FP via cluster 95% CI)."""
    findings: list[Finding] = []
    numeric = [
        it
        for it in items
        if isinstance(it.label, (int, float))
        and not isinstance(it.label, bool)
        and math.isfinite(float(it.label))
    ]
    if len(numeric) < 30:
        return findings
    folds = _split_train_eval(numeric)
    if not folds:
        return findings
    cat_cols, num_cols = _extract_meta_features(numeric, allowed_signal)
    low_card_cats = [
        col
        for col in cat_cols
        if 2 <= len({str(it.visible_metadata.get(col, "")) for it in numeric}) <= 15
    ]
    has_prompts = any(it.prompt for it in numeric)
    if not (num_cols or low_card_cats or has_prompts):
        return findings

    se_gains: list[float] = []
    se_null: list[float] = []
    se_model: list[float] = []
    eval_clusters: list[str] = []
    for tr, te in folds:
        cat_vocab = {
            col: sorted({str(it.visible_metadata.get(col, "")) for it in tr})[1:]
            for col in low_card_cats
        }
        num_stats = {}
        for col in num_cols:
            vals = [
                float(it.visible_metadata[col])
                for it in tr
                if col in it.visible_metadata and it.visible_metadata[col] is not None
            ]
            mu = float(np.mean(vals)) if vals else 0.0
            sd = float(np.std(vals)) if vals else 1.0
            num_stats[col] = (mu, sd if sd > 1e-9 else 1.0)
        plen_mu = float(np.mean([len(it.prompt) for it in tr])) if has_prompts else 0.0
        plen_sd = float(np.std([len(it.prompt) for it in tr])) if has_prompts else 1.0
        plen_sd = plen_sd if plen_sd > 1e-9 else 1.0

        def encode(subset: list[ItemRecord]) -> np.ndarray:
            rows = []
            for it in subset:
                vec = [1.0]
                for col in num_cols:
                    mu, sd = num_stats[col]
                    raw = it.visible_metadata.get(col)
                    vec.append((float(raw) - mu) / sd if raw is not None else 0.0)
                if has_prompts:
                    vec.append((len(it.prompt) - plen_mu) / plen_sd)
                for col in low_card_cats:
                    val = str(it.visible_metadata.get(col, ""))
                    for v_opt in cat_vocab[col]:
                        vec.append(1.0 if val == v_opt else 0.0)
                rows.append(vec)
            return np.asarray(rows, dtype=float)

        X_tr, X_te = encode(tr), encode(te)
        if X_tr.shape[1] <= 1:
            continue
        y_tr = np.array([float(it.label) for it in tr], dtype=float)
        y_te = np.array([float(it.label) for it in te], dtype=float)
        y_mean = float(np.mean(y_tr))
        reg = np.eye(X_tr.shape[1]) * 10.0
        reg[0, 0] = 0.0
        w = np.linalg.solve(X_tr.T @ X_tr + reg, X_tr.T @ y_tr)
        preds = X_te @ w
        for pred, yt, it in zip(preds, y_te, te):
            e_m = (float(pred) - float(yt)) ** 2
            e_0 = (y_mean - float(yt)) ** 2
            se_model.append(e_m)
            se_null.append(e_0)
            se_gains.append(e_0 - e_m)
            eval_clusters.append(it.cluster or it.item_id)

    if not se_gains:
        return findings
    mse_null = float(np.mean(se_null))
    mse_model = float(np.mean(se_model))
    if mse_null <= 1e-12:
        return findings
    r2_oos = 1.0 - (mse_model / mse_null)
    lo, hi = _cluster_bootstrap_ci(
        np.array(se_gains), eval_clusters, n=th.bootstrap_resamples, seed=th.bootstrap_seed
    )
    if lo > 0 and r2_oos >= 0.15:
        used = [*num_cols, *low_card_cats] + (["prompt_length"] if has_prompts else [])
        findings.append(
            Finding(
                rule_id="QA-SHORTCUT-001",
                pillar="shortcuts",
                severity=Severity.BLOCKER,
                evidence_kind=EvidenceKind.STATISTICAL,
                title=f"Metadata shortcut on numeric task {task}: out-of-sample R^2={r2_oos:.3f}",
                summary=(
                    f"A ridge regressor using only non-content metadata ({', '.join(used[:8])}) explains "
                    f"R^2={r2_oos:.3f} out-of-sample variance (MSE {mse_model:.4f} vs null {mse_null:.4f}, "
                    f"MSE gain 95% CI [{lo:.4f}, {hi:.4f}])."
                ),
                remediation=(
                    "Control predictive metadata covariates or declare intentional quantitative inputs in "
                    "allowed_signal_fields."
                ),
                scope=f"{task}:regression_metadata",
                metrics={
                    "r2_oos": round(r2_oos, 4),
                    "mse_model": round(mse_model, 4),
                    "mse_null": round(mse_null, 4),
                },
            )
        )
    return findings


def audit_shortcuts_and_selection(
    dataset: DatasetBundle | None, thresholds: Thresholds
) -> list[Finding]:
    """Run Pillar 2 across every task in the DatasetBundle."""
    if dataset is None or (not dataset.items and not dataset.declared_baselines):
        return []
    findings: list[Finding] = []
    by_task: dict[str, list[ItemRecord]] = defaultdict(list)
    for it in dataset.items:
        by_task[it.task].append(it)

    for task, items in sorted(by_task.items()):
        findings.extend(
            _audit_classification_shortcuts(task, items, dataset.allowed_signal_fields, thresholds)
        )
        findings.extend(
            _audit_regression_shortcuts(task, items, dataset.allowed_signal_fields, thresholds)
        )
        findings.extend(_audit_distribution_selection_and_baselines(task, items, thresholds))

    # Check declared confound baselines (e.g. PRISM tissue_sensitivity AUROC 0.609 > 0.55)
    for task, decl in sorted(dataset.declared_baselines.items()):
        for bname, info in decl.items():
            if not isinstance(info, dict) or not info.get("is_confound"):
                continue
            val = float(info["value"])
            chance = float(info.get("chance", 0.5))
            if val - chance >= thresholds.shortcut_min_auroc_gain:
                findings.append(
                    Finding(
                        rule_id="QA-SHORTCUT-004",
                        pillar="shortcuts",
                        severity=Severity.BLOCKER,
                        evidence_kind=EvidenceKind.STATISTICAL,
                        title=f"Uncontrolled confound baseline {bname!r} on {task}",
                        summary=(
                            f"Declared confound baseline {bname!r} on {task!r} scores {val:.3f} vs "
                            f"chance {chance:.3f} (excess +{val - chance:.3f})."
                        ),
                        remediation=f"Match or control {bname!r} during item construction so confound score sits near {chance:.3f}.",
                        scope=f"{task}:{bname}",
                        metrics={"baseline": bname, "score": val, "chance": chance},
                    )
                )

    return findings
