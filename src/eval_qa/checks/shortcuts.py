"""Pillar 2: Dataset shortcuts, selection-bias spikiness, and baseline dominance.

Every probe is fit strictly out-of-sample (dev -> test, or cluster-grouped 5-fold CV) and tested
with a cluster-robust t-test. All probes on one dataset form a single family whose error rate is
controlled with Holm's step-down procedure at `significance_alpha`, and a finding additionally
requires its effect to clear a practical margin.
"""

from __future__ import annotations

import math
import re
import zlib
from collections import Counter, defaultdict
from typing import Any, Callable

import numpy as np
from scipy.optimize import minimize
from scipy.stats import binomtest

from eval_qa.config import Thresholds
from eval_qa.schema import DatasetBundle, EvidenceKind, Finding, ItemRecord, Severity
from eval_qa.stats_utils import Candidate, cluster_mean_test, holm_select

N_FOLDS = 5
MIN_LABELED_ITEMS = 30
MAX_LOW_CARDINALITY = 15
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def _fit_softmax_l2(
    X_tr: np.ndarray, y_tr: np.ndarray, n_cls: int, X_te: np.ndarray, l2: float = 0.25
) -> np.ndarray:
    n, n_feat = X_tr.shape
    Y = np.zeros((n, n_cls))
    Y[np.arange(n), y_tr] = 1.0
    penalty_mask = np.ones((n_feat, n_cls))
    penalty_mask[0] = 0.0  # never shrink the intercept

    def softmax(logits: np.ndarray) -> np.ndarray:
        logits = logits - logits.max(axis=1, keepdims=True)
        ex = np.exp(logits)
        return ex / ex.sum(axis=1, keepdims=True)

    def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        W = w.reshape(n_feat, n_cls)
        P = softmax(X_tr @ W)
        nll = -np.mean(np.log(np.clip(P[np.arange(n), y_tr], 1e-12, 1.0)))
        loss = float(nll + l2 * np.sum((W * penalty_mask) ** 2))
        grad = X_tr.T @ (P - Y) / n + 2.0 * l2 * W * penalty_mask
        return loss, grad.ravel()

    res = minimize(loss_and_grad, np.zeros(n_feat * n_cls), jac=True, method="L-BFGS-B")
    return softmax(X_te @ res.x.reshape(n_feat, n_cls))


def _split_train_eval(items: list[ItemRecord]) -> list[tuple[list[ItemRecord], list[ItemRecord]]]:
    """Use dev->test when both exist; otherwise cluster-grouped K-fold CV."""
    dev = [it for it in items if it.split in ("dev", "train", "val")]
    test = [it for it in items if it.split == "test"]
    if len(dev) >= 20 and len(test) >= 20:
        return [(dev, test)]
    clusters = sorted({it.cluster or it.item_id for it in items})
    if len(clusters) < N_FOLDS:
        return []
    fold_of = {c: idx % N_FOLDS for idx, c in enumerate(clusters)}
    folds = []
    for k in range(N_FOLDS):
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
    num_cols -= cat_cols
    return sorted(cat_cols), sorted(num_cols)


def _finite_number(value: Any) -> float | None:
    """Numeric metadata value, or None for missing/NaN/inf (treated as missing, not as signal)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(float(value)) else None


def _low_cardinality(cat_cols: list[str], items: list[ItemRecord]) -> list[str]:
    return [
        col
        for col in cat_cols
        if 2 <= len({str(it.visible_metadata.get(col, "")) for it in items}) <= MAX_LOW_CARDINALITY
    ]


def _meta_encoder(
    tr: list[ItemRecord], num_cols: list[str], cat_cols: list[str], use_prompt_len: bool
) -> Callable[[list[ItemRecord]], np.ndarray]:
    """Build a design-matrix encoder whose standardization and vocab come only from `tr`."""
    vocab = {c: sorted({str(it.visible_metadata.get(c, "")) for it in tr})[1:] for c in cat_cols}
    stats = {}
    for col in num_cols:
        vals = [
            v for v in (_finite_number(it.visible_metadata.get(col)) for it in tr) if v is not None
        ]
        mu = float(np.mean(vals)) if vals else 0.0
        sd = float(np.std(vals)) if vals else 1.0
        stats[col] = (mu, sd if sd > 1e-9 else 1.0)
    lens = [len(it.prompt) for it in tr]
    len_mu = float(np.mean(lens)) if use_prompt_len else 0.0
    len_sd = float(np.std(lens)) if use_prompt_len else 1.0
    len_sd = len_sd if len_sd > 1e-9 else 1.0

    def encode(subset: list[ItemRecord]) -> np.ndarray:
        rows = []
        for it in subset:
            vec = [1.0]
            for col in num_cols:
                mu, sd = stats[col]
                raw = _finite_number(it.visible_metadata.get(col))
                vec.append((raw - mu) / sd if raw is not None else 0.0)
            if use_prompt_len:
                vec.append((len(it.prompt) - len_mu) / len_sd)
            for col in cat_cols:
                val = str(it.visible_metadata.get(col, ""))
                vec.extend(1.0 if val == opt else 0.0 for opt in vocab[col])
            rows.append(vec)
        return np.asarray(rows, dtype=float)

    return encode


def _hash_bow(items: list[ItemRecord], dims: int) -> np.ndarray:
    """Binary hashed unigram+bigram presence features of the prompt (plus intercept)."""
    X = np.zeros((len(items), dims + 1))
    X[:, 0] = 1.0
    for row, it in enumerate(items):
        toks = TOKEN_PATTERN.findall(it.prompt.lower())
        for tok in {*toks, *(f"{a} {b}" for a, b in zip(toks, toks[1:]))}:
            X[row, 1 + zlib.crc32(tok.encode("utf-8")) % dims] = 1.0
    return X


def _prior(tr: list[ItemRecord], classes: list[str]) -> dict[str, float]:
    counts = Counter(it.label for it in tr)
    total = len(tr) + len(classes)
    return {c: (counts[c] + 1.0) / total for c in classes}


def _oos_logloss_gains(
    folds, classes: list[str], predict: Callable[[list[ItemRecord], list[ItemRecord]], np.ndarray]
) -> tuple[list[float], list[float], list[str]]:
    """Return per-eval-item (log-loss gain over prior, accuracy gain over prior, cluster)."""
    cls_to_i = {c: i for i, c in enumerate(classes)}
    ll_gains: list[float] = []
    acc_gains: list[float] = []
    clusters: list[str] = []
    for tr, te in folds:
        probs = predict(tr, te)
        if probs is None:
            continue
        prior = _prior(tr, classes)
        prior_top = max(classes, key=lambda c: prior[c])
        for row, it in enumerate(te):
            y = cls_to_i[it.label]
            ll_gains.append(
                -math.log(max(prior[it.label], 1e-12)) + math.log(max(float(probs[row, y]), 1e-12))
            )
            acc_gains.append(float(int(np.argmax(probs[row])) == y) - float(prior_top == it.label))
            clusters.append(it.cluster or it.item_id)
    return ll_gains, acc_gains, clusters


def _shortcut_candidate(
    rule_id: str,
    severity: Severity,
    scope: str,
    title: str,
    what: str,
    remediation: str,
    ll_gains: list[float],
    acc_gains: list[float],
    clusters: list[str],
    margin: float,
    th: Thresholds,
    acc_margin: float | None = None,
) -> Candidate | None:
    if not ll_gains:
        return None
    ll = cluster_mean_test(ll_gains, clusters, th.min_clusters_for_inference)
    acc_gain = float(np.mean(acc_gains)) if acc_gains else 0.0
    effect_ok = ll.mean >= margin or (acc_margin is not None and acc_gain >= acc_margin)

    def build(p_adj: float) -> Finding:
        return Finding(
            rule_id=rule_id,
            pillar="shortcuts",
            severity=severity,
            evidence_kind=EvidenceKind.STATISTICAL,
            title=title,
            summary=(
                f"{what} improves out-of-sample log loss over the label prior by {ll.mean:.4f} "
                f"(95% CI [{ll.ci95[0]:.4f}, {ll.ci95[1]:.4f}], {ll.n_clusters} clusters, "
                f"Holm-adjusted p={p_adj:.2g}) and accuracy by {acc_gain:+.3f}."
            ),
            remediation=remediation,
            scope=scope,
            metrics={
                "log_loss_gain": round(ll.mean, 4),
                "log_loss_gain_ci95": [round(ll.ci95[0], 4), round(ll.ci95[1], 4)],
                "acc_gain": round(acc_gain, 4),
                "holm_p": float(f"{p_adj:.3g}"),
                "clusters": ll.n_clusters,
            },
        )

    return Candidate(ll.p_value, effect_ok, build)


def _classification_candidates(
    task: str, items: list[ItemRecord], allowed_signal: set[str], th: Thresholds
) -> list[Candidate]:
    labeled = [it for it in items if isinstance(it.label, str)]
    if len(labeled) < MIN_LABELED_ITEMS:
        return []
    classes = list(labeled[0].classes or sorted({it.label for it in labeled}))
    labeled = [it for it in labeled if it.label in classes]
    if len(classes) < 2:
        return []
    cls_to_i = {c: i for i, c in enumerate(classes)}
    folds = _split_train_eval(labeled)
    if not folds:
        return []
    cat_cols, num_cols = _extract_meta_features(labeled, allowed_signal)
    has_prompts = any(it.prompt for it in labeled)
    out: list[Candidate | None] = []

    for col in cat_cols:

        def predict_col(tr, te, _col=col):
            by_val: dict[str, Counter] = defaultdict(Counter)
            for it in tr:
                by_val[str(it.visible_metadata.get(_col, ""))][it.label] += 1
            prior = _prior(tr, classes)
            rows = []
            for it in te:
                c = by_val.get(str(it.visible_metadata.get(_col, "")))
                if c:
                    tot = sum(c.values()) + len(classes)
                    rows.append([(c[cl] + 1.0) / tot for cl in classes])
                else:
                    rows.append([prior[cl] for cl in classes])
            return np.asarray(rows)

        out.append(
            _shortcut_candidate(
                "QA-SHORTCUT-001",
                Severity.BLOCKER,
                f"{task}:{col}",
                f"Metadata shortcut on {task}: field {col!r} beats prior out-of-sample",
                f"A content-agnostic classifier using only visible field {col!r}",
                f"Balance or stratify labels within each value of {col!r}, or if it is an intended "
                "domain signal, add it to allowed_signal_fields.",
                *_oos_logloss_gains(folds, classes, predict_col),
                margin=th.shortcut_min_logloss_gain,
                th=th,
                acc_margin=th.shortcut_min_acc_gain,
            )
        )

    low_card = _low_cardinality(cat_cols, labeled)
    if num_cols or low_card or has_prompts:

        def predict_joint(tr, te):
            encode = _meta_encoder(tr, num_cols, low_card, has_prompts)
            X_tr = encode(tr)
            if X_tr.shape[1] <= 1:
                return None
            y_tr = np.array([cls_to_i[it.label] for it in tr], dtype=int)
            return _fit_softmax_l2(X_tr, y_tr, len(classes), encode(te))

        used = [*num_cols, *low_card] + (["prompt_length"] if has_prompts else [])
        out.append(
            _shortcut_candidate(
                "QA-SHORTCUT-001",
                Severity.BLOCKER,
                f"{task}:joint_metadata",
                f"Joint metadata shortcut on {task} beats prior out-of-sample",
                f"A joint L2 softmax over non-content metadata ({', '.join(used[:8])})",
                "Jointly match or stratify labels across the predictive metadata strata.",
                *_oos_logloss_gains(folds, classes, predict_joint),
                margin=th.shortcut_min_logloss_gain,
                th=th,
            )
        )

    if has_prompts:

        def predict_lexical(tr, te):
            y_tr = np.array([cls_to_i[it.label] for it in tr], dtype=int)
            X_tr = _hash_bow(tr, th.lexical_hash_dims)
            return _fit_softmax_l2(
                X_tr, y_tr, len(classes), _hash_bow(te, th.lexical_hash_dims), 1.0
            )

        out.append(
            _shortcut_candidate(
                "QA-SHORTCUT-006",
                Severity.WARNING,
                f"{task}:surface_text",
                f"Surface-text baseline on {task} predicts labels from prompt words alone",
                "A bag-of-words classifier over prompt unigrams/bigrams (no reasoning, no knowledge)",
                "Inspect the highest-weight tokens for annotation artifacts (negation words, templated "
                "phrasing, answer-option wording) and rebalance or rewrite affected items. If the "
                "prompt legitimately contains the evidence, waive with a reason.",
                *_oos_logloss_gains(folds, classes, predict_lexical),
                margin=th.lexical_min_logloss_gain,
                th=th,
            )
        )
    out.append(_majority_candidate(task, labeled, classes, th))
    return [c for c in out if c is not None]


def _majority_candidate(
    task: str, labeled: list[ItemRecord], classes: list[str], th: Thresholds
) -> Candidate | None:
    """Gold-answer imbalance (e.g. MCQ answer-position bias) that a constant guess exploits."""
    if labeled[0].kind != "multiclass" or len(classes) < 2:
        return None
    counts = Counter(it.label for it in labeled)
    top, top_n = counts.most_common(1)[0]
    n = len(labeled)
    chance = 1.0 / len(classes)
    null_rate = min(0.999, chance + th.majority_class_margin)
    # Bonferroni over the K classes because the top class is chosen after looking at the data.
    p = min(1.0, len(classes) * binomtest(top_n, n, null_rate, alternative="greater").pvalue)

    def build(p_adj: float) -> Finding:
        return Finding(
            rule_id="QA-SHORTCUT-005",
            pillar="shortcuts",
            severity=Severity.WARNING,
            evidence_kind=EvidenceKind.STATISTICAL,
            title=f"Majority-class shortcut on {task}: always answering {top!r} scores {top_n / n:.0%}",
            summary=(
                f"{top_n}/{n} gold labels on {task!r} are {top!r} versus chance {chance:.0%} "
                f"(Holm-adjusted p={p_adj:.2g}). A constant guess beats chance by "
                f"{top_n / n - chance:+.0%} without reading the item."
            ),
            remediation=(
                "Balance the gold answer distribution (e.g. shuffle MCQ option order per item) and "
                "publish the majority-class baseline next to model scores."
            ),
            scope=f"{task}:majority_class",
            metrics={"majority_label": top, "majority_rate": round(top_n / n, 4), "chance": chance},
        )

    return Candidate(p, True, build)


def _regression_candidate(
    task: str, items: list[ItemRecord], allowed_signal: set[str], th: Thresholds
) -> Candidate | None:
    numeric = [
        it
        for it in items
        if isinstance(it.label, (int, float))
        and not isinstance(it.label, bool)
        and math.isfinite(float(it.label))
    ]
    if len(numeric) < MIN_LABELED_ITEMS:
        return None
    folds = _split_train_eval(numeric)
    if not folds:
        return None
    cat_cols, num_cols = _extract_meta_features(numeric, allowed_signal)
    low_card = _low_cardinality(cat_cols, numeric)
    has_prompts = any(it.prompt for it in numeric)
    if not (num_cols or low_card or has_prompts):
        return None

    se_gains: list[float] = []
    se_null: list[float] = []
    se_model: list[float] = []
    clusters: list[str] = []
    for tr, te in folds:
        encode = _meta_encoder(tr, num_cols, low_card, has_prompts)
        X_tr, X_te = encode(tr), encode(te)
        if X_tr.shape[1] <= 1:
            continue
        y_tr = np.array([float(it.label) for it in tr])
        reg = np.eye(X_tr.shape[1]) * 10.0
        reg[0, 0] = 0.0
        w = np.linalg.solve(X_tr.T @ X_tr + reg, X_tr.T @ y_tr)
        y_mean = float(np.mean(y_tr))
        for pred, it in zip(X_te @ w, te):
            e_m = (float(pred) - float(it.label)) ** 2
            e_0 = (y_mean - float(it.label)) ** 2
            se_model.append(e_m)
            se_null.append(e_0)
            se_gains.append(e_0 - e_m)
            clusters.append(it.cluster or it.item_id)
    mse_null = float(np.mean(se_null)) if se_null else 0.0
    if not se_gains or mse_null <= 1e-12:
        return None
    mse_model = float(np.mean(se_model))
    r2_oos = 1.0 - mse_model / mse_null
    test = cluster_mean_test(se_gains, clusters, th.min_clusters_for_inference)
    used = [*num_cols, *low_card] + (["prompt_length"] if has_prompts else [])

    def build(p_adj: float) -> Finding:
        return Finding(
            rule_id="QA-SHORTCUT-001",
            pillar="shortcuts",
            severity=Severity.BLOCKER,
            evidence_kind=EvidenceKind.STATISTICAL,
            title=f"Metadata shortcut on numeric task {task}: out-of-sample R^2={r2_oos:.3f}",
            summary=(
                f"A ridge regressor using only non-content metadata ({', '.join(used[:8])}) explains "
                f"R^2={r2_oos:.3f} of out-of-sample variance (MSE {mse_model:.4f} vs null "
                f"{mse_null:.4f}; Holm-adjusted p={p_adj:.2g})."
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

    return Candidate(test.p_value, r2_oos >= 0.15, build)


def _spikiness_findings(task: str, dist_items: list[ItemRecord], th: Thresholds) -> list[Finding]:
    max_probs = [max(float(v) for v in it.label.values()) for it in dist_items]
    mean_max = float(np.mean(max_probs))
    frac_spiky = float(np.mean([m >= 0.80 for m in max_probs]))
    if mean_max < th.spikiness_mean_max_prob or frac_spiky < th.spikiness_one_hot_fraction:
        return []
    return [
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
    ]


def _uniform_beats_reference_candidate(
    task: str, dist_items: list[ItemRecord], th: Thresholds
) -> Candidate | None:
    rows = [it for it in dist_items if it.reference_score is not None]
    if len(rows) < 10:
        return None
    unif_tvs = [
        0.5 * sum(abs(float(v) - 1.0 / len(it.label)) for v in it.label.values()) for it in rows
    ]
    ref_tvs = [float(it.reference_score) for it in rows]
    diffs = [r - u for r, u in zip(ref_tvs, unif_tvs)]  # positive = uniform beats reference
    test = cluster_mean_test(
        diffs, [it.cluster or it.item_id for it in rows], th.min_clusters_for_inference
    )

    def build(p_adj: float) -> Finding:
        return Finding(
            rule_id="QA-SHORTCUT-003",
            pillar="shortcuts",
            severity=Severity.BLOCKER,
            evidence_kind=EvidenceKind.STATISTICAL,
            title=f"Zero-knowledge uniform (1/K) beats published reference baseline on {task}",
            summary=(
                f"On {task!r}, pure Uniform 1/K achieves TV={np.mean(unif_tvs):.4f}, beating the "
                f"declared reference baseline TV={np.mean(ref_tvs):.4f} by {test.mean:.4f} "
                f"(95% CI [{test.ci95[0]:.4f}, {test.ci95[1]:.4f}], Holm-adjusted p={p_adj:.2g})."
            ),
            remediation=(
                "Use min(reference, uniform) or an empirical-Bayes constant baseline so zero-knowledge "
                "uniform punting always receives <= 0 skill."
            ),
            scope=task,
            metrics={
                "uniform_tv": round(float(np.mean(unif_tvs)), 4),
                "reference_tv": round(float(np.mean(ref_tvs)), 4),
                "gain_over_reference": round(test.mean, 4),
            },
        )

    return Candidate(test.p_value, True, build)


def _declared_confound_findings(dataset: DatasetBundle, th: Thresholds) -> list[Finding]:
    findings = []
    for task, decl in sorted(dataset.declared_baselines.items()):
        for bname, info in decl.items():
            if not isinstance(info, dict) or not info.get("is_confound"):
                continue
            val = float(info["value"])
            chance = float(info.get("chance", 0.5))
            if val - chance < th.shortcut_min_auroc_gain:
                continue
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


def audit_shortcuts_and_selection(
    dataset: DatasetBundle | None, thresholds: Thresholds
) -> list[Finding]:
    """Run Pillar 2 across every task; all statistical probes share one Holm-corrected family."""
    if dataset is None or (not dataset.items and not dataset.declared_baselines):
        return []
    by_task: dict[str, list[ItemRecord]] = defaultdict(list)
    for it in dataset.items:
        by_task[it.task].append(it)

    candidates: list[Candidate] = []
    descriptive: list[Finding] = []
    for task, items in sorted(by_task.items()):
        candidates.extend(
            _classification_candidates(task, items, dataset.allowed_signal_fields, thresholds)
        )
        reg = _regression_candidate(task, items, dataset.allowed_signal_fields, thresholds)
        if reg is not None:
            candidates.append(reg)
        dist_items = [
            it
            for it in items
            if it.kind == "distribution" and isinstance(it.label, dict) and len(it.label) >= 2
        ]
        if dist_items:
            descriptive.extend(_spikiness_findings(task, dist_items, thresholds))
            unif = _uniform_beats_reference_candidate(task, dist_items, thresholds)
            if unif is not None:
                candidates.append(unif)

    return (
        holm_select(candidates, thresholds.significance_alpha)
        + descriptive
        + _declared_confound_findings(dataset, thresholds)
    )
