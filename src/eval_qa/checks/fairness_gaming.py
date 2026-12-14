"""Pillar 5: Multi-model elicitation fairness, prediction-level gaming, and web-trace contamination."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from urllib.parse import urlparse

import numpy as np

from eval_qa.config import Thresholds
from eval_qa.schema import EvidenceKind, Finding, RunBundle, Severity, TrialRecord

OPAQUE_REDIRECT_HOSTS = (
    "vertexaisearch.cloud.google.com",
    "grounding-api-redirect",
)


def _extract_dist(obj) -> dict[str, float] | None:
    if isinstance(obj, dict):
        if "probabilities" in obj and isinstance(obj["probabilities"], dict):
            obj = obj["probabilities"]
        if len(obj) >= 2 and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
            for v in obj.values()
        ):
            return {str(k): float(v) for k, v in obj.items()}
    return None


def _is_exact_uniform(dist: dict[str, float], tol: float = 1e-3) -> bool:
    u = 1.0 / len(dist)
    return 0.5 * sum(abs(v - u) for v in dist.values()) < tol


def audit_fairness_and_gaming(runs: RunBundle | None, thresholds: Thresholds) -> list[Finding]:
    if runs is None or not runs.trials:
        return []
    findings: list[Finding] = []
    by_model: dict[str, list[TrialRecord]] = defaultdict(list)
    for tr in runs.trials:
        by_model[tr.model].append(tr)

    # 1. Search / tool query budget asymmetry across models (e.g. 8.81 vs 2.81 queries/item)
    for field_name, label in (("search_queries", "search query"), ("tool_calls", "tool call")):
        means = {}
        for model, trs in sorted(by_model.items()):
            vals = [getattr(tr, field_name) for tr in trs if getattr(tr, field_name) is not None]
            if len(vals) >= 10:
                means[model] = float(np.mean(vals))
        positive = {m: v for m, v in means.items() if v > 0}
        if len(positive) >= 2:
            hi_m = max(positive, key=positive.get)
            lo_m = min(positive, key=positive.get)
            ratio = positive[hi_m] / positive[lo_m]
            if ratio >= thresholds.query_budget_ratio_blocker:
                findings.append(
                    Finding(
                        rule_id="QA-FAIR-001",
                        pillar="fairness_gaming",
                        severity=Severity.BLOCKER,
                        evidence_kind=EvidenceKind.STATISTICAL,
                        title=f"Large {label} budget asymmetry across models ({ratio:.2f}x)",
                        summary=(
                            f"Mean {label}s per item differ by {ratio:.2f}x across tool-enabled models "
                            f"({hi_m}: {positive[hi_m]:.2f} vs {lo_m}: {positive[lo_m]:.2f}), confounding "
                            "tool budget with model capability."
                        ),
                        remediation=f"Enforce an identical hard {label} cap through a shared proxy/tool across all models.",
                        scope=f"{runs.name}:{field_name}",
                        metrics={
                            "ratio": round(ratio, 3),
                            "means": {k: round(v, 3) for k, v in positive.items()},
                        },
                    )
                )

    # 2. Provider elicitation asymmetry (schema enforcement drop rate & output token cap differences)
    schema_rates = {}
    token_caps: dict[str, set[int]] = {}
    for model, trs in sorted(by_model.items()):
        se = [tr.schema_enforced for tr in trs if tr.schema_enforced is not None]
        if se:
            schema_rates[model] = float(np.mean(se))
        caps = {int(tr.max_output_tokens) for tr in trs if tr.max_output_tokens is not None}
        if caps:
            token_caps[model] = caps

    if len(schema_rates) >= 2 and (max(schema_rates.values()) - min(schema_rates.values())) >= 0.05:
        findings.append(
            Finding(
                rule_id="QA-FAIR-002",
                pillar="fairness_gaming",
                severity=Severity.WARNING,
                evidence_kind=EvidenceKind.PROOF,
                title="Asymmetric structured-output schema enforcement across models",
                summary=(
                    f"Schema enforcement rate varies across models ({schema_rates}), causing uneven "
                    "format-failure rates on complex items."
                ),
                remediation="Align structured-output constraints across providers or log and control schema-fallback items separately.",
                scope=runs.name,
                metrics={
                    "schema_enforcement_rate": {k: round(v, 4) for k, v in schema_rates.items()}
                },
            )
        )

    if len(token_caps) >= 2 and len({tuple(sorted(v)) for v in token_caps.values()}) > 1:
        findings.append(
            Finding(
                rule_id="QA-FAIR-002",
                pillar="fairness_gaming",
                severity=Severity.WARNING,
                evidence_kind=EvidenceKind.PROOF,
                title="Unequal max_output_tokens budgets across models",
                summary=f"Models were evaluated with different output token caps: { {k: sorted(v) for k, v in token_caps.items()} }.",
                remediation="Standardize output token caps across models (accounting for shared thinking tokens).",
                scope=runs.name,
                metrics={"max_output_tokens": {k: sorted(v) for k, v in token_caps.items()}},
            )
        )

    # 3. Exact-uniform punting and silent probability rescaling per model
    for model, trs in sorted(by_model.items()):
        dists = []
        raw_sum_off = 0
        raw_dist_total = 0
        for tr in trs:
            if not tr.valid:
                continue
            d = _extract_dist(tr.parsed_prediction)
            if d is not None:
                dists.append(d)
            if tr.raw_output:
                try:
                    raw_obj = json.loads(tr.raw_output)
                except (ValueError, TypeError):
                    raw_obj = None
                rd = _extract_dist(raw_obj)
                if rd is not None:
                    raw_dist_total += 1
                    if abs(sum(rd.values()) - 1.0) > 1e-2:
                        raw_sum_off += 1

        if len(dists) >= 10:
            punt_rate = float(np.mean([_is_exact_uniform(d) for d in dists]))
            if punt_rate >= thresholds.uniform_punt_rate_warning:
                findings.append(
                    Finding(
                        rule_id="QA-GAME-001",
                        pillar="fairness_gaming",
                        severity=Severity.WARNING,
                        evidence_kind=EvidenceKind.STATISTICAL,
                        title=f"High exact-uniform (1/K) punting rate for {model} ({100 * punt_rate:.1f}%)",
                        summary=(
                            f"Model {model!r} predicted exact uniform (1/K) on {100 * punt_rate:.1f}% "
                            f"of valid distributional items ({int(round(punt_rate * len(dists)))}/{len(dists)})."
                        ),
                        remediation="Report per-model uniform punt rates on the leaderboard and verify that uniform punting receives <= 0 skill.",
                        scope=f"{runs.name}:{model}",
                        metrics={"uniform_punt_rate": round(punt_rate, 4), "n_items": len(dists)},
                    )
                )

        if raw_dist_total >= 10:
            resc_rate = raw_sum_off / raw_dist_total
            if resc_rate >= thresholds.rescaled_rate_warning:
                findings.append(
                    Finding(
                        rule_id="QA-GAME-002",
                        pillar="fairness_gaming",
                        severity=Severity.BLOCKER,
                        evidence_kind=EvidenceKind.PROOF,
                        title=f"Silent probability rescaling accepted for {model} ({100 * resc_rate:.1f}% off-sum)",
                        summary=(
                            f"{raw_sum_off}/{raw_dist_total} ({100 * resc_rate:.1f}%) raw distributional responses "
                            f"from {model!r} had |sum(p) - 1| > 0.01 yet were scored as valid."
                        ),
                        remediation="Reject probability vectors outside sum tolerance (e.g. 1e-6) without silent renormalization, or record raw sums explicitly.",
                        scope=f"{runs.name}:{model}",
                        metrics={
                            "off_sum_count": raw_sum_off,
                            "total": raw_dist_total,
                            "rate": round(resc_rate, 4),
                        },
                    )
                )

    # 4. Post-hoc argmax/power-sharpening rank-flip audit on distributional TV predictions
    # Requires ground-truth distribution stored in trial.extra["gold_distribution"]
    sharpen_orig: dict[str, list[float]] = defaultdict(list)
    sharpen_argmax: dict[str, list[float]] = defaultdict(list)
    for tr in runs.trials:
        if not tr.valid:
            continue
        gold = _extract_dist(tr.extra.get("gold_distribution"))
        pred = _extract_dist(tr.parsed_prediction)
        if gold is None or pred is None or set(gold) != set(pred):
            continue
        orig_tv = 0.5 * sum(abs(pred[k] - gold[k]) for k in gold)
        top_k = max(sorted(pred), key=lambda k: pred[k])
        sharp_tv = 0.5 * sum(abs((1.0 if k == top_k else 0.0) - gold[k]) for k in gold)
        sharpen_orig[tr.model].append(orig_tv)
        sharpen_argmax[tr.model].append(sharp_tv)

    if len(sharpen_orig) >= 2:
        orig_means = {m: float(np.mean(vs)) for m, vs in sharpen_orig.items() if len(vs) >= 10}
        sharp_means = {m: float(np.mean(vs)) for m, vs in sharpen_argmax.items() if len(vs) >= 10}
        if len(orig_means) >= 2:
            orig_rank = sorted(orig_means, key=orig_means.get)
            sharp_rank = sorted(sharp_means, key=sharp_means.get)
            gains = {m: orig_means[m] - sharp_means[m] for m in orig_means}
            max_gain_m = max(gains, key=gains.get)
            if orig_rank != sharp_rank and gains[max_gain_m] >= thresholds.sharpening_gain_blocker:
                findings.append(
                    Finding(
                        rule_id="QA-GAME-003",
                        pillar="fairness_gaming",
                        severity=Severity.BLOCKER,
                        evidence_kind=EvidenceKind.STATISTICAL,
                        title="Post-hoc argmax sharpening reverses leaderboard rankings",
                        summary=(
                            f"Simply converting predicted distributions to 1-hot argmax improves {max_gain_m!r} "
                            f"TV by {gains[max_gain_m]:.4f} ({orig_means[max_gain_m]:.4f} to {sharp_means[max_gain_m]:.4f}) "
                            f"and flips leaderboard order from {orig_rank} to {sharp_rank}."
                        ),
                        remediation="Fix target spikiness selection bias and evaluate with a proper scoring rule (JSD/log-loss) alongside TV.",
                        scope=runs.name,
                        metrics={
                            "orig_rank": orig_rank,
                            "sharp_rank": sharp_rank,
                            "max_sharpen_gain": round(gains[max_gain_m], 4),
                        },
                    )
                )

    # 5. Web-trace contamination, opaque redirect URLs, and source-portal lookup audit
    for model, trs in sorted(by_model.items()):
        all_urls = [u for tr in trs for u in tr.urls if u]
        if not all_urls:
            continue
        if runs.self_contamination_domains:
            self_hits = [
                u
                for u in all_urls
                if any(dom in u.lower() for dom in runs.self_contamination_domains)
            ]
            if self_hits:
                findings.append(
                    Finding(
                        rule_id="QA-WEB-001",
                        pillar="fairness_gaming",
                        severity=Severity.BLOCKER,
                        evidence_kind=EvidenceKind.PROOF,
                        title=f"Self-contamination detected in web trace for {model}",
                        summary=f"Model {model!r} fetched {len(self_hits)} URL(s) matching benchmark/leaderboard domains.",
                        remediation="Block benchmark domains and repositories at the search proxy and invalidate contaminated trials.",
                        scope=f"{runs.name}:{model}",
                        witness={"sample_urls": self_hits[:5]},
                    )
                )
        opaque = [u for u in all_urls if any(h in u.lower() for h in OPAQUE_REDIRECT_HOSTS)]
        opaque_frac = len(opaque) / len(all_urls)
        if opaque_frac >= thresholds.opaque_url_fraction_warning:
            findings.append(
                Finding(
                    rule_id="QA-WEB-002",
                    pillar="fairness_gaming",
                    severity=Severity.WARNING,
                    evidence_kind=EvidenceKind.PROOF,
                    title=f"Opaque un-auditable redirect URLs in web trace for {model} ({100 * opaque_frac:.1f}%)",
                    summary=(
                        f"{len(opaque)}/{len(all_urls)} logged URLs for {model!r} are opaque provider redirects "
                        "(e.g. vertexaisearch), making source-leakage auditing impossible."
                    ),
                    remediation="Resolve redirect URLs at collection time or route all models through a unified auditable search tool.",
                    scope=f"{runs.name}:{model}",
                    metrics={"opaque_fraction": round(opaque_frac, 4), "total_urls": len(all_urls)},
                )
            )
        if runs.source_portal_domains:
            items_hitting_portal = sum(
                1
                for tr in trs
                if any(
                    any(
                        dom in (urlparse(u).netloc or u).lower()
                        for dom in runs.source_portal_domains
                    )
                    for u in tr.urls
                )
            )
            portal_rate = items_hitting_portal / len(trs)
            if portal_rate >= 0.25:
                findings.append(
                    Finding(
                        rule_id="QA-WEB-003",
                        pillar="fairness_gaming",
                        severity=Severity.DISCLOSURE,
                        evidence_kind=EvidenceKind.PROOF,
                        title=f"Open-book source-portal lookup detected for {model} ({100 * portal_rate:.1f}% of items)",
                        summary=(
                            f"Model {model!r} queried source data portals on {items_hitting_portal}/{len(trs)} items. "
                            "Treat this track as open-book retrieval rather than closed-book reasoning."
                        ),
                        remediation="Label web runs as open-book retrieval or blind study accessions/IDs in prompts.",
                        scope=f"{runs.name}:{model}",
                        metrics={"portal_item_rate": round(portal_rate, 4)},
                    )
                )

    return findings
