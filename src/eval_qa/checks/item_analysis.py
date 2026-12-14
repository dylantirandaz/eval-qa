"""Item analysis across models: likely wrong gold answers and items that behave backwards.

* QA-ITEM-001 consensus disagreement: several models that score above the median elsewhere
  give the same answer, and it is not the gold answer. This is how label errors in MMLU and
  GSM8K were surfaced; each flagged item needs human adjudication (adversarial items built
  around a common misconception will also appear).
* QA-ITEM-002 negative discrimination: on this item, weaker models (by accuracy on the other
  items) succeed more often than stronger ones. Items are screened with Benjamini-Hochberg
  false-discovery control, since thousands of items are tested at once. This needs many models
  with repeated rollouts (in simulation: ~95% recall at 30 models x 5 rollouts, none at 10); it does not find wrong gold labels, which nearly every model fails.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import t as student_t

from eval_qa.checks.data_hygiene import normalize_text
from eval_qa.config import Thresholds
from eval_qa.schema import DatasetBundle, EvidenceKind, Finding, RunBundle, Severity, TrialRecord

PILLAR = "item_analysis"
WITNESS_LIMIT = 15
MAX_RAW_ANSWER_CHARS = 80
CORRECT_SCORE = 0.5


def _correct(tr: TrialRecord) -> bool:
    if tr.success is not None:
        return tr.success
    return tr.score is not None and tr.score >= CORRECT_SCORE


def _answer_key(tr: TrialRecord) -> str | None:
    """The model's final answer: the parsed prediction, else a short raw output."""
    if tr.parsed_prediction is not None:
        return normalize_text(str(tr.parsed_prediction)) or None
    if tr.raw_output and len(tr.raw_output) <= MAX_RAW_ANSWER_CHARS:
        return normalize_text(tr.raw_output) or None
    return None


def _outcomes(runs: RunBundle) -> dict[str, dict[str, list[TrialRecord]]]:
    """item -> model -> trials."""
    table: dict[str, dict[str, list[TrialRecord]]] = defaultdict(lambda: defaultdict(list))
    for tr in runs.trials:
        if tr.score is not None or tr.success is not None:
            table[tr.item_id][tr.model].append(tr)
    return table


def _accuracy(table: dict[str, dict[str, list[TrialRecord]]]) -> dict[str, dict[str, float]]:
    """model -> item -> share of correct rollouts."""
    acc: dict[str, dict[str, float]] = defaultdict(dict)
    for item, by_model in table.items():
        for model, trials in by_model.items():
            acc[model][item] = sum(map(_correct, trials)) / len(trials)
    return acc


def _strong_models(acc: dict[str, dict[str, float]], limit: int) -> set[str]:
    """The best models by accuracy: at most `limit`, and never the weaker half. Agreement among
    the strongest few separates label errors best (MMLU-Redux: AUROC 0.84 at top 10)."""
    ranked = sorted(acc, key=lambda m: (-float(np.mean(list(acc[m].values()))), m))
    return set(ranked[: min(limit, math.ceil(len(ranked) / 2))])


def _modal_answer(trials: list[TrialRecord]) -> tuple[str, bool] | None:
    """A model's most common answer on an item across rollouts, and whether it was graded correct."""
    answers = [(key, _correct(t)) for t in trials if (key := _answer_key(t)) is not None]
    if not answers:
        return None
    return Counter(answers).most_common(1)[0][0]


def _consensus_suspect(by_model: dict[str, list[TrialRecord]], strong: set[str], th) -> dict | None:
    wrong_answers: Counter[str] = Counter()
    answered = 0
    for model in sorted(strong & set(by_model)):
        modal = _modal_answer(by_model[model])
        if modal is None:
            continue
        answered += 1
        if not modal[1]:
            wrong_answers[modal[0]] += 1
    if not wrong_answers:
        return None
    answer, count = wrong_answers.most_common(1)[0]
    if count < th.consensus_min_models or count / answered < th.consensus_min_share:
        return None
    return {"consensus": answer, "agreeing_models": count, "strong_models_answering": answered}


def _consensus_findings(dataset: DatasetBundle, runs: RunBundle, th: Thresholds) -> list[Finding]:
    table = _outcomes(runs)
    strong = _strong_models(_accuracy(table), th.consensus_strong_models)
    gold = {it.item_id: it.label for it in dataset.items if it.label is not None}
    suspects = []
    for item_id, by_model in sorted(table.items()):
        if item_id in gold and (suspect := _consensus_suspect(by_model, strong, th)):
            suspects.append({"item_id": item_id, "gold": gold[item_id], **suspect})
    if not suspects:
        return []
    suspects.sort(key=lambda s: (-s["agreeing_models"], s["item_id"]))
    return [
        Finding(
            rule_id="QA-ITEM-001",
            pillar=PILLAR,
            severity=Severity.WARNING,
            evidence_kind=EvidenceKind.HEURISTIC,
            title=f"{len(suspects)} item(s) where strong models agree on a non-gold answer",
            summary=f"On these items, at least {th.consensus_min_models} of the strongest "
            f"{len(strong)} models (and {100 * th.consensus_min_share:.0f}% of those answering) "
            "give the same answer, which differs from the gold label. This is a ranked list "
            "for adjudication: on MMLU-Redux about 4 in 10 such items had expert-confirmed wrong "
            "labels; most of the rest were items built around a misconception strong models share.",
            remediation="Adjudicate the listed items (ranked by agreement) and fix wrong labels.",
            scope=dataset.name,
            metrics={"items": len(suspects), "share_of_items": round(len(suspects) / len(gold), 4)},
            witness={"sample": suspects},  # complete: every item needs adjudication
        )
    ]


def _benjamini_hochberg(p_values: list[float], q: float) -> list[bool]:
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    cutoff = 0
    for rank, idx in enumerate(order, start=1):
        if p_values[idx] <= q * rank / len(p_values):
            cutoff = rank
    selected = set(order[:cutoff])
    return [i in selected for i in range(len(p_values))]


def _discrimination(acc: dict[str, dict[str, float]], item: str) -> tuple[float, int] | None:
    models = [m for m in acc if item in acc[m] and len(acc[m]) > 1]
    if len(models) < 3:
        return None
    outcome = np.array([acc[m][item] for m in models])
    ability = np.array(
        [(sum(acc[m].values()) - acc[m][item]) / (len(acc[m]) - 1) for m in models]
    )  # leave-one-out, so the item does not correlate with itself
    if outcome.std() == 0 or ability.std() == 0:
        return None
    return float(np.corrcoef(outcome, ability)[0, 1]), len(models)


def _discrimination_findings(runs: RunBundle, th: Thresholds) -> list[Finding]:
    acc = _accuracy(_outcomes(runs))
    items = sorted({i for v in acc.values() for i in v})
    rows = []
    for item in items:
        result = _discrimination(acc, item)
        if result is None or result[1] < th.discrimination_min_models:
            continue
        r, n = result
        t_stat = r * math.sqrt((n - 2) / max(1e-12, 1 - r * r))
        rows.append((item, r, n, float(student_t.cdf(t_stat, n - 2))))  # H1: r < 0
    flags = _benjamini_hochberg([row[3] for row in rows], th.discrimination_fdr)
    flagged = [
        {"item_id": item, "r": round(r, 3), "models": n}
        for (item, r, n, _), keep in zip(rows, flags)
        if keep
    ]
    if not flagged:
        return []
    return [
        Finding(
            rule_id="QA-ITEM-002",
            pillar=PILLAR,
            severity=Severity.WARNING,
            evidence_kind=EvidenceKind.STATISTICAL,
            title=f"{len(flagged)} item(s) where weaker models outperform stronger ones",
            summary="Success on these items correlates negatively with models' accuracy on the "
            f"rest of the eval (Benjamini-Hochberg FDR {th.discrimination_fdr}). Typical causes: "
            "a grader that rejects better answers, a gold label matching a popular "
            "misconception, or an item that rewards a superficial pattern.",
            remediation="Inspect what strong models answered on these items versus the gold.",
            scope=runs.name,
            metrics={"items": len(flagged), "items_tested": len(rows)},
            witness={"sample": flagged[:WITNESS_LIMIT]},
        )
    ]


def has_item_signal(dataset: DatasetBundle | None, runs: RunBundle | None) -> bool:
    if runs is None or dataset is None or not runs.higher_is_better:
        return False
    return len({tr.model for tr in runs.trials}) >= 3 and any(
        it.label is not None for it in dataset.items
    )


def audit_item_analysis(
    dataset: DatasetBundle | None, runs: RunBundle | None, thresholds: Thresholds
) -> list[Finding]:
    if not has_item_signal(dataset, runs):
        return []
    return [
        *_consensus_findings(dataset, runs, thresholds),
        *_discrimination_findings(runs, thresholds),
    ]
