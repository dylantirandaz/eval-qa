"""Dataset hygiene: duplicated and near-duplicated items, conflicting gold labels, broken options.

These defects apply to every eval type (MCQ, short answer, code, agentic, judge-graded) and are
the most common faults in published benchmarks: a duplicated item double-counts, a duplicate with
two different gold answers guarantees a wrong label, and a test item copied from train/dev turns a
held-out score into a memorization score.
"""

from __future__ import annotations

import difflib
import re
import unicodedata
from collections import defaultdict
from itertools import combinations
from typing import Any

import numpy as np

from eval_qa.config import Thresholds
from eval_qa.schema import DatasetBundle, EvidenceKind, Finding, ItemRecord, Severity

PILLAR = "data_hygiene"
WITNESS_LIMIT = 10
# Character n-grams: benchmark items are short, and one edited word in a 20-word question
# would change a quarter of its word n-grams but only a small share of its character n-grams.
SHINGLE_CHARS = 5
MINHASH_PERMUTATIONS = 64
MINHASH_BANDS = 16
MAX_BUCKET_SIZE = 200  # a bucket this large is boilerplate shared by many items, not a duplicate
MIN_CHARS_FOR_NEAR_DUP = 40
HASH_MASK = (1 << 64) - 1
MINHASH_SEED = 0
# 64 permutations estimate Jaccard with sd <= 0.0625; 0.15 slack keeps true matches (~2.4 sd).
SIGNATURE_SLACK = 0.15
PAIR_CHUNK = 50_000  # ~25 MB of signatures per side per chunk

# Only punctuation that never changes meaning is dropped. Operators, signs, brackets and
# non-Latin letters stay: "sqrt(2)+sqrt(3)" vs "sqrt(2)*sqrt(3)", "-1" vs "1", "J << a" vs
# "J >> a" and "nα" vs "nβ" are different items or options.
# "." and "," are kept between digits (3.5 is not 35)
_SOFT_PUNCT = re.compile("(?<!\\d)[.,](?!\\d)|[;:!?'\"`‘’“”]")
_DASHES = str.maketrans({"−": "-", "–": "-", "—": "-", "‐": "-", "‑": "-"})
_SPACE = re.compile(r"\s+")
_SPACE_AROUND_SYMBOL = re.compile(r"\s*([^\w\s])\s*")
MAX_TYPO_EDITS = 2
SHORT_WORD = 5
MIN_TYPO_WORD = 3  # one- and two-letter words are usually symbols (f vs g), not misspellings


def normalize_text(text: str) -> str:
    """Case-, accent-, spacing- and soft-punctuation-insensitive form used for matching."""
    decomposed = unicodedata.normalize("NFKD", text.translate(_DASHES))
    unaccented = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    stripped = _SOFT_PUNCT.sub(" ", unaccented.casefold())
    return _SPACE_AROUND_SYMBOL.sub(r"\1", _SPACE.sub(" ", stripped)).strip()


def _edit_distance(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def _is_typo(a: str, b: str) -> bool:
    if not (a.isalpha() and b.isalpha()) or min(len(a), len(b)) < MIN_TYPO_WORD:
        return False
    allowed = 1 if min(len(a), len(b)) <= SHORT_WORD else MAX_TYPO_EDITS
    return _edit_distance(a, b) <= allowed


def surface_variants(text_a: str, text_b: str) -> bool:
    """True when two normalized texts differ only by typos: no changed number, symbol or word.
    Minimal pairs (n=6 vs n=10, fixed vs random effects, << vs >>) are not surface variants."""
    a, b = text_a.split(), text_b.split()
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        if tag != "replace" or i2 - i1 != j2 - j1:
            return False
        if not all(_is_typo(x, y) for x, y in zip(a[i1:i2], b[j1:j2])):
            return False
    return True


def _item_text(item: ItemRecord) -> str:
    options = " | ".join(item.choices) if item.choices else ""
    return normalize_text(f"{item.prompt} {options}")


def _finding(
    rule_id: str,
    severity: Severity,
    title: str,
    summary: str,
    fix: str,
    evidence_kind: EvidenceKind = EvidenceKind.PROOF,
    **kw,
) -> Finding:
    return Finding(
        rule_id=rule_id,
        pillar=PILLAR,
        severity=severity,
        evidence_kind=evidence_kind,
        title=title,
        summary=summary,
        remediation=fix,
        **kw,
    )


def _exact_groups(items: list[ItemRecord]) -> list[list[ItemRecord]]:
    groups: dict[str, list[ItemRecord]] = defaultdict(list)
    for item in items:
        text = _item_text(item)
        if text:
            groups[(item.task, text)].append(item)
    return [g for g in groups.values() if len(g) > 1]


def _label_key(label: Any) -> str:
    return normalize_text(str(label)) if label is not None else ""


def _exact_duplicate_findings(dataset: DatasetBundle) -> list[Finding]:
    """QA-DATA-001 conflicting labels, QA-DATA-002 repeated items, QA-DATA-003 cross-split copies."""
    conflicting, repeated, cross_split = [], [], []
    for group in _exact_groups(dataset.items):
        ids = [it.item_id for it in group]
        labels = {_label_key(it.label) for it in group if it.label is not None}
        splits = sorted({it.split for it in group})
        if len(labels) > 1:
            conflicting.append({"item_ids": ids, "labels": [it.label for it in group]})
        if len(splits) > 1:
            cross_split.append({"item_ids": ids, "splits": splits})
        elif len(labels) <= 1:
            repeated.append(ids)
    findings = []
    if conflicting:
        findings.append(
            _finding(
                "QA-DATA-001",
                Severity.BLOCKER,
                f"{len(conflicting)} duplicated item group(s) carry conflicting gold labels",
                "The same question (after normalizing case, punctuation and whitespace) has more "
                "than one gold answer, so at least one label is wrong for every such group.",
                "Adjudicate each group, fix the wrong label, and keep one copy.",
                scope=dataset.name,
                metrics={"groups": len(conflicting)},
                witness={"sample": conflicting[:WITNESS_LIMIT]},
            )
        )
    if cross_split:
        findings.append(_cross_split_finding(dataset, cross_split, exact=True))
    if repeated:
        n_extra = sum(len(ids) - 1 for ids in repeated)
        findings.append(
            _finding(
                "QA-DATA-002",
                Severity.WARNING,
                f"{n_extra} redundant duplicate item(s) within a split",
                f"{len(repeated)} question(s) appear more than once with the same label, so they "
                "count multiple times in the score and shrink the effective sample size.",
                "Drop the copies, or give them a shared cluster id so CIs account for them.",
                scope=dataset.name,
                metrics={"groups": len(repeated), "redundant_items": n_extra},
                witness={"sample": repeated[:WITNESS_LIMIT]},
            )
        )
    return findings


def _cross_split_finding(
    dataset: DatasetBundle, pairs: list[dict[str, Any]], *, exact: bool
) -> Finding:
    kind = "Exact" if exact else "Near"
    return _finding(
        "QA-DATA-003",
        Severity.BLOCKER if exact else Severity.WARNING,
        f"{kind}-duplicate items shared across splits ({len(pairs)})",
        f"{len(pairs)} item group(s) appear in more than one split, so held-out scores partly "
        "measure memorization of training or development data.",
        "Deduplicate across splits before release; remove the copies from the held-out split.",
        scope=dataset.name,
        evidence_kind=EvidenceKind.PROOF if exact else EvidenceKind.HEURISTIC,
        metrics={"groups": len(pairs)},
        witness={"sample": pairs[:WITNESS_LIMIT]},
    )


def _shingles(text: str) -> set[int]:
    """Hashed character n-grams. Hashes only need to agree within one process, so the builtin
    (per-process salted) string hash is enough and much faster than a cryptographic digest."""
    if len(text) <= SHINGLE_CHARS:
        return {hash(text) & HASH_MASK}
    return {
        hash(text[i : i + SHINGLE_CHARS]) & HASH_MASK for i in range(len(text) - SHINGLE_CHARS + 1)
    }


_RNG = np.random.default_rng(MINHASH_SEED)
# Multiply-shift hash family: odd multipliers, arithmetic wraps modulo 2**64.
_MULTIPLIERS = _RNG.integers(1, 2**63, size=MINHASH_PERMUTATIONS, dtype=np.uint64) | np.uint64(1)
_OFFSETS = _RNG.integers(0, 2**63, size=MINHASH_PERMUTATIONS, dtype=np.uint64)


def _minhash(shingles: set[int]) -> np.ndarray:
    values = np.fromiter(shingles, dtype=np.uint64, count=len(shingles))
    hashed = np.multiply.outer(_MULTIPLIERS, values) + _OFFSETS[:, None]
    return hashed.min(axis=1)


def _candidate_pairs(signatures: np.ndarray) -> np.ndarray:
    """LSH banding, then a vectorized signature-agreement prefilter. Returns (k, 2) row indices
    of pairs whose estimated Jaccard is within SIGNATURE_SLACK of the threshold or above."""
    rows = MINHASH_PERMUTATIONS // MINHASH_BANDS
    buckets: dict[tuple[int, bytes], list[int]] = defaultdict(list)
    for idx, signature in enumerate(signatures):
        for band in range(MINHASH_BANDS):
            buckets[(band, signature[band * rows : (band + 1) * rows].tobytes())].append(idx)
    pairs: set[tuple[int, int]] = set()
    for members in buckets.values():
        if 1 < len(members) <= MAX_BUCKET_SIZE:
            pairs.update(combinations(members, 2))
    return np.array(sorted(pairs), dtype=np.int64).reshape(-1, 2)


def _likely_pairs(signatures: np.ndarray, threshold: float) -> list[tuple[int, int]]:
    pairs = _candidate_pairs(signatures)
    kept: list[tuple[int, int]] = []
    for start in range(0, len(pairs), PAIR_CHUNK):  # bounded memory at any candidate count
        chunk = pairs[start : start + PAIR_CHUNK]
        estimated = (signatures[chunk[:, 0]] == signatures[chunk[:, 1]]).mean(axis=1)
        kept.extend((int(a), int(b)) for a, b in chunk[estimated >= threshold - SIGNATURE_SLACK])
    return kept


def _jaccard(a: set[int], b: set[int]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def _near_duplicate_findings(dataset: DatasetBundle, th: Thresholds) -> list[Finding]:
    """QA-DATA-004 near-duplicates with different labels; QA-DATA-003 near-copies across splits."""
    by_id = {it.item_id: it for it in dataset.items}
    all_texts = {it.item_id: _item_text(it) for it in dataset.items}
    texts = {i: t for i, t in all_texts.items() if len(t) >= MIN_CHARS_FOR_NEAR_DUP}
    if len(texts) < 2:
        return []
    ids = list(texts)
    shingles = {item_id: _shingles(text) for item_id, text in texts.items()}
    signatures = np.stack([_minhash(shingles[item_id]) for item_id in ids])
    conflicting, cross_split = [], []
    for ai, bi in _likely_pairs(signatures, th.near_duplicate_jaccard):
        a, b = sorted((ids[ai], ids[bi]))
        ia, ib = by_id[a], by_id[b]
        if ia.task != ib.task or texts[a] == texts[b]:
            continue  # exact duplicates are reported by the exact pass
        similarity = _jaccard(shingles[a], shingles[b])
        if similarity < th.near_duplicate_jaccard:
            continue
        pair = {"item_ids": [a, b], "jaccard": round(similarity, 3)}
        if ia.split != ib.split:
            cross_split.append({**pair, "splits": [ia.split, ib.split]})
        labels_differ = ia.label is not None and _label_key(ia.label) != _label_key(ib.label)
        if labels_differ and surface_variants(texts[a], texts[b]):
            conflicting.append({**pair, "labels": [ia.label, ib.label]})
    findings = []
    if cross_split:
        findings.append(_cross_split_finding(dataset, cross_split, exact=False))
    if conflicting:
        findings.append(
            _finding(
                "QA-DATA-004",
                Severity.WARNING,
                f"{len(conflicting)} near-duplicate item pair(s) with different gold labels",
                "Items that differ only by typos or formatting (no changed number, symbol or "
                "word) have different gold answers, so at least one label is likely wrong.",
                "Review each pair and fix the wrong label, or merge the duplicates.",
                scope=dataset.name,
                evidence_kind=EvidenceKind.HEURISTIC,
                metrics={"pairs": len(conflicting)},
                witness={"sample": conflicting[:WITNESS_LIMIT]},
            )
        )
    return findings


def _item_problems(item: ItemRecord) -> list[str]:
    problems = []
    if not item.prompt.strip():
        problems.append("empty prompt")
    if item.label is None and item.kind != "agent":
        problems.append("missing gold label")
    if item.classes and item.kind == "multiclass" and item.label is not None:
        if _label_key(item.label) not in {_label_key(c) for c in item.classes}:
            problems.append(f"gold label {item.label!r} is not one of the classes")
    if item.choices:
        normalized = [normalize_text(c) for c in item.choices]
        if any(not c for c in normalized):
            problems.append("empty answer option")
        if len(set(normalized)) < len(normalized):
            problems.append("two answer options are identical")
        if item.classes and len(item.choices) != len(item.classes):
            problems.append(f"{len(item.choices)} options but {len(item.classes)} classes")
    return problems


def _malformed_item_findings(dataset: DatasetBundle) -> list[Finding]:
    """QA-DATA-005: items that cannot be answered or graded as written."""
    broken = [
        {"item_id": it.item_id, "problems": problems}
        for it in dataset.items
        if (problems := _item_problems(it))
    ]
    if not broken:
        return []
    fatal = [b for b in broken if any("not one of" in p or "identical" in p for p in b["problems"])]
    return [
        _finding(
            "QA-DATA-005",
            Severity.BLOCKER if fatal else Severity.WARNING,
            f"{len(broken)} malformed item(s)",
            "Some items cannot be answered or graded as written (unreachable gold label, duplicate "
            "or empty options, empty prompt, or missing label).",
            "Fix or remove the listed items before scoring.",
            scope=dataset.name,
            metrics={"items": len(broken), "ungradeable": len(fatal)},
            witness={"sample": broken[:WITNESS_LIMIT]},
        )
    ]


def _unspecified_statement_findings(dataset: DatasetBundle, th: Thresholds) -> list[Finding]:
    """QA-DATA-006: agent tasks whose statement is too short to say what to do. Empty prompts
    are QA-DATA-005; this covers statements such as "Release v0.7.0"."""
    short = [
        {"item_id": it.item_id, "statement": it.prompt.strip()}
        for it in dataset.items
        if it.kind == "agent" and 0 < len(it.prompt.strip()) < th.min_statement_chars
    ]
    if not short:
        return []
    return [
        _finding(
            "QA-DATA-006",
            Severity.WARNING,
            f"{len(short)} task statement(s) too short to specify the work",
            f"Statements under {th.min_statement_chars} characters leave the agent to guess the task "
            "and the tests that grade it.",
            "Rewrite the statement from the issue or PR, or drop the task.",
            evidence_kind=EvidenceKind.HEURISTIC,
            scope=dataset.name,
            metrics={"items": len(short), "min_chars": th.min_statement_chars},
            witness={"sample": short[:WITNESS_LIMIT]},
        )
    ]


def _rubric_problems(item: ItemRecord, th: Thresholds) -> list[str]:
    weights = [r.weight for r in item.rubric]
    problems = []
    if any(not isinstance(w, (int, float)) or w <= 0 for w in weights):
        problems.append("non-positive criterion weight")
    if any(not r.text for r in item.rubric):
        problems.append("empty criterion")
    texts = [normalize_text(r.text) for r in item.rubric]
    if len(set(texts)) < len(texts):
        problems.append("repeated criterion")
    total = sum(w for w in weights if isinstance(w, (int, float)) and w > 0)
    if len(weights) >= th.min_rubric_items_for_share and total > 0:
        if max(weights) / total > th.max_rubric_item_share:
            problems.append("one criterion carries over half the score")
    return problems


def _rubric_findings(dataset: DatasetBundle, th: Thresholds) -> list[Finding]:
    """QA-DATA-008: rubrics that cannot score faithfully (bad weights, empty or repeated criteria)."""
    broken = [
        {"item_id": it.item_id, "problems": problems}
        for it in dataset.items
        if it.rubric and (problems := _rubric_problems(it, th))
    ]
    if not broken:
        return []
    return [
        _finding(
            "QA-DATA-008",
            Severity.WARNING,
            f"{len(broken)} rubric(s) with scoring problems",
            "Some rubrics have non-positive or empty criteria, repeated criteria, or a single "
            "criterion that decides the score.",
            "Fix the weights and criteria so the score reflects the whole task.",
            scope=dataset.name,
            metrics={"items": len(broken)},
            witness={"sample": broken[:WITNESS_LIMIT]},
        )
    ]


def _repeated_fix_findings(dataset: DatasetBundle) -> list[Finding]:
    """QA-DATA-007: different task ids with the same reference solution and tests, as happens
    when a repository is renamed or a fix is backported. The fix is counted more than once."""
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for it in dataset.items:
        if it.solution_patch and it.test_patch:
            groups[(it.solution_patch, it.test_patch)].append(it.item_id)
    repeated = [ids for ids in groups.values() if len(ids) > 1]
    if not repeated:
        return []
    return [
        _finding(
            "QA-DATA-007",
            Severity.WARNING,
            f"{len(repeated)} fix(es) appear under more than one task id",
            "Tasks share an identical reference solution and test change, so one fix is counted "
            "several times. Renamed repositories and backports are the usual cause.",
            "Keep one task per fix, or document backports as intentional.",
            scope=dataset.name,
            metrics={"groups": len(repeated), "redundant_items": sum(len(g) - 1 for g in repeated)},
            witness={"groups": repeated[:WITNESS_LIMIT]},
        )
    ]


def audit_data_hygiene(dataset: DatasetBundle | None, thresholds: Thresholds) -> list[Finding]:
    if dataset is None or not dataset.items:
        return []
    return [
        *_exact_duplicate_findings(dataset),
        *_near_duplicate_findings(dataset, thresholds),
        *_malformed_item_findings(dataset),
        *_unspecified_statement_findings(dataset, thresholds),
        *_repeated_fix_findings(dataset),
        *_rubric_findings(dataset, thresholds),
    ]
