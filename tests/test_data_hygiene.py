"""Dataset hygiene: duplicates, conflicting labels, cross-split copies, malformed MCQ items."""

from __future__ import annotations

import random
import time

from eval_qa.checks.data_hygiene import audit_data_hygiene, normalize_text
from eval_qa.config import Thresholds
from eval_qa.schema import DatasetBundle, ItemRecord, Severity

TH = Thresholds()
WORDS = (
    "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho "
    "sigma tau upsilon phi chi psi omega river stone cloud forest engine signal orbit vector"
).split()


def _question(rng: random.Random, n_words: int = 18) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(n_words)) + "?"


def _item(item_id, prompt, label="A", split="test", **kw) -> ItemRecord:
    return ItemRecord(
        item_id=item_id,
        task="mcq",
        split=split,
        kind="multiclass",
        prompt=prompt,
        label=label,
        classes=kw.pop("classes", ("A", "B", "C", "D")),
        choices=kw.pop("choices", ("red", "green", "blue", "yellow")),
        **kw,
    )


def _clean_items(n: int = 300, seed: int = 0) -> list[ItemRecord]:
    rng = random.Random(seed)
    return [_item(f"q{i}", _question(rng), rng.choice("ABCD")) for i in range(n)]


def _rules(items) -> dict[str, Severity]:
    return {f.rule_id: f.severity for f in audit_data_hygiene(DatasetBundle("d", items), TH)}


def test_clean_dataset_has_no_findings():
    assert _rules(_clean_items()) == {}


def test_normalization_ignores_case_punctuation_and_accents():
    assert normalize_text("  Café, au LAIT!? ") == normalize_text("cafe au lait")


def test_duplicate_with_conflicting_label_is_blocker():
    items = _clean_items()
    items.append(
        _item("dup", items[0].prompt.upper() + "  ", "B" if items[0].label != "B" else "C")
    )
    assert _rules(items)["QA-DATA-001"] == Severity.BLOCKER


def test_same_label_duplicate_within_split_is_warning():
    items = _clean_items()
    items.append(_item("dup", items[0].prompt, items[0].label))
    assert _rules(items) == {"QA-DATA-002": Severity.WARNING}


def test_exact_copy_across_splits_is_blocker():
    items = _clean_items()
    items.append(_item("train-copy", items[5].prompt, items[5].label, split="train"))
    assert _rules(items)["QA-DATA-003"] == Severity.BLOCKER


def test_near_copy_across_splits_is_found_by_minhash():
    items = _clean_items()
    words = items[7].prompt.split()
    near = " ".join(words[:-1] + ["omega?"])  # one-word edit at the end
    items.append(_item("train-near", near, items[7].label, split="train"))
    findings = audit_data_hygiene(DatasetBundle("d", items), TH)
    cross = [f for f in findings if f.rule_id == "QA-DATA-003"]
    assert cross and cross[0].severity == Severity.WARNING
    assert cross[0].witness["sample"][0]["item_ids"] == sorted(["q7", "train-near"])


def test_label_outside_classes_and_duplicate_options_are_blockers():
    items = _clean_items()
    items[0] = _item("bad-label", items[0].prompt, "E")
    items[1] = _item("bad-opts", items[1].prompt, choices=("red", "Red.", "blue", "yellow"))
    finding = next(
        f for f in audit_data_hygiene(DatasetBundle("d", items), TH) if f.rule_id == "QA-DATA-005"
    )
    assert finding.severity == Severity.BLOCKER
    assert {w["item_id"] for w in finding.witness["sample"]} == {"bad-label", "bad-opts"}


def test_scales_to_benchmark_size():
    items = _clean_items(20000, seed=1)
    start = time.perf_counter()
    assert _rules(items) == {}
    assert time.perf_counter() - start < 30


# Real MMLU items that the first normalizer wrongly flagged as duplicates or broken.
MMLU_MINIMAL_PAIRS = [
    ("Find the degree for the given field extension Q(sqrt(2) + sqrt(3)) over Q.", "4"),
    ("Find the degree for the given field extension Q(sqrt(2)*sqrt(3)) over Q.", "2"),
    ("How many lines appear in the EPR spectrum of the diradical with J << a?", "9 lines"),
    ("How many lines appear in the EPR spectrum of the diradical with J >> a?", "7 lines"),
    ("Find the maximum possible order for an element of S_n for n = 6.", "6"),
    ("Find the maximum possible order for an element of S_n for n = 10.", "30"),
    ("Let g(f(a)) = a for all a. Statement 1 | The function f must be injective.", "True"),
    ("Let g(f(a)) = a for all a. Statement 1 | The function g must be injective.", "False"),
]


def test_minimal_pairs_from_mmlu_are_not_duplicates():
    items = [_item(f"m{i}", p, label, classes=None, choices=None)
             for i, (p, label) in enumerate(MMLU_MINIMAL_PAIRS)]  # fmt: skip
    assert audit_data_hygiene(DatasetBundle("mmlu", items), TH) == []


def test_options_differing_by_sign_or_symbol_are_distinct():
    for choices in (("1", "-1", "i", "-i"), ("(x + 4)(x − 2)", "(x − 4)(x − 2)", "a", "b"),
                    ("nα = nβ", "nα = nα", "x", "y"), ("3.5", "35", "0.35", "350")):  # fmt: skip
        item = _item("q", "Which option is correct here, given the setup above?", choices=choices)
        assert audit_data_hygiene(DatasetBundle("d", [item]), TH) == []


def test_typo_variant_with_different_label_is_flagged():
    a = _item("a", "Which of the following is the capital city of Australia today?", "A")
    b = _item("b", "Which of the follwing is the capital city of Australia today?", "B")
    rules = {f.rule_id for f in audit_data_hygiene(DatasetBundle("d", [a, b]), TH)}
    assert "QA-DATA-004" in rules
