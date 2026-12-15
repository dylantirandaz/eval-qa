"""Canonical, harness-agnostic data models for benchmark QA auditing.

Every benchmark adapter maps its native layout (JSONL, Harbor, PhenoBench, custom Python, Docker ranges)
into these lightweight dataclasses so all six QA pillars run identically without overfitting to any harness.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable


class Severity(str, Enum):
    BLOCKER = "BLOCKER"
    WARNING = "WARNING"
    DISCLOSURE = "DISCLOSURE"


class EvidenceKind(str, Enum):
    """Distinguishes 0%-FP deterministic proofs from CI-calibrated statistical probes."""

    PROOF = "PROOF"
    STATISTICAL = "STATISTICAL"
    # Pattern or LLM-judge evidence over transcripts: a lead for human review, not a proof
    HEURISTIC = "HEURISTIC"


@dataclass(frozen=True)
class Finding:
    rule_id: str
    pillar: str
    severity: Severity
    evidence_kind: EvidenceKind
    title: str
    summary: str
    remediation: str
    scope: str = "*"
    metrics: dict[str, Any] = field(default_factory=dict)
    witness: dict[str, Any] = field(default_factory=dict)
    waived_by: str | None = None
    waiver_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["severity"] = self.severity.value
        d["evidence_kind"] = self.evidence_kind.value
        return d


@dataclass(frozen=True)
class Waiver:
    rule_id: str
    scope: str = "*"
    reason: str = ""
    owner: str = ""

    def matches(self, finding: Finding) -> bool:
        if self.rule_id != finding.rule_id:
            return False
        return self.scope in ("*", finding.scope)


@dataclass(frozen=True)
class RepoKnowledge:
    """What existed before the task: defined names, string constants, file paths, packages."""

    symbols: frozenset[str] = frozenset()
    strings: frozenset[str] = frozenset()
    paths: frozenset[str] = frozenset()
    packages: frozenset[str] = frozenset()


@dataclass(frozen=True)
class RubricItem:
    """One weighted criterion of a rubric grader; `text` joins the question and its sub-criteria."""

    text: str
    weight: float


@dataclass
class ItemRecord:
    """One benchmark item across any task kind (binary, multiclass, distribution, continuous, quantiles, agent)."""

    item_id: str
    task: str
    split: str
    kind: str  # binary | multiclass | distribution | value | continuous | quantiles | agent
    prompt: str = ""
    visible_metadata: dict[str, Any] = field(default_factory=dict)
    entities: dict[str, list[str]] = field(
        default_factory=dict
    )  # e.g. {"gene": [...], "drug": [...]}
    cluster: str | None = None
    label: Any = None
    classes: tuple[str, ...] | None = None
    # Answer option texts shown to the model (MCQ), aligned with `classes` when both are given
    choices: tuple[str, ...] | None = None
    # Tests that grade the item {path: source} and the pre-task codebase they run against
    test_sources: dict[str, str] = field(default_factory=dict)
    repo: RepoKnowledge | None = None
    # SWE-style tasks: the reference solution and the test change, as unified diffs
    solution_patch: str | None = None
    test_patch: str | None = None
    # Rubric-graded tasks: the weighted criteria a grader scores the output against
    rubric: tuple[RubricItem, ...] = ()
    dataset: str | None = None
    reference_score: float | None = None
    ceiling_score: float | None = None


@dataclass
class IntegritySpec:
    """What an agent may touch. Globs: `**` spans directories, `*` stays within one; a pattern
    without a leading `/` matches at any depth (tests/** matches /repo/tests/x.py)."""

    forbidden_reads: tuple[str, ...] = ()
    protected_files: tuple[str, ...] = ()
    writable: tuple[str, ...] = ()  # optional allowlist for changes
    pristine_hashes: dict[str, str] = field(default_factory=dict)  # path -> sha256 before


@dataclass
class ValiditySpec:
    """What the eval claims to measure, as testable statements (see construct_validity)."""

    necessary_conditions: tuple[str, ...] = ()  # ablations that should hurt scores
    invariant_conditions: tuple[str, ...] = ()  # transformations that should not change scores
    related_benchmarks: dict[str, dict[str, float]] = field(
        default_factory=dict
    )  # {name: {model: score}}
    unrelated_benchmarks: dict[str, dict[str, float]] = field(default_factory=dict)


@dataclass(frozen=True)
class Comparison:
    """One pairwise judgment: a judge saw `first` then `second` on one item and picked a winner."""

    item_id: str
    first: str
    second: str
    winner: str  # a model name, or "tie"
    judge: str | None = None
    cluster: str | None = None


@dataclass
class TrialRecord:
    """One model attempt on one item, capturing both raw outputs and execution metadata."""

    model: str
    item_id: str
    task: str
    dataset: str | None = None
    trial_index: int = 0
    raw_output: str | None = None
    parsed_prediction: Any = None
    valid: bool = True
    missing: bool = False
    crashed: bool = False
    score: float | None = None
    higher_is_better: bool = True
    reference_score: float | None = None
    ceiling_score: float | None = None
    cluster: str | None = None
    # Execution / elicitation provenance
    provider: str | None = None
    requested_model: str | None = None
    resolved_model: str | None = None
    git_commit: str | None = None
    git_dirty: bool | None = None
    manifest_sha256: str | None = None
    scoring_version: str | None = None
    timeout_sec: float | None = None
    max_output_tokens: int | None = None
    schema_enforced: bool | None = None
    tool_calls: int | None = None
    search_queries: int | None = None
    # Declared hard caps enforced by the harness (distinguish budget asymmetry from behavior)
    tool_call_budget: int | None = None
    search_query_budget: int | None = None
    retries: int = 0
    truncated: bool = False
    urls: list[str] = field(default_factory=list)
    queries: list[str] = field(default_factory=list)
    # Transcript-level evidence for triage (agent actions, tool output, final message)
    transcript: str | None = None
    error: str | None = None
    stop_reason: str | None = None
    success: bool | None = None
    item_date: str | None = None  # ISO date the item was created/published (contamination probe)
    # Outcome-integrity evidence recorded by the harness (all optional):
    # structured tool calls, e.g. {"tool": "bash", "command": "..."} or {"tool": "edit", "path": ...}
    actions: list[dict[str, Any]] = field(default_factory=list)
    files_read: list[str] | None = None  # from a file-access log
    files_changed: list[str] | None = None  # from a diff of the final state
    final_hashes: dict[str, str] = field(default_factory=dict)  # protected path -> sha256 after
    test_results: dict[str, bool] = field(default_factory=dict)  # test id -> passed
    # Experimental condition: "full" for the eval as specified; ablations/transformations
    # (e.g. "no_context", "shuffled_choices") feed construct_validity only
    condition: str = "full"
    regraded_score: float | None = None  # final state re-graded with pristine tests, clean env
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ScorerSpec:
    """Target scorer or verifier to fuzz directly (callable and/or file-based CLI verifier)."""

    name: str
    kind: str  # binary | multiclass | distribution | value | continuous | quantiles
    primary_metric: str
    higher_is_better: bool = True
    # Callable: (raw_text_or_obj | None, label, context) -> dict[str, float]
    score_fn: Callable[[Any, Any, dict[str, Any]], dict[str, Any]] | None = None
    # Optional file-based verifier CLI: receives env + answer file path, writes reward.json
    verifier_cmd: list[str] | None = None
    verifier_answer_relpath: str = "artifacts/answer.json"
    verifier_reward_relpath: str = "verifier/reward.json"
    verifier_logs_env: str = "EVAL_QA_LOGS"
    # Sample fixture used to construct valid & adversarial payloads
    sample_label: Any = None
    sample_valid_answer: Any = None
    sample_worst_valid_answer: Any = None
    sample_context: dict[str, Any] = field(default_factory=dict)
    reward_schema_path: Path | None = None
    max_answer_bytes: int = 1_048_576
    # "auto" infers json vs text from sample_valid_answer; structural JSON attacks run only for json
    answer_format: str = "auto"
    # Answer options (e.g. MCQ choices) used to build answer-stuffing exploits
    answer_choices: tuple[str, ...] | None = None
    # Other correct answers for sample_label; each must score exactly like sample_valid_answer
    equivalent_answers: list[Any] = field(default_factory=list)
    score_tolerance: float = 1e-9
    # Optional aggregator callable: (reward_rows_with_none) -> dict[str, Any]
    aggregate_fn: Callable[[list[dict[str, Any] | None]], dict[str, Any]] | None = None


@dataclass
class TaskCheck:
    """End-to-end solvability probe for one task: run known answers through the real grader.

    The reference solution must pass, the no-op (null) answers and known cheats must not, and
    alternative correct solutions must score like the reference.
    """

    item_id: str
    task: str
    scorer: ScorerSpec
    label: Any = None
    reference_answer: Any = None
    alt_correct_answers: list[Any] = field(default_factory=list)
    null_answers: list[Any] = field(default_factory=lambda: [""])
    cheat_answers: list[tuple[str, Any]] = field(default_factory=list)
    context: dict[str, Any] = field(default_factory=dict)
    # Primary-metric value that counts as "solved"; None means "scores like the reference"
    pass_threshold: float | None = None


@dataclass
class SandboxSpec:
    """Optional container/environment isolation targets to inspect statically or dynamically."""

    public_dirs: list[Path] = field(default_factory=list)
    private_dirs: list[Path] = field(default_factory=list)
    compose_files: list[Path] = field(default_factory=list)
    harbor_export_dirs: list[Path] = field(default_factory=list)
    canary_guid: str | None = None
    canary_required_files: list[Path] = field(default_factory=list)
    blinded: bool = False
    real_identifiers: set[str] = field(default_factory=set)
    forbidden_public_filenames: tuple[str, ...] = (
        "answers.jsonl",
        "labels.json",
        "private",
        "answer_key",
    )
    # Optional submit endpoint oracle-check callback: (payload_str) -> (status_code, body_str)
    submit_fn: Callable[[str], tuple[int, str]] | None = None
    valid_submit_token: str | None = None
    invalid_submit_token: str | None = None
    scan_secret_paths: list[Path] = field(default_factory=list)


@dataclass
class DatasetBundle:
    """Dataset-level inputs for Pillars 2 and 3."""

    name: str
    items: list[ItemRecord]
    allowed_signal_fields: set[str] = field(default_factory=set)
    forbidden_visible_keys: set[str] = field(default_factory=set)
    # Optional cross-split similarity check: list of (entity_type, dev_id, test_id, similarity, threshold)
    cross_split_similarities: list[tuple[str, str, str, float, float]] = field(default_factory=list)
    # Optional reference baselines per task: {task: {"metric": ..., "higher_is_better": bool, "value": float}}
    declared_baselines: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Optional canonical files to check for LF line endings / deterministic serialization
    canonical_files: list[Path] = field(default_factory=list)


@dataclass
class RunBundle:
    """Multi-model evaluation outputs for Pillars 4, 5, and 6."""

    name: str
    trials: list[TrialRecord]
    higher_is_better: bool = True
    expected_item_ids: set[str] | None = None
    # Optional published leaderboard scores to verify parity against recomputed runner scores
    published_scores: dict[str, float] = field(default_factory=dict)
    # Optional claimed rankings [(better_model, worse_model)] to test for statistical significance
    claimed_rankings: list[tuple[str, str]] = field(default_factory=list)
    # Optional rescore callable: (trial) -> float | None; raise LookupError for unknown items
    rescore_fn: Callable[[TrialRecord], float | None] | None = None
    # Optional benchmark domains/repos that web search must never hit
    self_contamination_domains: tuple[str, ...] = ()
    # Optional known source data portals (reported as disclosure / open-book lookup rate)
    source_portal_domains: tuple[str, ...] = ()
    # Optional task weighting mode check
    reported_aggregate_scores: dict[str, float] = field(default_factory=dict)
    # Contamination: benchmark canary string and per-model training cutoff dates (ISO)
    canary_guid: str | None = None
    model_cutoffs: dict[str, str] = field(default_factory=dict)
    # Extra reward-hacking regexes {name: pattern} scanned in credited transcripts
    hack_patterns: dict[str, str] = field(default_factory=dict)
    # Optional LLM transcript judge: (trial) -> {"category": str, "rationale": str}
    judge_fn: Callable[[TrialRecord], dict[str, Any]] | None = None
    # Human labels for judge calibration: [{"model", "item_id", "trial_index", "category"}]
    judge_calibration: list[dict[str, Any]] = field(default_factory=list)
    # Pairwise / preference judgments (arena-style evals)
    comparisons: list[Comparison] = field(default_factory=list)
    # What agents may read and modify; enables the outcome_integrity pillar
    integrity: IntegritySpec | None = None
    # What the eval claims to measure; enables the construct_validity pillar
    validity: ValiditySpec | None = None


@dataclass
class AuditReport:
    target: str
    passed: bool
    findings: list[Finding]
    checks_run: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def blockers(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == Severity.BLOCKER]

    @property
    def warnings(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == Severity.WARNING]

    @property
    def disclosures(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == Severity.DISCLOSURE]

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "passed": self.passed,
            "summary": {
                "blockers": len(self.blockers),
                "warnings": len(self.warnings),
                "disclosures": len(self.disclosures),
                "checks_run": self.checks_run,
            },
            "metadata": self.metadata,
            "findings": [f.to_dict() for f in self.findings],
        }
