"""eval-qa: harness-agnostic forensic QA and CI gate for AI benchmarks and RL environments."""

__version__ = "0.2.0"

from eval_qa.runner import run_audit  # noqa: E402
from eval_qa.schema import (  # noqa: E402
    AuditReport,
    DatasetBundle,
    EvidenceKind,
    Finding,
    ItemRecord,
    RunBundle,
    SandboxSpec,
    ScorerSpec,
    Severity,
    TaskCheck,
    TrialRecord,
    Waiver,
)

__all__ = [
    "AuditReport",
    "DatasetBundle",
    "EvidenceKind",
    "Finding",
    "ItemRecord",
    "RunBundle",
    "SandboxSpec",
    "ScorerSpec",
    "Severity",
    "TaskCheck",
    "TrialRecord",
    "Waiver",
    "run_audit",
]
