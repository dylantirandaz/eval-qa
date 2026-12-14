"""eval-qa: harness-agnostic forensic QA and CI gate for AI benchmarks and RL environments."""

from eval_qa.runner import run_audit
from eval_qa.schema import (
    AuditReport,
    DatasetBundle,
    EvidenceKind,
    Finding,
    ItemRecord,
    RunBundle,
    Severity,
    TrialRecord,
    Waiver,
)

__version__ = "0.1.0"

__all__ = [
    "AuditReport",
    "DatasetBundle",
    "EvidenceKind",
    "Finding",
    "ItemRecord",
    "RunBundle",
    "Severity",
    "TrialRecord",
    "Waiver",
    "run_audit",
]
