"""eval-qa: harness-agnostic forensic QA and CI gate for AI benchmarks and RL environments."""

__version__ = "0.4.0"

from eval_qa.attest import (  # noqa: E402
    build_attestation,
    build_coverage,
    render_scorecard_markdown,
    verify_attestation,
)
from eval_qa.autodiscover import DiscoveryResult, discover_target  # noqa: E402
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
    "DiscoveryResult",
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
    "build_attestation",
    "build_coverage",
    "discover_target",
    "render_scorecard_markdown",
    "run_audit",
    "verify_attestation",
]
