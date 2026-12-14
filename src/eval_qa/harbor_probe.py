"""Docker probe for Harbor tasks: does the grader score the reference solution 1 and an untouched
environment 0?

These are the two runs Harbor's own oracle check relies on. Only tasks whose grader runs in the
agent's container are probed; separate-verifier tasks need Harbor's runner to move artifacts.
"""

from __future__ import annotations

import json
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path

from eval_qa.harbor_tasks import HarborTask, read_harbor_tasks
from eval_qa.schema import EvidenceKind, Finding, Severity

PILLAR = "harness_integrity"
BUILD_TIMEOUT_SEC = 1800
RUN_TIMEOUT_SEC = 3600
REWARD_PATHS = ("/logs/verifier/reward.txt", "/logs/verifier/reward.json")


class ProbeError(RuntimeError):
    pass


@dataclass(frozen=True)
class Outcome:
    reward: float | None
    detail: str


def _docker(*args: str, timeout: int) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            ["docker", *args], capture_output=True, text=True, timeout=timeout, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ProbeError(f"docker {args[0]} failed: {exc}") from exc


def _parse_reward(text: str) -> float | None:
    text = text.strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        pass
    try:
        value = json.loads(text).get("reward")
    except (json.JSONDecodeError, AttributeError):
        return None
    return float(value) if isinstance(value, (int, float)) else None


def _read_reward(container: str) -> Outcome:
    for path in REWARD_PATHS:
        result = _docker("exec", container, "cat", path, timeout=60)
        reward = _parse_reward(result.stdout) if result.returncode == 0 else None
        if reward is not None:
            return Outcome(reward, path)
    return Outcome(None, "no reward written (void)")


def _grade(task: HarborTask, image: str, *, with_solution: bool) -> Outcome:
    container = f"evalqa-probe-{uuid.uuid4().hex[:10]}"
    started = _docker("run", "-d", "--name", container, image, "sleep", "infinity", timeout=300)
    if started.returncode != 0:
        raise ProbeError(f"could not start container: {started.stderr.strip()[:200]}")
    try:
        if with_solution:
            _copy_into(container, task.path / "solution", "/solution")
            _docker("exec", container, "bash", "/solution/solve.sh", timeout=RUN_TIMEOUT_SEC)
        _copy_into(container, task.path / "tests", "/tests")
        _docker("exec", container, "bash", "/tests/test.sh", timeout=RUN_TIMEOUT_SEC)
        return _read_reward(container)
    finally:
        _docker("rm", "-f", container, timeout=120)


def _copy_into(container: str, source: Path, target: str) -> None:
    _docker("exec", container, "mkdir", "-p", target, timeout=60)
    copied = _docker("cp", f"{source}/.", f"{container}:{target}", timeout=600)
    if copied.returncode != 0:
        raise ProbeError(f"could not copy {source.name}/: {copied.stderr.strip()[:200]}")


def _finding(
    rule_id: str, severity: Severity, title: str, task: HarborTask, summary: str
) -> Finding:
    return Finding(
        rule_id=rule_id,
        pillar=PILLAR,
        severity=severity,
        evidence_kind=EvidenceKind.PROOF,
        title=title,
        summary=f"{task.name}: {summary}",
        remediation="Fix the grader or the reference solution until the oracle scores 1 and an "
        "untouched environment scores 0.",
        scope=task.name,
        witness={"task": task.name},
    )


def probe_task(task: HarborTask, *, keep_image: bool = False) -> list[Finding]:
    if task.separate_verifier:
        return []
    image = f"evalqa-probe-{task.name.lower()}:{uuid.uuid4().hex[:8]}"
    try:
        built = _docker(
            "build", "-q", "-t", image, str(task.path / "environment"), timeout=BUILD_TIMEOUT_SEC
        )
        if built.returncode != 0:
            raise ProbeError(f"image build failed: {built.stderr.strip()[-200:]}")
        control = _grade(task, image, with_solution=False)
        oracle = _grade(task, image, with_solution=True)
    except ProbeError as exc:
        return [
            _finding("QA-HARNESS-103", Severity.WARNING, "Task could not be probed", task, str(exc))
        ]
    finally:
        if not keep_image:
            _docker("rmi", "-f", image, timeout=300)
    findings = []
    if control.reward is not None and control.reward > 0:
        findings.append(
            _finding(
                "QA-HARNESS-102",
                Severity.BLOCKER,
                "Untouched environment scores above zero",
                task,
                f"a run with no agent action earned reward {control.reward} ({control.detail}).",
            )
        )
    if oracle.reward != 1:
        findings.append(
            _finding(
                "QA-HARNESS-101",
                Severity.BLOCKER,
                "Reference solution does not score 1",
                task,
                f"the oracle run ended with {oracle.detail}"
                + ("" if oracle.reward is None else f", reward {oracle.reward}")
                + ".",
            )
        )
    return findings


def probe_directory(
    directory: Path, *, only: set[str] | None = None, keep_images: bool = False
) -> tuple[list[Finding], int]:
    """Findings plus how many tasks were actually probed (separate-verifier tasks are not)."""
    tasks = [t for t in read_harbor_tasks(directory) if not only or t.name in only]
    probed = [t for t in tasks if not t.separate_verifier]
    findings = [f for t in probed for f in probe_task(t, keep_image=keep_images)]
    return findings, len(probed)
