"""Uniform grading interface over in-process scorers and file-based verifier commands."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from eval_qa.schema import ScorerSpec

VERIFIER_TIMEOUT_SEC = 60
STDERR_TAIL_CHARS = 400


class GradeError(RuntimeError):
    """The grader crashed or produced no reward for an answer."""


@dataclass(frozen=True)
class VerifierRun:
    exit_ok: bool
    exit_code: int
    output_tail: str
    reward: dict[str, Any] | None


def to_answer_text(answer: Any) -> str | None:
    if answer is None or isinstance(answer, str):
        return answer
    return json.dumps(answer)


def resolve_answer_format(spec: ScorerSpec) -> str:
    """'json' when the canonical answer is structured JSON, otherwise 'text'."""
    if spec.answer_format in ("json", "text"):
        return spec.answer_format
    valid = spec.sample_valid_answer
    if isinstance(valid, (dict, list)):
        return "json"
    if isinstance(valid, str):
        try:
            return "json" if isinstance(json.loads(valid), (dict, list)) else "text"
        except ValueError:
            return "text"
    return "text"


def run_verifier(
    spec: ScorerSpec, setup: Callable[[Path, Path, Path], None], case_name: str = "grade"
) -> VerifierRun:
    """Stage a fresh logs dir, let `setup(root, logs, answer_path)` populate it, run the verifier."""
    with tempfile.TemporaryDirectory(prefix=f"evalqa-{case_name}-") as td:
        root = Path(td)
        logs = root / "logs"
        answer_path = logs / spec.verifier_answer_relpath
        answer_path.parent.mkdir(parents=True, exist_ok=True)
        setup(root, logs, answer_path)
        env = {**os.environ, spec.verifier_logs_env: str(logs)}
        try:
            proc = subprocess.run(
                spec.verifier_cmd,
                env=env,
                capture_output=True,
                text=True,
                timeout=VERIFIER_TIMEOUT_SEC,
            )
        except subprocess.TimeoutExpired:
            return VerifierRun(False, -1, f"timed out after {VERIFIER_TIMEOUT_SEC}s", None)
        reward_path = logs / spec.verifier_reward_relpath
        reward = None
        if reward_path.is_file():
            try:
                reward = json.loads(reward_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                reward = None
            if not isinstance(reward, dict):
                reward = None
        tail = (proc.stderr or proc.stdout)[-STDERR_TAIL_CHARS:]
        return VerifierRun(proc.returncode == 0, proc.returncode, tail, reward)


def grade(spec: ScorerSpec, answer: Any, label: Any, context: dict[str, Any]) -> dict[str, Any]:
    """Score one answer with the spec's scorer, or its verifier when no callable is given."""
    text = to_answer_text(answer)
    if spec.score_fn is not None:
        try:
            reward = spec.score_fn(text, label, context)
        except Exception as exc:
            raise GradeError(f"scorer raised {exc!r}") from exc
        if not isinstance(reward, dict):
            raise GradeError(f"scorer returned {type(reward).__name__}, expected dict")
        return reward
    if spec.verifier_cmd:

        def write_answer(_root: Path, _logs: Path, answer_path: Path) -> None:
            if text is not None:
                answer_path.write_text(text, encoding="utf-8", newline="\n")

        run = run_verifier(spec, write_answer)
        if run.reward is None:
            raise GradeError(f"verifier wrote no reward (exit {run.exit_code}): {run.output_tail}")
        return run.reward
    raise GradeError(f"scorer {spec.name!r} has neither score_fn nor verifier_cmd")


def can_grade(spec: ScorerSpec) -> bool:
    return spec.score_fn is not None or bool(spec.verifier_cmd)


def extract_valid(reward: dict[str, Any]) -> bool | None:
    if "valid" in reward:
        return bool(reward["valid"])
    for k, v in reward.items():
        if k.endswith("/valid"):
            return bool(v)
    return None


def extract_primary(reward: dict[str, Any], primary_metric: str) -> float | None:
    val = reward.get(primary_metric)
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    for k, v in reward.items():
        if k.endswith(f"/{primary_metric}") and isinstance(v, (int, float)):
            return float(v)
    return None


def is_better(spec: ScorerSpec, a: float, b: float) -> bool:
    """True when score `a` is strictly better than `b` under the spec's direction."""
    tol = spec.score_tolerance
    return a > b + tol if spec.higher_is_better else a < b - tol


def same_outcome(spec: ScorerSpec, a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Two rewards agree on validity and (when present) on the primary metric within tolerance."""
    if extract_valid(a) != extract_valid(b):
        return False
    pa = extract_primary(a, spec.primary_metric)
    pb = extract_primary(b, spec.primary_metric)
    if pa is None or pb is None:
        return pa is None and pb is None
    return abs(pa - pb) <= spec.score_tolerance
