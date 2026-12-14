"""Reads Harbor task directories (task.toml, instruction.md, environment/, solution/, tests/).

Harbor is the task format used by Terminal-Bench, CWE-bench and similar agent benchmarks. This
module only extracts facts; the rules that judge them live in checks/harness_integrity.py.
"""

from __future__ import annotations

import hashlib
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

MAX_TEXT_BYTES = 400_000
MIN_FINGERPRINT_BYTES = 64
TEXT_SUFFIXES = (".sh", ".py", ".toml", ".json", ".yaml", ".yml", ".txt", "")
ANSWER_FILE_NAME = re.compile(r"(expected|answers?\b|golden|ground[_-]?truth)", re.I)
NETWORK_FETCH = re.compile(
    r"\b(?:curl|wget|pip3? install|uv pip install|uvx|apt-get install|apt install|npm (?:install|i)|"
    r"cargo install|go install|git clone)\b"
)
PINNED_VERSION = re.compile(r"==|@\d|/\d+\.\d+\.\d+/|-v\s*\d+\.\d+")
DOWNLOADER = re.compile(r"\b(?:curl|wget)\b")
EXTERNAL_URL = re.compile(r"https?://(?!localhost\b|127\.|0\.0\.0\.0|\[::1\])")
LOCKED_OR_LOCAL_INSTALL = re.compile(
    r"\bnpm ci\b|\s-r\s|\s-e\s|--requirement|--dry-run|\s\.\s*$|\\$"
)
IMAGE_COPY = re.compile(r"^\s*(?:COPY|ADD)\s+(?:--\S+\s+)*(.+)$", re.I | re.M)
USER_LINE = re.compile(r"^\s*USER\s+(\S+)", re.I | re.M)
VOID_WORD = re.compile(r"\bvoid(?:ed|s)?\b", re.I)
REWARD_REMOVAL = re.compile(
    r"(?:\brm\b|os\.remove|unlink)[\s\S]{0,200}reward|reward[\s\S]{0,200}(?:os\.remove|unlink)",
    re.I,
)


@dataclass(frozen=True)
class HarborTask:
    name: str
    path: Path
    config: dict
    instruction: str
    has_solution: bool
    verifier_text: str
    shell_verifier_lines: tuple[str, ...]
    image_text: str
    image_copies: tuple[str, ...]
    runs_as_root: bool
    leaked_answer_files: tuple[str, ...] = field(default=())

    @property
    def separate_verifier(self) -> bool:
        return self.config.get("verifier", {}).get("environment_mode") == "separate"

    @property
    def agent_network(self) -> str:
        agent = self.config.get("agent", {})
        environment = self.config.get("environment", {})
        declared = agent.get("network_mode") or environment.get("network_mode")
        if declared:
            return str(declared)
        if environment.get("allow_internet") is False:
            return "no-network"
        return "unrestricted"

    @property
    def voids_unevaluable_trials(self) -> bool:
        return bool(
            VOID_WORD.search(self.verifier_text) and REWARD_REMOVAL.search(self.verifier_text)
        )

    @property
    def unpinned_fetches(self) -> tuple[str, ...]:
        return self.shell_verifier_lines

    @property
    def shared_answer_files(self) -> tuple[str, ...]:
        return self.leaked_answer_files

    @property
    def baked_grader_copies(self) -> tuple[str, ...]:
        return tuple(
            copy
            for copy in self.image_copies
            if re.search(r"(?:^|[\s/])(?:tests|solution)(?:/|\s|$)", copy)
        )


def _read_text(path: Path) -> str:
    try:
        return path.read_bytes()[:MAX_TEXT_BYTES].decode("utf-8", errors="replace")
    except OSError:
        return ""


def _files(directory: Path) -> list[Path]:
    return [p for p in sorted(directory.rglob("*")) if p.is_file()] if directory.is_dir() else []


def _fingerprint(path: Path) -> str | None:
    try:
        if path.stat().st_size < MIN_FINGERPRINT_BYTES:
            return None
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _leaked_answer_files(task_dir: Path) -> tuple[str, ...]:
    """Answer-named grader files whose exact bytes also ship in the agent's environment."""
    environment = {
        fingerprint: path
        for path in _files(task_dir / "environment")
        if (fingerprint := _fingerprint(path))
    }
    leaked = []
    for path in _files(task_dir / "tests"):
        if not ANSWER_FILE_NAME.search(path.name):
            continue
        match = environment.get(_fingerprint(path) or "")
        if match is not None:
            leaked.append(str(match.relative_to(task_dir)).replace("\\", "/"))
    return tuple(leaked)


def _fetches_unpinned(line: str) -> bool:
    """A command that pulls code or packages from outside without fixing the version.
    Local health checks, lockfile installs and multi-line installs (not judgeable) are skipped."""
    if not NETWORK_FETCH.search(line) or PINNED_VERSION.search(line):
        return False
    if DOWNLOADER.search(line):
        return bool(EXTERNAL_URL.search(line))
    return not LOCKED_OR_LOCAL_INSTALL.search(line)


def _shell_fetch_lines(verifier_dir: Path) -> tuple[str, ...]:
    lines = []
    for path in _files(verifier_dir):
        if path.suffix != ".sh":
            continue
        for raw in _read_text(path).splitlines():
            line = raw.strip()
            if line and not line.startswith("#") and _fetches_unpinned(line):
                lines.append(line)
    return tuple(lines)


def _image_sources(task_dir: Path) -> tuple[str, tuple[str, ...], bool]:
    texts = [
        _read_text(path)
        for path in _files(task_dir / "environment")
        if path.name.lower().startswith(("dockerfile", "docker-compose"))
    ]
    text = "\n".join(texts)
    users = USER_LINE.findall(text)
    runs_as_root = not users or users[-1].lower() in ("root", "0")
    return text, tuple(copy.strip() for copy in IMAGE_COPY.findall(text)), runs_as_root


def read_harbor_task(task_dir: Path) -> HarborTask | None:
    config_path = task_dir / "task.toml"
    if not config_path.is_file():
        return None
    try:
        config = tomllib.loads(_read_text(config_path))
    except tomllib.TOMLDecodeError:
        return None
    image_text, image_copies, runs_as_root = _image_sources(task_dir)
    solve = task_dir / "solution" / "solve.sh"
    verifier_text = "\n".join(
        _read_text(p) for p in _files(task_dir / "tests") if p.suffix in TEXT_SUFFIXES
    )
    return HarborTask(
        name=task_dir.name,
        path=task_dir,
        config=config,
        instruction=_read_text(task_dir / "instruction.md"),
        has_solution=solve.is_file() and solve.stat().st_size > 0,
        verifier_text=verifier_text,
        shell_verifier_lines=_shell_fetch_lines(task_dir / "tests"),
        image_text=image_text,
        image_copies=image_copies,
        runs_as_root=runs_as_root,
        leaked_answer_files=_leaked_answer_files(task_dir),
    )


MAX_TASK_DEPTH = 4
SKIPPED_DIRS = frozenset({"archive", "ci_checks", "node_modules", ".git"})


def _is_task_dir(path: Path) -> bool:
    return (path / "task.toml").is_file() and (path / "instruction.md").is_file()


def _published_names(base: Path) -> frozenset[str] | None:
    """Task names a `dataset.toml` publishes, or None when there is no manifest. Tasks on the
    main branch that the manifest omits are not part of the benchmark."""
    manifest = base / "dataset.toml"
    if not manifest.is_file():
        return None
    try:
        data = tomllib.loads(_read_text(manifest))
    except tomllib.TOMLDecodeError:
        return None
    names = {str(entry.get("name", "")).rsplit("/", 1)[-1] for entry in data.get("tasks", [])}
    return frozenset(names - {""}) or None


def find_task_dirs(directory: Path) -> list[Path]:
    """Task directories under `directory`, preferring its `tasks/` folder. Benchmarks nest tasks
    (tasks/<domain>/<field>/<slug>) and keep archived tasks and CI fixtures beside them; only the
    published tree counts."""
    base = directory / "tasks" if (directory / "tasks").is_dir() else directory
    published = _published_names(base)
    found: list[Path] = []
    pending = [(base, 0)]
    while pending:
        current, depth = pending.pop()
        if _is_task_dir(current):
            found.append(current)
            continue
        if depth >= MAX_TASK_DEPTH:
            continue
        try:
            children = sorted(p for p in current.iterdir() if p.is_dir())
        except OSError:
            continue
        pending.extend((p, depth + 1) for p in children if p.name not in SKIPPED_DIRS)
    return sorted(p for p in found if published is None or p.name in published)


def read_harbor_tasks(directory: Path) -> list[HarborTask]:
    tasks = (read_harbor_task(path) for path in find_task_dirs(directory))
    return [task for task in tasks if task is not None]
