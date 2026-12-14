"""Static analysis of a task's tests against its statement: what must a solver know?

Parses test files with `ast` and extracts, as separate atomic facts:
* project names the tests use (imported from project packages, and attributes/methods reached
  from them, following simple assignments such as `client = make_client()`),
* exact messages the tests assert (assert ==, pytest.raises(match=), assertEqual, assertIn, ...),
* file paths the tests require but do not create themselves.
Each fact is then checked against the task statement and the pre-task codebase.
"""

from __future__ import annotations

import ast
import re
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path

from eval_qa.schema import RepoKnowledge

IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
PATH_LITERAL = re.compile(r"^(?:/|\./|\w[\w.-]*/)[\w./-]*\.?\w+$")
MIN_MESSAGE_WORDS = 3
STDLIB = set(sys.stdlib_module_names) | {"pytest", "unittest", "hypothesis", "numpy", "pandas"}
ASSERT_METHODS = {
    "assertEqual", "assertIn", "assertRaisesRegex", "assertRegex", "assertMultiLineEqual",
    "assertTrue", "assert_called_with", "assert_called_once_with",
}  # fmt: skip
CREATING_CALLS = {"write_text", "write_bytes", "mkdir", "touch", "makedirs", "copy"}
# Methods of built-in types: reaching them from a project object says nothing about the project.
BUILTIN_ATTRIBUTES = set().union(
    *(dir(t) for t in (str, bytes, list, dict, set, tuple, int, float, object, BaseException))
)


PY_FILE_DIFF = re.compile(r"^diff --git a/\S+ b/(\S+)$", re.M)
DEFINITION = re.compile(r"^\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_]\w*)")


@dataclass(frozen=True)
class PatchDelta:
    """What a unified diff adds and removes in Python files: definitions and raw text."""

    added_defs: frozenset[str]
    removed_defs: frozenset[str]
    added_text: str
    kept_text: str  # context and removed lines: what existed before the patch


def patch_delta(patch: str) -> PatchDelta:
    added_defs, removed_defs, added, kept = set(), set(), [], []
    sections = PY_FILE_DIFF.split(patch or "")
    for path, body in zip(sections[1::2], sections[2::2]):
        if not path.endswith(".py"):
            continue
        for line in body.splitlines():
            if line.startswith(("+++", "---")):
                continue
            if line.startswith("+"):
                added.append(line[1:])
                if m := DEFINITION.match(line[1:]):
                    added_defs.add(m.group(1))
            elif line.startswith(("-", " ")):
                kept.append(line[1:])
                if line.startswith("-") and (m := DEFINITION.match(line[1:])):
                    removed_defs.add(m.group(1))
    return PatchDelta(
        frozenset(added_defs), frozenset(removed_defs), "\n".join(added), "\n".join(kept)
    )


@dataclass
class TestFacts:
    project_names: set[str] = field(default_factory=set)
    # every name the tests read or reach as an attribute, including through fixtures whose
    # origin static analysis cannot see; only meaningful intersected with a known set
    referenced_names: set[str] = field(default_factory=set)
    asserted_messages: set[str] = field(default_factory=set)
    required_paths: set[str] = field(default_factory=set)
    guarded_names: set[str] = field(default_factory=set)
    defined_names: set[str] = field(default_factory=set)
    parse_errors: list[str] = field(default_factory=list)


def scan_repo(repo_dir: Path) -> RepoKnowledge:
    """Names defined, string constants, and file paths present in the pre-task codebase."""
    repo_dir = Path(repo_dir)
    symbols, strings, packages = set(), set(), set()
    paths = {p.relative_to(repo_dir).as_posix() for p in repo_dir.rglob("*") if p.is_file()}
    for path in sorted(repo_dir.rglob("*.py")):
        rel = path.relative_to(repo_dir)
        if rel.parts and rel.parts[0] not in ("tests", "test"):
            packages.add(rel.parts[0].removesuffix(".py"))
        try:
            tree = _parse_quietly(path.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                symbols.add(node.name)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                symbols.add(node.id)
            elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
                symbols.add(node.attr)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                strings.add(node.value)
    return RepoKnowledge(
        frozenset(symbols), frozenset(strings), frozenset(paths), frozenset(packages)
    )


def _is_project_module(module: str, packages: frozenset[str]) -> bool:
    top = module.split(".")[0]
    return top in packages if packages else top not in STDLIB


def _bound_names(tree: ast.AST, packages: frozenset[str], facts: TestFacts) -> set[str]:
    """Local names that refer to project code: imports from project modules and anything
    assigned from them (two passes reach `obj = factory(); obj.method()`)."""
    bound: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            if _is_project_module(node.module, packages):
                for alias in node.names:
                    facts.project_names.add(alias.name)
                    bound.add(alias.asname or alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if _is_project_module(alias.name, packages):
                    bound.add(alias.asname or alias.name.split(".")[0])
    for _ in range(2):
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and _references(node.value, bound):
                bound |= {t.id for t in node.targets if isinstance(t, ast.Name)}
    return bound


GUARD_ERRORS = {"ImportError", "ModuleNotFoundError", "AttributeError", "NameError"}


def _guarded_names(tree: ast.AST) -> set[str]:
    """Names a test uses only behind a feature check (`try ... except ImportError`, `hasattr`,
    `getattr(x, "name", default)`): the test itself tolerates the name being absent."""
    guarded: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Try) and any(
            isinstance(h.type, ast.Name) and h.type.id in GUARD_ERRORS for h in node.handlers
        ):
            for part in (*node.body, *node.handlers):
                for inner in ast.walk(part):
                    if isinstance(inner, ast.Name):
                        guarded.add(inner.id)
                    elif isinstance(inner, ast.alias):
                        guarded.add(inner.name)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in ("hasattr", "getattr")
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
        ):
            guarded.add(node.args[1].value)
    return guarded


def _references(node: ast.AST, bound: set[str]) -> bool:
    return any(isinstance(n, ast.Name) and n.id in bound for n in ast.walk(node))


def _root_name(node: ast.AST) -> str | None:
    while isinstance(node, (ast.Attribute, ast.Call, ast.Subscript)):
        node = node.func if isinstance(node, ast.Call) else node.value
    return node.id if isinstance(node, ast.Name) else None


def _asserted_strings(node: ast.AST) -> list[str]:
    """String literals a test compares output against."""
    if isinstance(node, ast.Assert):
        return [n.value for n in ast.walk(node.test) if isinstance(n, ast.Constant)
                and isinstance(n.value, str)]  # fmt: skip
    if isinstance(node, ast.Call):
        name = node.func.attr if isinstance(node.func, ast.Attribute) else ""
        values = [kw.value for kw in node.keywords if kw.arg == "match"]
        if name in ASSERT_METHODS:
            values += node.args
        return [v.value for v in values if isinstance(v, ast.Constant) and isinstance(v.value, str)]
    return []


def _creates(call: ast.Call) -> bool:
    """open() creates only in a write mode; the other calls always create."""
    name = call.func.attr if isinstance(call.func, ast.Attribute) else getattr(call.func, "id", "")
    if name != "open":
        return name in CREATING_CALLS
    modes = call.args[1:2] + [kw.value for kw in call.keywords if kw.arg == "mode"]
    mode = next((m.value for m in modes if isinstance(m, ast.Constant)), "r")
    return isinstance(mode, str) and any(ch in mode for ch in "wax+")


def _created_paths(tree: ast.AST) -> set[str]:
    created = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if _creates(node):
                created |= {
                    n.value for n in ast.walk(node)
                    if isinstance(n, ast.Constant) and isinstance(n.value, str)
                }  # fmt: skip
    return created


FILE_EXTENSION = re.compile(r"\.[A-Za-z0-9]{1,6}$")  # routes and repo ids are not files


def _parse_quietly(source: str) -> ast.AST:
    """Benchmarks' test files often carry invalid escape sequences; that is theirs to report."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        return ast.parse(source)


def analyze_tests(sources: dict[str, str], packages: frozenset[str] = frozenset()) -> TestFacts:
    facts = TestFacts()
    for name, source in sorted(sources.items()):
        try:
            tree = _parse_quietly(source)
        except SyntaxError as exc:
            facts.parse_errors.append(f"{name}: {exc.msg} (line {exc.lineno})")
            continue
        bound = _bound_names(tree, packages, facts)
        facts.guarded_names |= _guarded_names(tree)
        created = _created_paths(tree)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                facts.defined_names.add(node.name)
            elif isinstance(node, ast.arg):
                facts.defined_names.add(node.arg)
            elif isinstance(node, ast.Name):
                if isinstance(node.ctx, ast.Store):
                    facts.defined_names.add(node.id)
                else:
                    facts.referenced_names.add(node.id)
            elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
                facts.defined_names.add(node.attr)  # the test sets it, so it is not the task's API
            elif isinstance(node, ast.Attribute) and node.attr not in BUILTIN_ATTRIBUTES:
                facts.referenced_names.add(node.attr)
                if _root_name(node) in bound:
                    facts.project_names.add(node.attr)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if (
                    PATH_LITERAL.match(node.value)
                    and FILE_EXTENSION.search(node.value)
                    and node.value not in created
                ):
                    facts.required_paths.add(node.value)
            for literal in _asserted_strings(node):
                if len(literal.split()) >= MIN_MESSAGE_WORDS:
                    facts.asserted_messages.add(literal)
    return facts


def statement_identifiers(statement: str) -> set[str]:
    """Identifiers in the statement, plus the snake_case form of hyphenated words
    (`text-to-video` states `text_to_video`)."""
    hyphenated = {w.replace("-", "_") for w in re.findall(r"[A-Za-z_]\w*(?:-\w+)+", statement)}
    return set(IDENTIFIER.findall(statement)) | hyphenated


def mentioned(text: str, statement: str) -> bool:
    """Case- and whitespace-insensitive containment."""
    squash = re.compile(r"\s+")
    return squash.sub(" ", text.lower()).strip() in squash.sub(" ", statement.lower())
