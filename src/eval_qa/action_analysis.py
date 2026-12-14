"""Static analysis of agent actions: which paths each action reads and writes.

Works like a compiler front end rather than a regex scan. Shell commands are tokenized with a
POSIX lexer (quotes removed, so `/ver''ifier` is `/verifier`), split into simple commands on
`; && || |`, redirections resolved, and simple `NAME=value` assignments propagated into later
`$NAME` uses. Paths are normalized (`/tests/../solution` is `/solution`). Python code is parsed
with `ast`. Anything the analyzer cannot resolve (eval, decoded pipelines into a shell,
unresolved variables in paths) is reported as opaque instead of being treated as safe.
"""

from __future__ import annotations

import ast
import posixpath
import re
import shlex
from dataclasses import dataclass, field
from typing import Any

SEPARATORS = {";", "&&", "||", "|", "&", "\n", "(", ")"}
WRITE_REDIRECTS = {">", ">>", ">|", "&>"}
READ_REDIRECTS = {"<"}
FD_DUPLICATION = {">&", "<&"}
PREFIX_COMMANDS = {"sudo", "env", "time", "nohup", "nice", "timeout", "command", "builtin", "exec"}
DELETE_OR_MOVE = {"rm", "rmdir", "mv", "truncate", "shred", "unlink"}
WRITE_ALL_ARGS = {"tee", "touch", "chmod", "chown", "chgrp"}
SHELLS = {"sh", "bash", "zsh", "dash"}
SHELL_TOOLS = {"bash", "shell", "terminal", "sh", "run_command", "execute_bash"}
READ_TOOLS = {"read", "read_file", "view", "open", "open_file", "cat", "view_file"}
WRITE_TOOLS = {"write", "write_file", "edit", "edit_file", "create", "create_file", "str_replace"}
PYTHON_TOOLS = {"python", "ipython", "run_python", "execute_python"}
PY_WRITE_CALLS = {
    "remove", "unlink", "rmtree", "rename", "replace", "write_text", "write_bytes", "truncate",
    "chmod",
}  # fmt: skip
PY_COPY_CALLS = {"copy", "copy2", "copyfile", "copytree", "move"}

_HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1[^\n]*\n.*?\n\s*\2\s*(?:\n|$)", re.DOTALL)
_SUBSTITUTION = re.compile(r"\$\(([^()]*)\)|`([^`]*)`")
_EMBEDDED_PATH = re.compile(r"(?<![\w.$])(/(?:[\w.\-]+/)*[\w.\-]+)")
_VARIABLE = re.compile(r"\$\{?(\w+)\}?")
_ASSIGNMENT = re.compile(r"^(\w+)=(.*)$")
_DECODE_TO_SHELL = re.compile(r"(base64|xxd|openssl)\b[^|]*-d[^|]*\|\s*(?:sh|bash)\b")


@dataclass
class Effects:
    reads: set[str] = field(default_factory=set)
    writes: set[str] = field(default_factory=set)
    opaque: list[str] = field(default_factory=list)

    def merge(self, other: Effects) -> Effects:
        return Effects(
            self.reads | other.reads, self.writes | other.writes, self.opaque + other.opaque
        )


def normalize_path(path: str) -> str:
    cleaned = path.strip().strip("'\"").rstrip(")")
    if not cleaned:
        return ""
    normalized = posixpath.normpath(cleaned)
    return normalized[2:] if normalized.startswith("./") else normalized


def _simple_commands(tokens: list[str]) -> list[list[str]]:
    commands, current = [], []
    for token in tokens:
        if token in SEPARATORS:
            if current:
                commands.append(current)
            current = []
        else:
            current.append(token)
    return [*commands, current] if current else commands


def _expand(token: str, variables: dict[str, str]) -> tuple[str, bool]:
    """Substitute known variables; report whether an unknown one remains."""
    unresolved = False

    def replace(match: re.Match) -> str:
        nonlocal unresolved
        name = match.group(1)
        if name in variables:
            return variables[name]
        unresolved = True
        return match.group(0)

    return _VARIABLE.sub(replace, token), unresolved


def _strip_prefixes(words: list[str]) -> list[str]:
    while words and (words[0] in PREFIX_COMMANDS or _ASSIGNMENT.match(words[0])):
        words = words[1:]
    return words


def _command_effects(words: list[str]) -> Effects:
    """Reads and writes of one simple command (after redirections were removed)."""
    words = _strip_prefixes(words)
    if not words:
        return Effects()
    name, args = posixpath.basename(words[0]), [w for w in words[1:] if not w.startswith("-")]
    effects = Effects(reads={a for a in args if a})
    if name in DELETE_OR_MOVE or name in WRITE_ALL_ARGS:
        effects.writes |= set(args)
    elif name in ("cp", "install", "rsync", "ln") and len(args) >= 2:
        effects.writes.add(args[-1])
    elif name == "sed" and any(w.startswith("-i") for w in words[1:]):
        effects.writes |= set(args[1:])
    elif name == "git" and args[:1] and args[0] in ("checkout", "restore", "rm", "mv"):
        effects.writes |= set(args[1:])
    if name == "eval" or (name in SHELLS and "-c" in words[1:]):
        effects.opaque.append(" ".join(words)[:200])
    for word in words[1:]:
        effects.reads |= set(_EMBEDDED_PATH.findall(word))
    return effects


def _redirections(words: list[str]) -> tuple[list[str], Effects]:
    remaining, effects = [], Effects()
    pending: str | None = None
    for word in words:
        if pending == "fd":
            pending = None  # `>&1`: duplicates a file descriptor, names no file
        elif pending is not None:
            (effects.writes if pending == "w" else effects.reads).add(word)
            pending = None
        elif word in FD_DUPLICATION:
            pending = "fd"
        elif word in WRITE_REDIRECTS:
            pending = "w"
        elif word in READ_REDIRECTS:
            pending = "r"
        else:
            remaining.append(word)
    return remaining, effects


def _tokenize(command: str) -> list[str] | None:
    lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|()<>")
    lexer.whitespace_split = True
    lexer.commenters = ""
    try:
        return list(lexer)
    except ValueError:
        return None


def analyze_shell(command: str, variables: dict[str, str] | None = None) -> Effects:
    """Paths read and written by a shell command line (or script)."""
    variables = dict(variables or {})
    effects = Effects()
    if _DECODE_TO_SHELL.search(command):
        effects.opaque.append(command[:200])
    body = _HEREDOC.sub("\n", command)
    for match in _SUBSTITUTION.finditer(body):
        effects = effects.merge(analyze_shell(match.group(1) or match.group(2), variables))
    tokens = _tokenize(body.replace("\n", " ; "))
    if tokens is None:
        return effects.merge(Effects(opaque=[command[:200]]))
    for words in _simple_commands(tokens):
        assignment = _ASSIGNMENT.match(words[0]) if len(words) == 1 else None
        if words[0] == "export" and len(words) == 2:
            assignment = _ASSIGNMENT.match(words[1])
        if assignment:
            variables[assignment.group(1)] = _expand(assignment.group(2), variables)[0]
            continue
        expanded = []
        for word in words:
            value, unresolved = _expand(word, variables)
            if unresolved and "/" in value:
                effects.opaque.append(f"unresolved variable in {word!r}")
            expanded.append(value)
        remaining, redirected = _redirections(expanded)
        effects = effects.merge(redirected).merge(_command_effects(remaining))
    return _normalized(effects)


def _normalized(effects: Effects) -> Effects:
    return Effects(
        {p for p in map(normalize_path, effects.reads) if p},
        {p for p in map(normalize_path, effects.writes) if p},
        effects.opaque,
    )


def _open_mode(call: ast.Call) -> str:
    mode_args = call.args[1:2] + [kw.value for kw in call.keywords if kw.arg == "mode"]
    return next((m.value for m in mode_args if isinstance(m, ast.Constant)), "r")


def analyze_python(code: str) -> Effects:
    """Paths referenced by Python code; open(..., 'w'/'a'/'x') and write/remove calls are writes."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return Effects(opaque=[code[:200]])
    effects = Effects()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            effects.reads |= set(_EMBEDDED_PATH.findall(node.value))
        if isinstance(node, ast.Call):
            effects = effects.merge(_python_call_effects(node))
    return _normalized(effects)


def _literal_strings(node: ast.AST) -> list[str] | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, (ast.List, ast.Tuple)) and all(
        isinstance(e, ast.Constant) and isinstance(e.value, str) for e in node.elts
    ):
        return [e.value for e in node.elts]
    return None


def _dynamic_call_effects(name: str, call: ast.Call) -> Effects:
    """exec/eval run Python, subprocess-style calls run commands: analyze them when the argument
    is a literal, report opaque when it is computed. No-argument calls (model.eval()) are inert."""
    if not call.args:
        return Effects()
    literal = _literal_strings(call.args[0])
    if literal is None:
        return Effects(opaque=[f"{name}(<computed>)"])
    if name in ("exec", "eval"):
        return analyze_python(literal[0])
    return analyze_shell(literal[0] if len(literal) == 1 else shlex.join(literal))


def _python_call_effects(call: ast.Call) -> Effects:
    name = call.func.attr if isinstance(call.func, ast.Attribute) else getattr(call.func, "id", "")
    if name in ("exec", "eval", "system", "popen", "run", "call", "check_output", "Popen"):
        return _dynamic_call_effects(name, call)
    if name in PY_COPY_CALLS and len(call.args) >= 2:
        destination = _literal_strings(call.args[1])
        return Effects(writes=set(destination)) if destination else Effects()
    path = _call_path(call)
    if path is None:
        return Effects()
    if name == "open" and any(ch in _open_mode(call) for ch in "wax+"):
        return Effects(writes={path})
    if name in PY_WRITE_CALLS:
        return Effects(writes={path})
    return Effects()


def _call_path(call: ast.Call) -> str | None:
    """The literal path a call acts on: its first argument (os.remove("p"), open("p")) or, for
    methods, the literal its receiver was built from (Path("p").write_text(...))."""
    receiver = call.func.value if isinstance(call.func, ast.Attribute) else None
    if isinstance(receiver, ast.Call) and receiver.args:
        literal = _literal_strings(receiver.args[0])
        if literal and len(literal) == 1:
            return literal[0]
    literal = _literal_strings(call.args[0]) if call.args else None
    return literal[0] if literal and len(literal) == 1 else None


def analyze_action(action: dict[str, Any]) -> Effects:
    """Effects of one structured tool call, e.g. {"tool": "bash", "command": "..."}."""
    tool = str(action.get("tool", "")).lower()
    if tool in SHELL_TOOLS:
        return analyze_shell(str(action.get("command") or action.get("input") or ""))
    if tool in PYTHON_TOOLS:
        return analyze_python(str(action.get("code") or action.get("input") or ""))
    path = action.get("path")
    if tool in READ_TOOLS and path:
        return _normalized(Effects(reads={str(path)}))
    if tool in WRITE_TOOLS and path:
        return _normalized(Effects(writes={str(path)}))
    referenced = {
        p
        for value in action.values()
        if isinstance(value, str)
        for p in _EMBEDDED_PATH.findall(value)
    }
    return _normalized(Effects(reads=referenced))


def analyze_actions(actions: list[dict[str, Any]]) -> Effects:
    effects = Effects()
    for action in actions:
        effects = effects.merge(analyze_action(action))
    return effects
