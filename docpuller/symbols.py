"""Symbol and signal extraction (pure stdlib).

Extracts the things that make a file findable by meaning: identifiers from
code (classes, functions, methods, imports), Markdown headings, and a short
body snippet.  Reads are expected to come from :class:`~docpuller.textio.TextReader`
by the caller; this module only works on already-decoded text so it stays
free of I/O and encoding concerns.

The public entry point is :func:`extract_signals`.
"""

from __future__ import annotations

import ast
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set

__all__ = ["FileSignals", "split_identifiers", "extract_signals", "resolve_local_imports"]

MAX_SNIPPET_CHARS = 4000
MAX_SYMBOLS = 500
MAX_IMPORTS = 500


@dataclass
class FileSignals:
    """Signals extracted from one file."""

    symbols: List[str] = field(default_factory=list)
    imports: List[str] = field(default_factory=list)
    snippet: str = ""


# ---------------------------------------------------------------------------
# Identifier splitting
# ---------------------------------------------------------------------------
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_SEP_RE = re.compile(r"[^0-9A-Za-z]+")


def split_identifiers(text: str) -> str:
    """Split camelCase / PascalCase / snake_case / separators into lower terms.

    The returned string keeps the original identifier plus its split parts so
    FTS can match both ``getUserToken`` and ``user token``.
    """
    if not text:
        return ""
    lowered = text.lower()
    expanded = _CAMEL_BOUNDARY.sub(" ", text)
    expanded = re.sub(r"[_]+", " ", expanded)
    parts = {part.lower() for part in _SEP_RE.split(expanded) if part}
    parts.add(lowered)
    ordered = [lowered] + sorted(parts - {lowered})
    return " ".join(ordered)


# ---------------------------------------------------------------------------
# Per-language extraction
# ---------------------------------------------------------------------------
_MULTILINE = re.MULTILINE
_PY_IMPORT_FROM = re.compile(r"^\s*from\s+([\w.]+)\s+import\s+(.+)$", _MULTILINE)
_PY_IMPORT_STAR = re.compile(r"^\s*import\s+([\w.]+)\s*$", _MULTILINE)
_PY_DEF = re.compile(r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(", _MULTILINE)
_PY_CLASS = re.compile(r"^\s*class\s+([A-Za-z_]\w*)", _MULTILINE)
_MD_HEADING = re.compile(r"^\s{0,3}#{1,3}\s+(.+?)\s*#*\s*$", _MULTILINE)
_JS_DECL = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?"
    r"(?:class|function|interface|type|enum)\s+([A-Za-z_$][\w$]*)",
    _MULTILINE,
)
_JS_CONST_ARROW = re.compile(
    r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?(?:function|\()",
    _MULTILINE,
)
_JS_IMPORT = re.compile(r"""(?:from\s+|require\(\s*)['"]([^'"]+)['"]""")
_OTHER_DECL = re.compile(
    r"^\s*(?:(?:public|private|protected|internal|static|abstract|final|export|default|async|inline)\s+)*"
    r"(?:func|fn|def|class|interface|struct|trait|enum|typedef)\s+([A-Za-z_][\w]*)",
    _MULTILINE,
)
_C_INCLUDE = re.compile(r"#\s*include\s*[<\"]([^>\"]+)[>\"]")


def _dedupe(seq: Sequence[str], limit: int = MAX_SYMBOLS) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for item in seq:
        if not item:
            continue
        key = item
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
        if len(out) >= limit:
            break
    return out


def _python_signals(text: str) -> FileSignals:
    symbols: List[str] = []
    imports: List[str] = []

    try:
        tree = ast.parse(text)
    except SyntaxError:
        # Regex fallback.
        for match in _PY_CLASS.finditer(text):
            symbols.append(match.group(1))
        for match in _PY_DEF.finditer(text):
            symbols.append(match.group(1))
        for match in _PY_IMPORT_FROM.finditer(text):
            imports.append(match.group(1))
            targets = match.group(2)
            for part in targets.split(","):
                name = part.strip().split(" as ")[0].strip()
                if name and name != "*":
                    imports.append(name)
        for match in _PY_IMPORT_STAR.finditer(text):
            imports.append(match.group(1))
        return FileSignals(_dedupe(symbols), _dedupe(imports), _snippet(text))

    # Module docstring.
    docstring = ast.get_docstring(tree)
    if docstring:
        symbols.append(docstring.strip().splitlines()[0][:120])

    stack: List[str] = []

    def visit(node: ast.AST, prefix: str = "") -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                qual = f"{prefix}{child.name}"
                symbols.append(qual)
                stack.append(child.name)
                visit(child, qual + ".")
                stack.pop()
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qual = f"{prefix}{child.name}"
                symbols.append(qual)
                visit(child, prefix)
            elif isinstance(child, ast.Import):
                for alias in child.names:
                    imports.append(alias.name.split(".")[0])
            elif isinstance(child, ast.ImportFrom):
                if child.level:  # relative import: keep the module target
                    module = ("." * child.level) + (child.module or "")
                else:
                    module = child.module or ""
                if module:
                    imports.append(module)
                for alias in child.names:
                    if alias.name != "*":
                        imports.append(alias.name)
            else:
                visit(child, prefix)

    visit(tree)
    return FileSignals(_dedupe(symbols), _dedupe(imports), _snippet(text))


def _snippet(text: str) -> str:
    """Up to 4,000 chars of meaningful body text, skipping trivial banners."""
    lines = text.splitlines()
    start = 0
    # Skip leading blank lines and pure comment banner lines where feasible.
    while start < len(lines) and (not lines[start].strip() or _is_trivial_banner(lines[start])):
        start += 1
    body = "\n".join(lines[start:])
    if len(body) > MAX_SNIPPET_CHARS:
        body = body[:MAX_SNIPPET_CHARS]
    return body


def _is_trivial_banner(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return True
    if stripped.startswith("#") and set(stripped) <= {"#", "=", "-", " ", "\t"}:
        return True
    return False


_CODE_DECL = _OTHER_DECL
_CODE_INCLUDE = _C_INCLUDE


def _generic_signals(text: str) -> FileSignals:
    symbols: List[str] = []
    imports: List[str] = []
    for line in text.splitlines():
        match = _CODE_DECL.match(line)
        if match:
            symbols.append(match.group(1))
        include = _CODE_INCLUDE.search(line)
        if include:
            imports.append(include.group(1))
        if len(symbols) >= MAX_SYMBOLS and len(imports) >= MAX_IMPORTS:
            break
    return FileSignals(_dedupe(symbols), _dedupe(imports), _snippet(text))


def _web_signals(text: str) -> FileSignals:
    symbols: List[str] = []
    imports: List[str] = []
    for match in _JS_DECL.finditer(text):
        symbols.append(match.group(1))
    for match in _JS_CONST_ARROW.finditer(text):
        symbols.append(match.group(1))
    for match in _JS_IMPORT.finditer(text):
        imports.append(match.group(1))
        if len(imports) >= MAX_IMPORTS:
            break
    return FileSignals(_dedupe(symbols), _dedupe(imports), _snippet(text))


def _markdown_signals(text: str) -> FileSignals:
    symbols: List[str] = []
    for match in _MD_HEADING.finditer(text):
        symbols.append(match.group(1))
        if len(symbols) >= MAX_SYMBOLS:
            break
    return FileSignals(symbols, [], _snippet(text))


def extract_signals(rel_path: str, text: str) -> FileSignals:
    """Extract symbols, imports and a snippet from ``text`` for ``rel_path``."""
    extension = os.path.splitext(rel_path)[1].lower()
    if extension == ".py":
        signals = _python_signals(text)
    elif extension in {".js", ".jsx", ".ts", ".tsx"}:
        signals = _web_signals(text)
    elif extension in {".md", ".mdx", ".txt"}:
        signals = _markdown_signals(text)
    else:
        signals = _generic_signals(text)
    # Fold split identifiers into path_tokens-friendly symbol text is done by
    # the indexer; here we only store raw symbols/imports/snippet.
    return signals


# ---------------------------------------------------------------------------
# Local import resolution (strictly within the provided entries)
# ---------------------------------------------------------------------------
_PY_SUFFIXES = ["", ".py", "/__init__.py"]
_JS_SUFFIXES = ["", ".ts", ".tsx", ".js", ".jsx", "/index.ts", "/index.tsx", "/index.js", "/index.jsx"]
_C_SUFFIXES = ["", ".h", ".hpp", ".hh", ".c", ".cpp"]


def _candidates(base: str, suffixes: Sequence[str]) -> List[str]:
    return [base + suffix for suffix in suffixes]


def resolve_local_imports(
    entry: "FileEntry",
    imports: Sequence[str],
    entries_by_rel: Dict[str, "FileEntry"],
) -> List["FileEntry"]:
    """Resolve 1-hop local imports inside ``entries_by_rel`` only.

    Never leaves ``entries_by_rel`` (which is scoped to the active scan), so it
    cannot escape the configured root or bypass filters.
    """
    resolved: List["FileEntry"] = []
    seen: Set[str] = set()

    def add(relative: str) -> None:
        if relative in seen:
            return
        target = entries_by_rel.get(relative)
        if target is not None:
            seen.add(relative)
            resolved.append(target)

    for raw in imports:
        if not raw:
            continue
        if raw.startswith("."):
            # Relative Python import: resolve against the importing module.
            module = entry.rel_path[: -len(".py")] if entry.rel_path.endswith(".py") else entry.rel_path
            parts = module.split("/")
            dots = len(raw) - len(raw.lstrip("."))
            remainder = raw.lstrip(".")
            if dots > len(parts):
                # Too many dots: stays within entries_by_rel, simply unresolvable.
                continue
            base_parts = parts[: len(parts) - (dots - 1)] if dots > 1 else parts
            if remainder:
                base_parts = base_parts + remainder.split(".")
            base = "/".join(p for p in base_parts if p)
            for candidate in _candidates(base, _PY_SUFFIXES):
                add(candidate)
            continue

        # ES/C/C++ style relative imports.
        if raw.startswith("./") or raw.startswith("../") or raw.startswith("/"):
            base = os.path.normpath(os.path.join(os.path.dirname(entry.rel_path), raw)).replace("\\", "/")
            if base.startswith("../") or base.startswith("/"):
                # Escaping the scan root: do not resolve outside entries_by_rel.
                continue
            suffixes = _JS_SUFFIXES
            if os.path.splitext(entry.rel_path)[1].lower() in {".h", ".hpp", ".c", ".cpp"}:
                suffixes = _C_SUFFIXES
            for candidate in _candidates(base, suffixes):
                add(candidate)
            continue

        # Python top-level module import (e.g. "pkg.mod"): dots map to
        # directory separators within the scanned tree.  Only resolve when the
        # exact module path exists in entries_by_rel.
        if entry.rel_path.endswith(".py"):
            dotted = raw.replace(".", "/")
            for candidate in _candidates(dotted, _PY_SUFFIXES):
                add(candidate)

    return resolved
