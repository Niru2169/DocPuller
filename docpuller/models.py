"""Core data models.

These classes carry no I/O and no UI concerns.  Keeping them small and
side-effect free makes the rest of the application easy to reason about and
easy to unit test.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Set

__all__ = ["FileEntry", "ScanConfig", "SelectionModel"]


@dataclass(frozen=True)
class FileEntry:
    """An immutable description of one candidate source file.

    Attributes:
        path: Absolute / normalized path to the file on disk.
        root: The scan root the file was discovered under.
        size: Size in bytes, captured at scan time (avoiding extra stat calls).
    """

    path: str
    root: str
    size: int = 0

    @property
    def name(self) -> str:
        """The original file name (basename), used for display and extension checks.

        Compiled output headings use :meth:`Compiler._heading_for` instead, so
        they show the path relative to the invocation directory.
        """
        return os.path.basename(self.path)

    @property
    def rel_path(self) -> str:
        """Path relative to the scan root, normalized to forward slashes."""
        return os.path.relpath(self.path, self.root).replace(os.sep, "/")

    @property
    def parent_rel(self) -> str:
        """Relative directory containing the file (``""`` for the root)."""
        parent = os.path.dirname(self.rel_path)
        return "" if parent in (".", "") else parent


@dataclass
class ScanConfig:
    """All user-configurable parameters that influence which files are found.

    Regex patterns are matched against the *relative* path (forward slashes)
    using :func:`re.search`.  Directory rules are matched against relative
    directory paths as well.  Both are compiled once by :class:`FilterEngine`.

    Attributes:
        root: Directory to start scanning from.
        extensions: Allowed extensions (with or without a leading dot).
        include_patterns: If non-empty, a file's relative path must match at
            least one of these regexes.
        exclude_patterns: A file whose relative path matches any of these
            regexes is skipped.
        include_dirs: If non-empty, only directories at or below one of these
            relative paths are traversed.
        exclude_dirs: Directories at or below one of these relative paths are
            pruned from the traversal (also matches a bare directory name).
        case_sensitive_regex: Whether regex matching is case sensitive.
        follow_symlinks: Whether to follow symlinked directories (off by
            default, which also protects against symlink loops).
        max_entries: Cap on retained candidate files.  ``0`` means unlimited.
    """

    root: str = "."
    extensions: Set[str] = field(default_factory=lambda: {".md", ".txt"})
    include_patterns: List[str] = field(default_factory=list)
    exclude_patterns: List[str] = field(default_factory=list)
    include_dirs: List[str] = field(default_factory=list)
    exclude_dirs: List[str] = field(default_factory=list)
    case_sensitive_regex: bool = False
    follow_symlinks: bool = False
    max_entries: int = 200_000

    @staticmethod
    def normalize_extension(extension: str) -> str:
        """Return ``extension`` lower-cased with a guaranteed leading dot."""
        ext = extension.strip().lower()
        if not ext:
            return ""
        if not ext.startswith("."):
            ext = "." + ext
        return ext

    def normalized_extensions(self) -> Set[str]:
        """All configured extensions in canonical form (empty strings dropped)."""
        return {self.normalize_extension(e) for e in self.extensions if self.normalize_extension(e)}


class SelectionModel:
    """Tracks which files the user has chosen for compilation.

    Selections are stored as absolute path strings so a file remains uniquely
    identifiable even when several files share the same basename.  The model
    knows nothing about ordering; callers pass an ordered iterable of
    :class:`FileEntry` objects when a stable order is required.
    """

    def __init__(self) -> None:
        self._selected: Set[str] = set()

    # -- basic operations -------------------------------------------------
    def select(self, path: str) -> None:
        self._selected.add(path)

    def deselect(self, path: str) -> None:
        self._selected.discard(path)

    def toggle(self, path: str) -> bool:
        """Toggle a path; return ``True`` when it ends up selected."""
        if path in self._selected:
            self._selected.discard(path)
            return False
        self._selected.add(path)
        return True

    def is_selected(self, path: str) -> bool:
        return path in self._selected

    def clear(self) -> None:
        self._selected.clear()

    @property
    def paths(self) -> Set[str]:
        """A copy of the selected paths (callers cannot mutate internal state)."""
        return set(self._selected)

    def __len__(self) -> int:
        return len(self._selected)

    def __bool__(self) -> bool:
        return bool(self._selected)

    # -- batch operations -------------------------------------------------
    def prune(self, valid_paths: Iterable[str]) -> None:
        """Drop selections that are no longer present after a rescan."""
        self._selected.intersection_update(valid_paths)

    def select_all(self, entries: Iterable[FileEntry]) -> None:
        self._selected.update(entry.path for entry in entries)

    def invert(self, entries: Iterable[FileEntry]) -> None:
        paths = [entry.path for entry in entries]
        for path in paths:
            if path in self._selected:
                self._selected.discard(path)
            else:
                self._selected.add(path)

    def select_by_extension(self, entries: Iterable[FileEntry], extension: str) -> int:
        """Select every entry with ``extension``; return the number selected."""
        ext = ScanConfig.normalize_extension(extension)
        matches = [e for e in entries if os.path.splitext(e.name)[1].lower() == ext]
        self._selected.update(e.path for e in matches)
        return len(matches)

    def select_by_pattern(self, entries: Iterable[FileEntry], pattern: str) -> int:
        """Select entries whose relative path matches ``pattern`` (``re.search``)."""
        regex = re.compile(pattern, re.IGNORECASE)
        matches = [e for e in entries if regex.search(e.rel_path)]
        self._selected.update(e.path for e in matches)
        return len(matches)

    def deselect_by_pattern(self, entries: Iterable[FileEntry], pattern: str) -> int:
        """Deselect entries whose relative path matches ``pattern``."""
        regex = re.compile(pattern, re.IGNORECASE)
        matches = [e for e in entries if regex.search(e.rel_path)]
        self._selected.difference_update(e.path for e in matches)
        return len(matches)

    def selected_entries(self, entries: Iterable[FileEntry]) -> List[FileEntry]:
        """Return selected entries in the same order as ``entries``."""
        return [e for e in entries if e.path in self._selected]
