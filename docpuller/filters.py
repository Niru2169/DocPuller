"""Filtering rules.

A single :class:`FilterEngine` is compiled once from a :class:`ScanConfig` and
is used both by the scanner (to prune directories during traversal) and by the
selection model (to pick files in bulk).
"""

from __future__ import annotations

import os
import re
from typing import List

from .models import ScanConfig

__all__ = ["FilterEngine"]


class FilterEngine:
    """Compiled, reusable view of a :class:`ScanConfig`'s filtering rules."""

    def __init__(self, config: ScanConfig) -> None:
        flags = 0 if config.case_sensitive_regex else re.IGNORECASE
        self._include_regexes: List[re.Pattern] = [
            re.compile(p, flags) for p in config.include_patterns if p.strip()
        ]
        self._exclude_regexes: List[re.Pattern] = [
            re.compile(p, flags) for p in config.exclude_patterns if p.strip()
        ]
        self._include_dirs: List[str] = [self._norm_dir(d) for d in config.include_dirs if d.strip()]
        self._exclude_dirs: List[str] = [self._norm_dir(d) for d in config.exclude_dirs if d.strip()]
        self._extensions = config.normalized_extensions()
        # An empty include-dir entry means "no restriction".
        self._include_all_dirs = any(d == "" for d in self._include_dirs)
        self._include_dirs = [d for d in self._include_dirs if d]

    @staticmethod
    def _norm_dir(path: str) -> str:
        return path.strip().replace("\\", "/").strip("/")

    def should_traverse_dir(self, rel_dir: str) -> bool:
        """Whether a (relative) directory should be descended into.

        Exclusion is checked first and wins over inclusion.  A bare name (no
        slash) also matches a directory of that name anywhere in the tree,
        which makes "exclude temp" / "include docs" intuitive.
        """
        directory = rel_dir.replace("\\", "/").strip("/")
        if directory == ".":
            directory = ""
        basename = directory.rsplit("/", 1)[-1] if directory else ""

        for excluded in self._exclude_dirs:
            if directory == excluded or directory.startswith(excluded + "/") or basename == excluded:
                return False

        if self._include_dirs and not self._include_all_dirs:
            allowed = any(
                directory == included or directory.startswith(included + "/")
                for included in self._include_dirs
            )
            if not allowed:
                return False
        return True

    def matches_file(self, rel_path: str, name: str) -> bool:
        """Whether a file passes extension and regex path filters."""
        extension = os.path.splitext(name)[1].lower()
        if self._extensions and extension not in self._extensions:
            return False

        normalized = rel_path.replace("\\", "/")
        if self._include_regexes and not any(rx.search(normalized) for rx in self._include_regexes):
            return False
        if any(rx.search(normalized) for rx in self._exclude_regexes):
            return False
        return True
