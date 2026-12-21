"""Directory traversal.

The scanner is a *lazy* generator: it never holds the contents of a file in
memory and it prunes excluded directories before descending into them.  A
:meth:`FileScanner.collect` convenience method applies the configured entry
cap and returns a bounded result for the UI.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable, Iterator, List, Optional

from .filters import FilterEngine
from .models import FileEntry, ScanConfig

__all__ = ["FileScanner", "ScanStats", "ScanResult", "INDEX_DB_FILENAMES"]

# Files created by the semantic indexer (SQLite + WAL/SHM sidecars) must never
# be treated as source files, even if a user passes --extensions .db.
INDEX_DB_FILENAMES = frozenset(
    {".docpuller_index.db", ".docpuller_index.db-wal", ".docpuller_index.db-shm"}
)


@dataclass
class ScanStats:
    """Counters gathered during a single scan."""

    directories_visited: int = 0
    files_examined: int = 0
    files_matched: int = 0
    errors: List[str] = field(default_factory=list)


@dataclass
class ScanResult:
    """The bounded outcome of :meth:`FileScanner.collect`."""

    entries: List[FileEntry]
    stats: ScanStats
    truncated: bool = False


class FileScanner:
    """Walk a directory tree and yield matching :class:`FileEntry` objects."""

    def __init__(
        self,
        config: ScanConfig,
        filters: Optional[FilterEngine] = None,
        on_error: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.config = config
        self.root = os.path.abspath(os.path.expanduser(config.root))
        self.filters = filters or FilterEngine(config)
        self.on_error = on_error
        self.stats = ScanStats()

    def _report_error(self, message: str) -> None:
        self.stats.errors.append(message)
        if self.on_error is not None:
            self.on_error(message)

    def scan(self) -> Iterator[FileEntry]:
        """Yield matching files one at a time.

        Unreadable directories and files are reported through ``on_error`` /
        ``stats.errors`` and skipped rather than aborting the whole scan.
        """
        root = self.root

        def handle_os_error(exc: OSError) -> None:
            self._report_error(f"Cannot access {getattr(exc, 'filename', root)!r}: {exc}")

        for dirpath, dirnames, filenames in os.walk(
            root,
            topdown=True,
            onerror=handle_os_error,
            followlinks=self.config.follow_symlinks,
        ):
            self.stats.directories_visited += 1

            # Prune in place so os.walk never descends into excluded trees.
            kept_dirs: List[str] = []
            for dirname in dirnames:
                full_path = os.path.join(dirpath, dirname)
                if os.path.islink(full_path) and not self.config.follow_symlinks:
                    continue
                rel_dir = os.path.relpath(full_path, root).replace(os.sep, "/")
                if self.filters.should_traverse_dir(rel_dir):
                    kept_dirs.append(dirname)
            dirnames[:] = kept_dirs

            for filename in filenames:
                if filename in INDEX_DB_FILENAMES:
                    # Never index the semantic index itself or its WAL/SHM
                    # sidecars, even if --extensions includes .db.
                    continue
                self.stats.files_examined += 1
                full_path = os.path.join(dirpath, filename)
                if os.path.islink(full_path) and not self.config.follow_symlinks:
                    continue

                rel_path = os.path.relpath(full_path, root).replace(os.sep, "/")
                if not self.filters.matches_file(rel_path, filename):
                    continue

                try:
                    size = os.path.getsize(full_path)
                except OSError as exc:
                    self._report_error(f"Cannot stat {full_path!r}: {exc}")
                    continue

                self.stats.files_matched += 1
                yield FileEntry(path=full_path, root=root, size=size)

    def collect(self) -> ScanResult:
        """Collect matching files into a bounded list.

        Stops early once ``max_entries`` is reached so extremely large trees
        cannot exhaust memory; the ``truncated`` flag tells callers that the
        list is partial.
        """
        entries: List[FileEntry] = []
        maximum = self.config.max_entries
        truncated = False
        for entry in self.scan():
            if maximum and len(entries) >= maximum:
                truncated = True
                break
            entries.append(entry)
        return ScanResult(entries=entries, stats=self.stats, truncated=truncated)
