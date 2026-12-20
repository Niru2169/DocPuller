"""Compilation of selected files into the final output document."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable, Iterable, List, Optional

from .models import FileEntry
from .textio import TextReader

__all__ = ["Compiler", "CompileResult", "DEFAULT_SEPARATOR"]

DEFAULT_SEPARATOR = "=" * 80


@dataclass
class CompileResult:
    """Summary of a compilation run."""

    output_path: str
    files_written: int = 0
    bytes_written: int = 0
    errors: List[str] = field(default_factory=list)


class Compiler:
    """Stream selected files into one UTF-8 document.

    The output format for every file is strictly::

        [relative/path/from/invocation/directory.md]
        ================================================================================
        <complete, accurately encoded file content>
        ================================================================================

    The heading is the file's path relative to the directory the program was
    called from (override with ``base_dir``), using forward slashes.  It is
    followed by a blank line.  Content is streamed chunk-by-chunk, so file
    size does not affect memory usage.  A failure in one file is recorded and
    the remaining files are still compiled.
    """

    def __init__(
        self,
        reader: Optional[TextReader] = None,
        separator: str = DEFAULT_SEPARATOR,
        output_encoding: str = "utf-8",
        base_dir: Optional[str] = None,
    ) -> None:
        self.reader = reader or TextReader()
        self.separator = separator
        self.output_encoding = output_encoding
        # Headings are relative to this directory.  ``None`` means the working
        # directory the program was launched from.
        self.base_dir = base_dir

    @staticmethod
    def _heading_for(entry: FileEntry, base_dir: str) -> str:
        """Return the file's path relative to ``base_dir`` (forward slashes)."""
        absolute = os.path.abspath(entry.path)
        try:
            relative = os.path.relpath(absolute, base_dir)
        except ValueError:
            # On Windows, relpath() cannot cross drives; fall back to the
            # absolute path rather than aborting the compilation.
            relative = absolute
        return relative.replace(os.sep, "/")

    def compile(
        self,
        entries: Iterable[FileEntry],
        output_path: str,
        on_progress: Optional[Callable[[int, FileEntry, "CompileResult"], None]] = None,
    ) -> CompileResult:
        result = CompileResult(output_path=output_path)
        separator_bytes = (self.separator + "\n").encode(self.output_encoding)
        base_dir = os.path.abspath(self.base_dir or os.getcwd())

        parent = os.path.dirname(os.path.abspath(output_path))
        if parent:
            os.makedirs(parent, exist_ok=True)

        with open(output_path, "wb") as output:
            for index, entry in enumerate(entries, start=1):
                try:
                    heading = self._heading_for(entry, base_dir)
                    header = f"[{heading}]\n".encode(self.output_encoding)
                    output.write(header)
                    output.write(separator_bytes)
                    written = len(header) + len(separator_bytes)

                    for chunk in self.reader.iter_decoded_chunks(entry.path):
                        data = chunk.encode(self.output_encoding)
                        output.write(data)
                        written += len(data)

                    output.write(separator_bytes)
                    output.write(b"\n")  # one blank line between file blocks
                    written += len(separator_bytes) + 1

                    result.files_written += 1
                    result.bytes_written += written
                except (OSError, UnicodeError, ValueError) as exc:
                    result.errors.append(f"{entry.path}: {exc}")

                if on_progress is not None:
                    on_progress(index, entry, result)

        return result
