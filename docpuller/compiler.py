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

        [Original File Name]
        ================================================================================
        <complete, accurately encoded file content>
        ================================================================================

    followed by a blank line.  Content is streamed chunk-by-chunk, so file
    size does not affect memory usage.  A failure in one file is recorded and
    the remaining files are still compiled.
    """

    def __init__(
        self,
        reader: Optional[TextReader] = None,
        separator: str = DEFAULT_SEPARATOR,
        output_encoding: str = "utf-8",
    ) -> None:
        self.reader = reader or TextReader()
        self.separator = separator
        self.output_encoding = output_encoding

    def compile(
        self,
        entries: Iterable[FileEntry],
        output_path: str,
        on_progress: Optional[Callable[[int, FileEntry, "CompileResult"], None]] = None,
    ) -> CompileResult:
        result = CompileResult(output_path=output_path)
        separator_bytes = (self.separator + "\n").encode(self.output_encoding)

        parent = os.path.dirname(os.path.abspath(output_path))
        if parent:
            os.makedirs(parent, exist_ok=True)

        with open(output_path, "wb") as output:
            for index, entry in enumerate(entries, start=1):
                try:
                    header = f"[{entry.name}]\n".encode(self.output_encoding)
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
