"""Encoding-aware, bounded file previews."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .textio import TextReader

__all__ = ["FilePreviewer", "Preview"]


@dataclass
class Preview:
    """A truncated peek at a file."""

    path: str
    encoding: str
    size: int
    text: str
    truncated: bool
    lines_shown: int


class FilePreviewer:
    """Read just enough of a file to display a useful preview.

    Both a character limit and a line limit are enforced, and decoding stops
    as soon as the limit is reached, so previewing a huge file is cheap.
    """

    def __init__(
        self,
        reader: Optional[TextReader] = None,
        max_chars: int = 8_000,
        max_lines: int = 200,
    ) -> None:
        self.reader = reader or TextReader()
        self.max_chars = max_chars
        self.max_lines = max_lines

    def preview(self, path: str) -> Preview:
        encoding = self.reader.resolve_encoding(path)
        import os

        size = os.path.getsize(path)

        collected: list[str] = []
        count = 0
        truncated = False
        for chunk in self.reader.iter_decoded_chunks(path):
            if not chunk:
                continue
            remaining = self.max_chars - count
            if remaining <= 0:
                truncated = True
                break
            taken = chunk[:remaining]
            if len(taken) < len(chunk):
                truncated = True
            collected.append(taken)
            count += len(taken)

        text = "".join(collected)
        lines = text.splitlines()
        lines_shown = len(lines)
        if lines_shown > self.max_lines:
            text = "\n".join(lines[: self.max_lines]) + "\n"
            truncated = True
            lines_shown = self.max_lines

        return Preview(
            path=path,
            encoding=encoding,
            size=size,
            text=text,
            truncated=truncated,
            lines_shown=lines_shown,
        )
