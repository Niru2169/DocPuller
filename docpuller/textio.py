"""Encoding detection and streaming text decoding.

Files are always *written* as UTF-8.  When reading, UTF-8 is preferred, but a
small chain of fallbacks (plus BOM detection) keeps legacy files readable
instead of crashing the whole compilation.  Decoding happens in bounded chunks
so multi-gigabyte files never materialize in memory.
"""

from __future__ import annotations

import codecs
from typing import Iterator, Optional, Sequence

__all__ = ["TextReader", "human_size", "estimate_tokens"]


def estimate_tokens(num_bytes: int) -> int:
    """Approximate token count (~4 bytes per token) for chat-AI context budgeting."""
    if num_bytes <= 0:
        return 0
    return max(1, num_bytes // 4)

DEFAULT_CHUNK_SIZE = 64 * 1024
DEFAULT_PROBE_SIZE = 64 * 1024
FALLBACK_ENCODINGS: Sequence[str] = ("utf-8", "cp1252", "latin-1")


def human_size(num_bytes: int) -> str:
    """Return a compact human-readable byte size."""
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(value) < 1024.0 or unit == "TB":
            if unit == "B":
                return f"{int(value)} {unit}"
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{value:.1f} TB"


class TextReader:
    """Detect a file's encoding and decode it incrementally.

    Args:
        encodings: Ordered chain used when no BOM is present.  UTF-8 is first;
            ``latin-1`` is conventionally last because it maps every byte and
            therefore never fails.
        probe_size: Bytes inspected when guessing the encoding.
        chunk_size: Default size of each decoded chunk.
    """

    def __init__(
        self,
        encodings: Sequence[str] = FALLBACK_ENCODINGS,
        probe_size: int = DEFAULT_PROBE_SIZE,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
    ) -> None:
        self.encodings = tuple(encodings)
        self.probe_size = probe_size
        self.chunk_size = chunk_size

    def resolve_encoding(self, path: str) -> str:
        """Return the codec name to use for ``path``.

        A leading BOM wins.  Otherwise each candidate decoder is tried against
        the probe buffer with ``final=False`` so a half-read multi-byte
        character at the boundary is buffered instead of causing a false
        fallback.  ``latin-1`` is the last-resort guarantee.
        """
        with open(path, "rb") as handle:
            probe = handle.read(self.probe_size)

        if probe.startswith(codecs.BOM_UTF8):
            return "utf-8-sig"
        if probe.startswith(codecs.BOM_UTF32_LE) or probe.startswith(codecs.BOM_UTF32_BE):
            return "utf-32"
        if probe.startswith(codecs.BOM_UTF16_LE) or probe.startswith(codecs.BOM_UTF16_BE):
            return "utf-16"

        for encoding in self.encodings:
            decoder = codecs.getincrementaldecoder(encoding)("strict")
            try:
                decoder.decode(probe, final=False)
                return encoding
            except UnicodeDecodeError:
                continue
        return "latin-1"

    def iter_decoded_chunks(self, path: str, chunk_size: Optional[int] = None) -> Iterator[str]:
        """Yield decoded text in bounded chunks, preserving line endings.

        Reading in binary mode avoids newline translation on Windows, so the
        compiled output reproduces the source content faithfully.
        """
        encoding = self.resolve_encoding(path)
        decoder = codecs.getincrementaldecoder(encoding)("strict")
        size = chunk_size or self.chunk_size

        with open(path, "rb") as handle:
            while True:
                raw = handle.read(size)
                if not raw:
                    tail = decoder.decode(b"", final=True)
                    if tail:
                        yield tail
                    break
                yield decoder.decode(raw, final=False)
