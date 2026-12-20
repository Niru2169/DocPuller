"""Small helpers shared by the CLI and the TUI."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Optional

__all__ = ["default_output_name", "TIMESTAMP_PATTERN"]

TIMESTAMP_PATTERN = re.compile(r"^\d{8}_\d{6}$")


def default_output_name(base: str = "compiled_output", extension: str = ".txt", when: Optional[datetime] = None) -> str:
    """Return a timestamped default output name, e.g. ``compiled_output_20261221_153012.txt``.

    Args:
        base: Prefix before the timestamp.
        extension: File extension, with or without a leading dot.
        when: Optional datetime (mainly for deterministic tests).  Defaults to
            the current local time at the moment this function is called.
    """
    stamp = (when or datetime.now()).strftime("%Y%m%d_%H%M%S")
    ext = extension if extension.startswith(".") else "." + extension
    return f"{base}_{stamp}{ext}"
