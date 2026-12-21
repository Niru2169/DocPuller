"""DocPuller.

Consolidate Markdown (``.md``) and plain-text (``.txt``) files from a directory
tree into a single compiled document, using an interactive keyboard-driven TUI.

The package is deliberately split into small, focused modules so that the
scanning / filtering / compilation logic can be tested independently of the UI:

    models      -- immutable file descriptions and the selection model
    filters     -- extension / regex / directory filtering rules
    scanner     -- lazy, error-tolerant ``os.walk`` traversal
    textio      -- encoding detection and chunked (streaming) decoding
    preview     -- bounded, encoding-aware file previews
    compiler    -- streaming writer that produces the compiled document
    utils       -- timestamped default output filename
    tui         -- rich + prompt_toolkit interactive interface
"""

from .models import FileEntry, ScanConfig, SelectionModel
from .filters import FilterEngine
from .scanner import FileScanner, ScanResult, ScanStats
from .textio import TextReader, human_size
from .preview import FilePreviewer, Preview
from .compiler import Compiler, CompileResult
from .symbols import FileSignals, extract_signals, resolve_local_imports, split_identifiers
from .textio import estimate_tokens
from .utils import default_output_name
from .tui import TUIApp

try:  # optional heavy/extra modules: never break the core on import
    from .semantic import (  # noqa: F401
        INDEX_FILENAME,
        FastEmbedder,
        IndexStats,
        IndexStore,
        LlamaCppClient,
        LlamaCppEmbedder,
        SearchHit,
        SemanticConfig,
        SemanticRetriever,
    )
except Exception:  # pragma: no cover - semantic is optional at runtime
    pass

__version__ = "1.0.0"

__all__ = [
    "FileEntry",
    "ScanConfig",
    "SelectionModel",
    "FilterEngine",
    "FileScanner",
    "ScanResult",
    "ScanStats",
    "TextReader",
    "human_size",
    "FilePreviewer",
    "Preview",
    "Compiler",
    "CompileResult",
    "default_output_name",
    "estimate_tokens",
    "FileSignals",
    "extract_signals",
    "resolve_local_imports",
    "split_identifiers",
    "TUIApp",
]
