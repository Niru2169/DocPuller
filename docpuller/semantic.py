"""Semantic / topic retrieval over scanned files.

This module is headless (no TUI imports) and unit-testable offline.  It builds
a per-scan SQLite index storing L2-normalized embedding blobs plus an FTS5
lexical index, and ranks files with a weighted Reciprocal Rank Fusion (RRF) of
lexical (BM25) and vector (cosine) results.

Design notes:
    * No standalone vector DB: all data lives in ``<root>/.docpuller_index.db``
      (SQLite WAL).  Embeddings are stored as raw ``float32`` blobs and cosine
      similarity is computed with NumPy when available, else pure Python.
    * Lexical search uses FTS5 with a sanitizer that strips operators so user
      queries can never trigger a syntax error.
    * When no embedder is available the module transparently degrades to
      lexical-only mode and reports it via :attr:`IndexStats.backend_used`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

try:  # NumPy is optional: fall back to pure-Python dot products.
    import numpy as _np
except Exception:  # pragma: no cover - depends on environment
    _np = None  # type: ignore

from .models import FileEntry
from .symbols import (
    FileSignals,
    extract_signals,
    resolve_local_imports,
    split_identifiers,
)

INDEX_FILENAME = ".docpuller_index.db"

__all__ = [
    "INDEX_FILENAME",
    "SemanticConfig",
    "SearchHit",
    "IndexStats",
    "Embedder",
    "FastEmbedder",
    "LlamaCppEmbedder",
    "LlamaCppClient",
    "IndexStore",
    "SemanticRetriever",
]


# ---------------------------------------------------------------------------
# Configuration & result types
# ---------------------------------------------------------------------------
@dataclass
class SemanticConfig:
    db_path: Optional[str] = None
    backend: str = "auto"  # auto | fastembed | llamacpp | lexical
    embed_model: str = "BAAI/bge-small-en-v1.5"
    embed_url: Optional[str] = None
    llm_url: Optional[str] = None
    llm_model: Optional[str] = None
    top_k: int = 20
    max_chunks_per_file: int = 4  # 1 header + up to 3 body chunks
    read_cap_bytes: int = 64 * 1024
    rrf_k: int = 60
    lex_weight: Optional[float] = None  # auto: 1.4 for code, else 1.0
    vec_weight: float = 1.0
    threshold_norm: float = 0.45
    expand_imports: bool = False
    expand_query: bool = False
    rerank: bool = False
    rerank_pool: int = 25
    request_timeout: float = 30.0

    CODE_EXTENSIONS = {
        ".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs", ".java", ".cs",
        ".c", ".cpp", ".h", ".hpp", ".sql", ".sh", ".ps1", ".yaml", ".yml",
        ".json", ".toml",
    }

    def resolved_lex_weight(self, entries: Sequence[FileEntry]) -> float:
        if self.lex_weight is not None:
            return float(self.lex_weight)
        is_code = any(os.path.splitext(e.name)[1].lower() in self.CODE_EXTENSIONS for e in entries)
        return 1.4 if is_code else 1.0


@dataclass
class SearchHit:
    entry: FileEntry
    score: float
    score_norm: float
    lex_rank: Optional[int] = None
    vec_rank: Optional[int] = None
    is_dependency: bool = False
    via: Optional[str] = None


@dataclass
class IndexStats:
    total: int = 0
    indexed: int = 0
    skipped_unchanged: int = 0
    removed: int = 0
    summarized: int = 0
    errors: List[str] = field(default_factory=list)
    backend_used: str = "lexical"


# ---------------------------------------------------------------------------
# Embedder protocol & implementations
# ---------------------------------------------------------------------------
class Embedder:
    """Protocol for embedding backends.  Implementations must return L2-normalized vectors."""

    model_id: str = ""

    def embed(self, texts: Sequence[str]) -> List[List[float]]:  # pragma: no cover - protocol
        raise NotImplementedError


class FastEmbedder(Embedder):
    """Embedding via ``fastembed`` (optional dependency)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        try:
            from fastembed import TextEmbedding  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(f"fastembed is not available: {exc}") from exc
        self.model_id = model_name
        self._model = TextEmbedding(model_name=model_name)

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        vectors = list(self._model.embed(list(texts)))
        return [_l2_normalize([float(x) for x in vec]) for vec in vectors]


class LlamaCppEmbedder(Embedder):
    """Embedding via an OpenAI-compatible llama.cpp / vLLM server."""

    def __init__(self, base_url: str, model: str = "BAAI/bge-small-en-v1.5", timeout: float = 30.0) -> None:
        self.model_id = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        payload = json.dumps({"input": list(texts), "model": self.model_id}).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/v1/embeddings",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Embedding request failed: {exc}") from exc
        items = data.get("data", [])
        items.sort(key=lambda item: item.get("index", 0))
        vectors: List[List[float]] = []
        for item in items:
            vectors.append(_l2_normalize([float(x) for x in item["embedding"]]))
        if len(vectors) != len(texts):
            raise RuntimeError("Embedding response count did not match input count")
        return vectors


def _l2_normalize(vector: List[float]) -> List[float]:
    if _np is not None:
        arr = _np.asarray(vector, dtype=_np.float32)
        norm = float(_np.sqrt(_np.sum(arr * arr)))
        if norm == 0.0:
            return vector
        return (arr / norm).tolist()
    norm = math.sqrt(sum(x * x for x in vector))
    if norm == 0.0:
        return vector
    return [x / norm for x in vector]


# ---------------------------------------------------------------------------
# llama.cpp SLM client (opt-in): query expansion, summaries, reranking
# ---------------------------------------------------------------------------
class LlamaCppClient:
    """Client for an OpenAI-compatible ``llama.cpp`` server (stdlib only)."""

    def __init__(
        self,
        base_url: str,
        model: Optional[str] = None,
        timeout: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def _post_chat(self, messages: Sequence[Dict[str, str]], temperature: float = 0.0) -> Dict:
        payload: Dict[str, object] = {
            "messages": list(messages),
            "temperature": temperature,
        }
        if self.model:
            payload["model"] = self.model
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
            raise RuntimeError(f"llama.cpp request failed: {exc}") from exc

    def _content(self, response: Dict) -> str:
        try:
            return response["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("Unexpected chat completion response shape") from exc

    def expand_query(self, query: str) -> List[str]:
        """Return 3-8 code keywords/synonyms for ``query`` (never raises)."""
        try:
            response = self._post_chat(
                [
                    {"role": "system", "content": "Expand a search query into 3-8 concise code keywords, comma-separated. Only keywords, no prose."},
                    {"role": "user", "content": query},
                ]
            )
            content = self._content(response)
            tokens = [t.strip(" ,.;:()[]{}\"'") for t in re.split(r"[,;\n]", content)]
            cleaned = [t for t in tokens if t and not t.lower().startswith("cannot") and len(t) <= 60]
            # De-duplicate while preserving order, always include the original.
            seen = {query.lower()}
            out = [query]
            for token in cleaned:
                if token.lower() not in seen:
                    seen.add(token.lower())
                    out.append(token)
                if len(out) >= 8:
                    break
            return out
        except Exception:
            return [query]

    def summarize_file(self, rel_path: str, symbols: Sequence[str], snippet: str) -> str:
        """Return a 1-3 sentence summary of a file (never raises)."""
        try:
            response = self._post_chat(
                [
                    {"role": "system", "content": "Summarize the code file in 1-3 sentences. Be concrete about purpose and key behavior."},
                    {"role": "user", "content": f"File: {rel_path}\nSymbols: {', '.join(symbols[:20])}\n\n{snippet[:4000]}"},
                ]
            )
            return self._content(response).strip()
        except Exception:
            return ""

    def rerank(self, query: str, candidates: Sequence[Tuple[str, str, str]]) -> Dict[str, float]:
        """Score candidates 0-10 as strict JSON; return {path: score}."""
        if not candidates:
            return {}
        lines = "\n".join(f"- path: {path}\n  text: {text[:600]}" for path, _symbols, text in candidates)
        try:
            response = self._post_chat(
                [
                    {"role": "system", "content": "Rank the candidates for the query. Reply with ONLY strict JSON like [{\"path\": \"...\", \"score\": 0-10}]."},
                    {"role": "user", "content": f"Query: {query}\n\n{lines}"},
                ],
                temperature=0.0,
            )
            content = self._content(response)
            start = content.find("[")
            end = content.rfind("]")
            if start == -1 or end == -1 or end <= start:
                raise ValueError("no JSON array in response")
            parsed = json.loads(content[start : end + 1])
            scores: Dict[str, float] = {}
            for item in parsed:
                path = item.get("path")
                score = item.get("score")
                if isinstance(path, str) and isinstance(score, (int, float)):
                    scores[path] = max(0.0, min(10.0, float(score)))
            return scores
        except Exception:
            return {}


# ---------------------------------------------------------------------------
# SQLite index store
# ---------------------------------------------------------------------------
_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS files (
    rel_path      TEXT PRIMARY KEY,
    mtime_ns      INTEGER NOT NULL,
    size          INTEGER NOT NULL,
    content_hash  TEXT NOT NULL,
    path_tokens   TEXT NOT NULL,
    symbols       TEXT NOT NULL,
    imports_json  TEXT NOT NULL,
    snippet       TEXT NOT NULL,
    summary       TEXT NOT NULL DEFAULT '',
    summary_hash  TEXT NOT NULL DEFAULT '',
    summary_model TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS chunks (
    rel_path    TEXT NOT NULL,
    chunk_idx   INTEGER NOT NULL,
    embed_model TEXT NOT NULL,
    dim         INTEGER NOT NULL,
    vector      BLOB NOT NULL,
    PRIMARY KEY (rel_path, chunk_idx, embed_model),
    FOREIGN KEY (rel_path) REFERENCES files(rel_path) ON DELETE CASCADE
);

CREATE VIRTUAL TABLE IF NOT EXISTS files_fts USING fts5(
    rel_path UNINDEXED,
    path_tokens,
    symbols,
    summary,
    snippet,
    tokenize = 'unicode61'
);
"""

# Column weights match (rel_path, path_tokens, symbols, summary, snippet).
_FTS_QUERY_TEMPLATE = "bm25(files_fts, 0.0, 3.0, 2.5, 1.5, 1.0)"

_PUNCT_CHARS = set('\\^$|?*()[]{}"\'`./:;,+=@!~')


def sanitize_fts_query(query: str) -> str:
    """Turn arbitrary user text into a safe FTS5 ``OR`` query.

    Extracts word/identifier tokens, drops punctuation/operators (so ``C++``,
    ``foo.bar()``, ``auth-token``, unbalanced quotes never raise a syntax
    error), and joins the remaining tokens with ``OR``.  Returns an empty
    string when nothing usable remains.
    """
    if not query:
        return ""
    # Split on whitespace and separators, keeping identifier-ish chunks.
    raw_tokens = re.findall(r"[0-9A-Za-z_]+", query)
    tokens: List[str] = []
    seen = set()
    for token in raw_tokens:
        if len(token) < 2 and not token.isdigit():
            # Keep very short tokens only if they are meaningful (>=2 chars).
            # Single characters are noise for FTS and rarely help.
            continue
        key = token.lower()
        if key in seen:
            continue
        seen.add(key)
        tokens.append(token)
    if not tokens:
        return ""
    return " OR ".join(f'"{token}"' for token in tokens)


class IndexStore:
    """Context-manageable SQLite wrapper for the semantic index."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self._conn = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self._conn.execute("PRAGMA journal_mode = WAL;")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "IndexStore":
        return self

    def __exit__(self, *exc_info) -> bool:
        self.close()
        return False

    # -- meta --------------------------------------------------------------
    def get_meta(self, key: str, default: Optional[str] = None) -> Optional[str]:
        row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else default

    def set_meta(self, key: str, value: str) -> None:
        self._conn.execute(
            "INSERT INTO meta (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )
        self._conn.commit()

    # -- files -------------------------------------------------------------
    def get_file(self, rel_path: str) -> Optional[sqlite3.Row]:
        return self._conn.execute("SELECT * FROM files WHERE rel_path = ?", (rel_path,)).fetchone()

    def upsert_file(
        self,
        rel_path: str,
        mtime_ns: int,
        size: int,
        content_hash: str,
        path_tokens: str,
        symbols: str,
        imports_json: str,
        snippet: str,
    ) -> None:
        self._conn.execute(
            "INSERT INTO files (rel_path, mtime_ns, size, content_hash, path_tokens, "
            "symbols, imports_json, snippet) VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(rel_path) DO UPDATE SET "
            "mtime_ns = excluded.mtime_ns, size = excluded.size, "
            "content_hash = excluded.content_hash, path_tokens = excluded.path_tokens, "
            "symbols = excluded.symbols, imports_json = excluded.imports_json, "
            "snippet = excluded.snippet",
            (rel_path, mtime_ns, size, content_hash, path_tokens, symbols, imports_json, snippet),
        )
        # Keep FTS in sync deterministically: delete then re-insert.
        self._conn.execute("DELETE FROM files_fts WHERE rel_path = ?", (rel_path,))
        self._conn.execute(
            "INSERT INTO files_fts (rel_path, path_tokens, symbols, summary, snippet) "
            "VALUES (?, ?, ?, ?, ?)",
            (rel_path, path_tokens, symbols, "", snippet),
        )
        self._conn.commit()

    def update_summary(self, rel_path: str, summary: str, content_hash: str, model: str) -> None:
        self._conn.execute(
            "UPDATE files SET summary = ?, summary_hash = ?, summary_model = ? WHERE rel_path = ?",
            (summary, content_hash, model, rel_path),
        )
        # Refresh only the summary column in FTS to avoid losing snippet data.
        self._conn.execute("DELETE FROM files_fts WHERE rel_path = ?", (rel_path,))
        row = self._conn.execute(
            "SELECT path_tokens, symbols, snippet FROM files WHERE rel_path = ?", (rel_path,)
        ).fetchone()
        if row is not None:
            self._conn.execute(
                "INSERT INTO files_fts (rel_path, path_tokens, symbols, summary, snippet) "
                "VALUES (?, ?, ?, ?, ?)",
                (rel_path, row["path_tokens"], row["symbols"], summary, row["snippet"]),
            )
        self._conn.commit()

    def delete_file(self, rel_path: str) -> None:
        self._conn.execute("DELETE FROM files WHERE rel_path = ?", (rel_path,))
        self._conn.execute("DELETE FROM chunks WHERE rel_path = ?", (rel_path,))
        self._conn.execute("DELETE FROM files_fts WHERE rel_path = ?", (rel_path,))
        self._conn.commit()

    def all_rel_paths(self) -> List[str]:
        return [row[0] for row in self._conn.execute("SELECT rel_path FROM files")]

    def chunks_for(self, rel_path: str, embed_model: str) -> List[sqlite3.Row]:
        return self._conn.execute(
            "SELECT chunk_idx, vector, dim FROM chunks WHERE rel_path = ? AND embed_model = ? "
            "ORDER BY chunk_idx",
            (rel_path, embed_model),
        ).fetchall()

    def save_chunk(self, rel_path: str, chunk_idx: int, embed_model: str, vector: Sequence[float]) -> None:
        import array

        blob = array.array("f", vector).tobytes()
        self._conn.execute(
            "INSERT INTO chunks (rel_path, chunk_idx, embed_model, dim, vector) "
            "VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(rel_path, chunk_idx, embed_model) DO UPDATE SET vector = excluded.vector, dim = excluded.dim",
            (rel_path, chunk_idx, embed_model, len(vector), blob),
        )
        self._conn.commit()

    def clear_chunks_for_model(self, rel_path: str, embed_model: str) -> None:
        self._conn.execute(
            "DELETE FROM chunks WHERE rel_path = ? AND embed_model = ?",
            (rel_path, embed_model),
        )
        self._conn.commit()


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
def _chunks(text: str, max_chunks: int, size: int = 1500, overlap: int = 200) -> List[str]:
    """Split text into a header chunk plus overlapping body chunks."""
    if not text:
        return [""] if max_chunks > 0 else []
    # Header chunk: first 40 lines or 1,500 chars, whichever first.
    lines = text.splitlines(keepends=True)
    header_lines: List[str] = []
    header_len = 0
    for line in lines[:40]:
        if header_len + len(line) > 800 and header_lines:
            break
        header_lines.append(line)
        header_len += len(line)
    header = "".join(header_lines) or text[:800]
    chunks: List[str] = [header[:1500]]

    if max_chunks <= 1:
        return chunks[:max_chunks]

    body = text[1500:]
    step = max(1, size - overlap)
    start = 0
    while len(chunks) < max_chunks and start < len(body):
        piece = body[start : start + size]
        if not piece:
            break
        chunks.append(piece)
        start += step
    return chunks[:max_chunks]


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
class SemanticRetriever:
    """Build/refresh the index and run hybrid queries."""

    def __init__(
        self,
        config: SemanticConfig,
        reader=None,
        embedder: Optional[Embedder] = None,
        llm_client: Optional[LlamaCppClient] = None,
    ) -> None:
        from .textio import TextReader

        self.config = config
        self.reader = reader or TextReader()
        self.embedder = embedder
        self.llm_client = llm_client
        self._store: Optional[IndexStore] = None
        self._np = _np

    # -- store lifecycle ---------------------------------------------------
    def _get_store(self) -> IndexStore:
        if self._store is None:
            db_path = self.config.db_path or os.path.join(
                os.path.abspath(os.getcwd()), INDEX_FILENAME
            )
            self._store = IndexStore(db_path)
        return self._store

    def close(self) -> None:
        if self._store is not None:
            self._store.close()
            self._store = None

    def __del__(self) -> None:  # best-effort: release the DB file on GC
        try:
            self.close()
        except Exception:  # pragma: no cover - interpreter shutdown
            pass

    def __enter__(self) -> "SemanticRetriever":
        return self

    def __exit__(self, *exc_info) -> bool:
        self.close()
        return False

    # -- indexing ----------------------------------------------------------
    def _embedder_for(self) -> Optional[Embedder]:
        if self.embedder is not None:
            return self.embedder
        if self.config.backend in ("fastembed", "auto"):
            try:
                self.embedder = FastEmbedder(self.config.embed_model)
                return self.embedder
            except Exception:
                if self.config.backend == "fastembed":
                    raise
        if self.config.backend in ("llamacpp", "auto") and self.config.embed_url:
            try:
                self.embedder = LlamaCppEmbedder(self.config.embed_url, self.config.embed_model, self.config.request_timeout)
                return self.embedder
            except Exception:
                if self.config.backend == "llamacpp":
                    raise
        return None

    def build_or_update(
        self,
        entries: Sequence[FileEntry],
        on_progress: Optional[Callable[[str], None]] = None,
    ) -> IndexStats:
        stats = IndexStats(total=len(entries))
        store = self._get_store()
        embedder = self._embedder_for()
        backend = "lexical" if embedder is None else embedder.model_id
        stats.backend_used = backend

        embed_model = self.config.embed_model if embedder is not None else "none"
        if embedder is not None:
            store.set_meta("embed_model", embed_model)

        root = os.path.abspath(entries[0].root) if entries else os.path.dirname(os.path.abspath(store.db_path))
        store.set_meta("root", root)
        current_paths = {entry.rel_path for entry in entries}

        # Prune only files that no longer exist on disk (so switching filters
        # does not discard cached rows for files outside the active set).
        for rel_path in store.all_rel_paths():
            if rel_path not in current_paths:
                full = os.path.join(root, rel_path)
                if not os.path.exists(full):
                    store.delete_file(rel_path)
                    stats.removed += 1

        for entry in entries:
            try:
                stat = os.stat(entry.path)
                mtime_ns = stat.st_mtime_ns
                size = stat.st_size
                cached = store.get_file(entry.rel_path)
                need_embed = embedder is not None
                if (
                    cached is not None
                    and cached["mtime_ns"] == mtime_ns
                    and cached["size"] == size
                    and not need_embed
                ):
                    stats.skipped_unchanged += 1
                    continue
                if (
                    cached is not None
                    and cached["mtime_ns"] == mtime_ns
                    and cached["size"] == size
                    and need_embed
                ):
                    # Re-check that embeddings exist for the active model.
                    has_vectors = bool(store.chunks_for(entry.rel_path, embed_model))
                    if has_vectors and store.get_meta("embed_model") == embed_model:
                        stats.skipped_unchanged += 1
                        continue

                text = "".join(self.reader.iter_decoded_chunks(entry.path))[
                    : self.config.read_cap_bytes
                ]
                content_hash = hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()
                signals: FileSignals = extract_signals(entry.rel_path, text)
                path_tokens = split_identifiers(entry.rel_path) + " " + split_identifiers(
                    os.path.splitext(entry.name)[0]
                )
                symbols_text = "\n".join(signals.symbols)
                imports_json = json.dumps(signals.imports)

                if embedder is not None:
                    chunks = _chunks(text, self.config.max_chunks_per_file)
                    vectors = embedder.embed(chunks) if chunks else []
                else:
                    chunks, vectors = [], []

                # Insert the file row first: chunks reference it (FK).
                store.upsert_file(
                    entry.rel_path,
                    mtime_ns,
                    size,
                    content_hash,
                    path_tokens,
                    symbols_text,
                    imports_json,
                    signals.snippet,
                )

                if embedder is not None:
                    store.clear_chunks_for_model(entry.rel_path, embed_model)
                    for idx, (chunk, vector) in enumerate(zip(chunks, vectors)):
                        store.save_chunk(entry.rel_path, idx, embed_model, vector)
                stats.indexed += 1
            except Exception as exc:  # noqa: BLE001 - per-file resilience
                stats.errors.append(f"{entry.rel_path}: {exc}")
            if on_progress is not None:
                on_progress(entry.rel_path)
        return stats

    def generate_summaries(
        self,
        entries: Sequence[FileEntry],
        on_progress: Optional[Callable[[str], None]] = None,
    ) -> IndexStats:
        stats = IndexStats(total=len(entries))
        if self.llm_client is None:
            stats.backend_used = "none"
            stats.errors.append("No LLM client configured; summaries skipped.")
            return stats
        store = self._get_store()
        model = self.config.llm_model or "llama-summarize"
        for entry in entries:
            try:
                cached = store.get_file(entry.rel_path)
                if cached is None:
                    continue
                content_hash = cached["content_hash"]
                if cached["summary_hash"] == content_hash and cached["summary_model"] == model:
                    # Unchanged summary: skip regeneration.
                    continue
                text = "".join(self.reader.iter_decoded_chunks(entry.path))[: self.config.read_cap_bytes]
                signals = extract_signals(entry.rel_path, text)
                summary = self.llm_client.summarize_file(entry.rel_path, signals.symbols, signals.snippet)
                if summary:
                    store.update_summary(entry.rel_path, summary, content_hash, model)
                    stats.summarized += 1
            except Exception as exc:  # noqa: BLE001
                stats.errors.append(f"{entry.rel_path}: {exc}")
            if on_progress is not None:
                on_progress(entry.rel_path)
        return stats

    # -- search ------------------------------------------------------------
    def _lexical_query(self, query: str) -> str:
        sanitized = sanitize_fts_query(query)
        if not sanitized:
            return ""
        if self.config.expand_query and self.llm_client is not None:
            expanded = self.llm_client.expand_query(query)
            extra = [token for token in expanded[1:] if token]
            if extra:
                extra_tokens = sanitize_fts_query(" OR ".join(extra))
                if extra_tokens:
                    sanitized = f"({sanitized} OR {extra_tokens})"
        return sanitized

    def _lexical_search(
        self, store: IndexStore, query: str, entries: Sequence[FileEntry]
    ) -> List[Tuple[str, float]]:
        match = self._lexical_query(query)
        if not match:
            return []
        # Restrict to the active entries.
        paths = {entry.rel_path for entry in entries}
        if not paths:
            return []
        placeholders = ",".join("?" for _ in paths)
        sql = (
            f"SELECT rel_path, {_FTS_QUERY_TEMPLATE} AS score "
            "FROM files_fts WHERE files_fts MATCH ? AND rel_path IN (" + placeholders + ") "
            "ORDER BY score ASC"
        )
        rows = store._conn.execute(sql, [match, *paths]).fetchall()
        # bm25(): more negative = better.  Sort ascending (already), rank 1-based.
        ranked = [(row["rel_path"], float(row["score"])) for row in rows if row["rel_path"] in paths]
        return ranked

    def _vector_search(
        self,
        store: IndexStore,
        query: str,
        entries: Sequence[FileEntry],
        embedder: Embedder,
    ) -> List[Tuple[str, float]]:
        embed_model = self.config.embed_model
        query_vector = embedder.embed([query])[0]
        scores: Dict[str, float] = {}
        for entry in entries:
            chunks = store.chunks_for(entry.rel_path, embed_model)
            if not chunks:
                continue
            best = 0.0
            for chunk in chunks:
                vector = _array_to_float(chunk["vector"])
                similarity = _dot(query_vector, vector, self._np)
                if similarity > best:
                    best = similarity
            scores[entry.rel_path] = best
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        return ranked

    def search(
        self,
        query: str,
        entries: Sequence[FileEntry],
        *,
        top_k: Optional[int] = None,
        expand_imports: Optional[bool] = None,
        expand_query: Optional[bool] = None,
        rerank: Optional[bool] = None,
    ) -> Tuple[List[SearchHit], IndexStats]:
        expand_imports = self.config.expand_imports if expand_imports is None else expand_imports
        expand_query = self.config.expand_query if expand_query is None else expand_query
        rerank = self.config.rerank if rerank is None else rerank
        limit = top_k or self.config.top_k

        stats = IndexStats(total=len(entries), backend_used="lexical")
        entries_by_rel = {entry.rel_path: entry for entry in entries}

        store = self._get_store()
        embedder = self._embedder_for()

        # Ensure the index is at least as fresh as the entries for lexical hits.
        if embedder is None and self.config.backend != "lexical":
            # auto with no embedder -> lexical fallback, but still index metadata
            # lazily is unnecessary; BM25 works from the FTS table which is
            # populated by build_or_update.
            pass

        lex_ranked = self._lexical_search(store, query, entries)
        stats.backend_used = "lexical"

        vec_ranked: List[Tuple[str, float]] = []
        if embedder is not None:
            try:
                vec_ranked = self._vector_search(store, query, entries, embedder)
                stats.backend_used = embedder.model_id
            except Exception as exc:  # noqa: BLE001
                stats.errors.append(f"vector search failed: {exc}")
                vec_ranked = []
                stats.backend_used = "lexical"

        # Build 1-based maps.
        lex_rank_map = {path: rank for rank, (path, _score) in enumerate(lex_ranked, start=1)}
        vec_rank_map = {path: rank for rank, (path, _score) in enumerate(vec_ranked, start=1)}

        lex_weight = self.config.resolved_lex_weight(entries)
        vec_weight = self.config.vec_weight
        k = self.config.rrf_k

        combined: Dict[str, float] = {}
        for path in set(lex_rank_map) | set(vec_rank_map):
            score = 0.0
            if path in lex_rank_map:
                score += lex_weight / (k + lex_rank_map[path])
            if path in vec_rank_map:
                score += vec_weight / (k + vec_rank_map[path])
            combined[path] = score

        if not combined:
            return [], stats

        max_rrf = max(combined.values())
        ranked_paths = sorted(combined, key=lambda path: combined[path], reverse=True)

        # Optional 1-hop import expansion: direct dependencies get a bonus and
        # are always included, even if they had no lexical/vector match.
        dependency_bonus: Dict[str, float] = {}
        if expand_imports:
            for entry in entries:
                cached = store.get_file(entry.rel_path)
                if cached is None:
                    continue
                imports = json.loads(cached["imports_json"])
                for dep in resolve_local_imports(entry, imports, entries_by_rel):
                    dependency_bonus[dep.rel_path] = dependency_bonus.get(dep.rel_path, 0.0) + 0.5
            for path in dependency_bonus:
                combined[path] = combined.get(path, 0.0) + 0.5
            ranked_paths = sorted(combined, key=lambda path: combined[path], reverse=True)
            max_rrf = max(combined.values()) if combined else 1.0

        # Optional LLM reranking over the pooled top hits.
        if rerank and self.llm_client is not None:
            pool = ranked_paths[: self.config.rerank_pool]
            candidates: List[Tuple[str, str, str]] = []
            for path in pool:
                cached = store.get_file(path)
                if cached is None:
                    continue
                text = f"{cached['path_tokens']} {cached['symbols']} {cached['summary']} {cached['snippet']}"
                candidates.append((path, cached["symbols"], text))
            scores = self.llm_client.rerank(query, candidates)
            if scores:
                adjusted: Dict[str, float] = {}
                for path in ranked_paths:
                    if path in scores:
                        # Blend LLM score (0-10) with the RRF score.
                        adjusted[path] = combined[path] + (scores[path] / 10.0) * 0.5
                    else:
                        adjusted[path] = combined[path]
                combined = adjusted
                max_rrf = max(combined.values()) or 1.0
                ranked_paths = sorted(combined, key=lambda path: combined[path], reverse=True)

        hits: List[SearchHit] = []

        def make_hit(path: str) -> SearchHit:
            entry = entries_by_rel[path]
            raw_score = combined[path]
            return SearchHit(
                entry=entry,
                score=raw_score,
                score_norm=(raw_score / max_rrf) if max_rrf else 0.0,
                lex_rank=lex_rank_map.get(path),
                vec_rank=vec_rank_map.get(path),
                is_dependency=path in dependency_bonus,
                via="imports" if path in dependency_bonus else None,
            )

        seen: set[str] = set()
        for path in ranked_paths[:limit]:
            seen.add(path)
            hits.append(make_hit(path))

        # Always include dependencies that fell outside the top limit.
        for path in sorted(dependency_bonus, key=lambda p: -combined[p]):
            if path in seen:
                continue
            seen.add(path)
            hits.append(make_hit(path))

        return hits, stats


def _array_to_float(blob: bytes) -> List[float]:
    import array

    arr = array.array("f")
    arr.frombytes(blob)
    return list(arr)


def _dot(a: Sequence[float], b: Sequence[float], np_module) -> float:
    if np_module is not None:
        return float(np_module.dot(_np.asarray(a, dtype=_np.float32), _np.asarray(b, dtype=_np.float32)))
    total = 0.0
    for x, y in zip(a, b):
        total += x * y
    return total
