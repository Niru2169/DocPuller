"""Tests for the semantic/topic retrieval layer.

All tests run offline and fast: embeddings use a fake embedder and the
llama.cpp client is exercised with mocked ``urlopen`` (no network, no model
downloads).
"""

from __future__ import annotations

import io
import json
import os
import sqlite3
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from docpuller.models import FileEntry, ScanConfig
from docpuller.scanner import FileScanner
from docpuller.symbols import (
    extract_signals,
    resolve_local_imports,
    split_identifiers,
)
from docpuller.semantic import (
    INDEX_FILENAME,
    SemanticConfig,
    SemanticRetriever,
    LlamaCppClient,
    LlamaCppEmbedder,
    sanitize_fts_query,
)


class FakeEmbedder:
    """Deterministic two-dimension embedder based on keywords."""

    model_id = "fake-2d"

    def embed(self, texts):
        vectors = []
        for text in texts:
            alpha = 1.0 if "alpha" in text.lower() else 0.0
            beta = 1.0 if "beta" in text.lower() else 0.0
            norm = (alpha * alpha + beta * beta) ** 0.5 or 1.0
            vectors.append([alpha / norm, beta / norm])
        return vectors


class SemanticTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "pkg").mkdir()
        (self.root / "pkg" / "__init__.py").write_text("", encoding="utf-8")
        (self.root / "pkg" / "mod.py").write_text("VALUE = 1\n", encoding="utf-8")
        (self.root / "auth.py").write_text(
            "def login_user(username, password):\n"
            "    token = getUserToken(username)\n"
            "    return token\n",
            encoding="utf-8",
        )
        (self.root / "alpha.py").write_text("def alpha_handler():\n    return 'alpha'\n", encoding="utf-8")
        (self.root / "beta.ts").write_text(
            "export function betaHandler() { return 'beta'; }\n",
            encoding="utf-8",
        )
        (self.root / "notes.md").write_text(
            "# Alpha Report\n\nBeta notes about alpha and beta.\n", encoding="utf-8"
        )
        self.config = ScanConfig(root=str(self.root), extensions={".py", ".ts", ".md"})
        self.entries = FileScanner(self.config).collect().entries
        # Cleanups run LIFO; the temp dir is removed after any DB is closed.
        self.addCleanup(self.temp.cleanup)

    def _retriever(self, backend="lexical", embedder=None, **overrides):
        config = SemanticConfig(
            backend=backend,
            db_path=str(self.root / ".docpuller_index.db"),
            **overrides,
        )
        retriever = SemanticRetriever(config, embedder=embedder)
        self.addCleanup(retriever.close)
        return retriever

    # -- symbols -----------------------------------------------------------
    def test_split_identifiers(self) -> None:
        result = split_identifiers("getUserToken")
        self.assertIn("getusertoken", result)
        self.assertIn("user", result)
        self.assertIn("token", result)
        # snake_case and separators
        snake = split_identifiers("my_file-name")
        self.assertIn("my", snake)
        self.assertIn("file", snake)
        self.assertIn("name", snake)

    def test_python_ast_signals(self) -> None:
        text = (
            '"""Module docstring."""\n'
            "import os\n"
            "from pkg.mod import VALUE, helper\n"
            "class Outer:\n"
            "    def method(self):\n"
            "        pass\n"
            "async def fetch_data():\n"
            "    pass\n"
        )
        signals = extract_signals("mod.py", text)
        self.assertIn("Outer", signals.symbols)
        self.assertIn("Outer.method", signals.symbols)
        self.assertIn("fetch_data", signals.symbols)
        self.assertIn("pkg.mod", signals.imports)  # module
        self.assertIn("VALUE", signals.imports)  # imported name
        self.assertTrue(signals.snippet)

    def test_python_syntax_error_fallback(self) -> None:
        text = "def broken(:\n    pass\nclass AlsoBroken:\n    pass\n"
        signals = extract_signals("broken.py", text)
        # Fallback still extracts class/function names via regex.
        self.assertIn("AlsoBroken", signals.symbols)
        self.assertIn("broken", " ".join(signals.symbols).lower())

    def test_web_and_markdown_extraction(self) -> None:
        ts = extract_signals(
            "a.ts",
            "export class Foo {}\nconst bar = () => 1;\nimport x from './foo';\n",
        )
        self.assertIn("Foo", ts.symbols)
        self.assertIn("bar", ts.symbols)
        self.assertIn("./foo", ts.imports)

        md = extract_signals("doc.md", "# Title\n\n## Section\n\n### Subsection\n")
        self.assertIn("Title", md.symbols)
        self.assertIn("Section", md.symbols)
        self.assertIn("Subsection", md.symbols)

    def test_resolve_local_imports_stays_within_entries(self) -> None:
        entries = FileScanner(ScanConfig(root=str(self.root), extensions={".py"})).collect().entries
        by_rel = {entry.rel_path: entry for entry in entries}
        main = by_rel["auth.py"]
        # auth.py imports nothing local in this fixture; craft a resolver check:
        signals = extract_signals("auth.py", (self.root / "auth.py").read_text(encoding="utf-8"))
        deps = resolve_local_imports(main, signals.imports, by_rel)
        for dep in deps:
            self.assertIn(dep.rel_path, by_rel)  # never outside the scanned set
            self.assertFalse(dep.rel_path.startswith(".."))

        # Escaping import must not resolve outside entries_by_rel.
        escaping = resolve_local_imports(
            main,
            ["../../etc/passwd", "./../../secret"],
            by_rel,
        )
        self.assertEqual(escaping, [])

    # -- sanitizer ----------------------------------------------------------
    def test_sanitize_fts_query_never_errors(self) -> None:
        for query in ["C++", "foo.bar()", "auth-token", 'say "hi"', "a*b", "(unbalanced", "getUserToken", ""]:
            sanitized = sanitize_fts_query(query)
            # Whatever remains must be a valid OR of quoted tokens.
            if sanitized:
                self.assertNotIn(" OR OR", sanitized)
                self.assertTrue(sanitized.startswith('"'))
                self.assertTrue(sanitized.endswith('"'))

    def test_fts5_search_handles_punctuation_query(self) -> None:
        retriever = self._retriever()
        retriever.build_or_update(self.entries)
        hits, _ = retriever.search("foo.bar() (test) C++", self.entries, top_k=10)
        # Should not raise; may be empty but must return a tuple.
        self.assertIsInstance(hits, list)

    # -- incremental cache --------------------------------------------------
    def test_incremental_cache_and_prune(self) -> None:
        retriever = self._retriever()
        first = retriever.build_or_update(self.entries)
        self.assertEqual(first.indexed, len(self.entries))
        second = retriever.build_or_update(self.entries)
        self.assertEqual(second.indexed, 0)
        self.assertEqual(second.skipped_unchanged, len(self.entries))

        # Modify one file -> only it is re-indexed.
        time.sleep(0.01)
        (self.root / "alpha.py").write_text("def alpha_handler():\n    return 'changed'\n", encoding="utf-8")
        third = retriever.build_or_update(self.entries)
        self.assertEqual(third.indexed, 1)
        self.assertEqual(third.skipped_unchanged, len(self.entries) - 1)

        # Delete a file and rescan -> pruned.
        (self.root / "beta.ts").unlink()
        remaining = [e for e in self.entries if e.rel_path != "beta.ts"]
        pruned = retriever.build_or_update(remaining)
        self.assertEqual(pruned.removed, 1)

    # -- RRF / backends -----------------------------------------------------
    def test_weighted_rrf_with_fake_embedder(self) -> None:
        retriever = self._retriever(backend="fastembed", embedder=FakeEmbedder())
        retriever.build_or_update(self.entries)
        hits, stats = retriever.search("alpha beta", self.entries, top_k=10)
        self.assertNotEqual(stats.backend_used, "lexical")
        self.assertTrue(hits)
        for hit in hits:
            # Vector rank is always present when an embedder is active; a file
            # may appear in only one of the two rankings, so lexical rank is
            # optional.
            self.assertIsNotNone(hit.vec_rank)
            self.assertGreaterEqual(hit.score_norm, 0.0)
            self.assertLessEqual(hit.score_norm, 1.0)
        self.assertTrue(any(hit.lex_rank is not None for hit in hits))
        self.assertEqual(max(h.score_norm for h in hits), 1.0)

    def test_lexical_only_fallback(self) -> None:
        retriever = self._retriever(backend="lexical")
        retriever.build_or_update(self.entries)
        hits, stats = retriever.search("alpha", self.entries, top_k=10)
        self.assertEqual(stats.backend_used, "lexical")
        for hit in hits:
            self.assertIsNone(hit.vec_rank)

    def test_auto_without_embedder_falls_back_to_lexical(self) -> None:
        retriever = self._retriever(backend="auto")
        # No embedder injected and fastembed should not be installed in the
        # test environment; force lexical by pointing backend auto but with a
        # guaranteed-absent optional dependency via monkeypatch of the factory.
        with patch("docpuller.semantic.FastEmbedder", side_effect=RuntimeError("no fastembed")):
            stats = retriever.build_or_update(self.entries)
        self.assertEqual(stats.backend_used, "lexical")
        hits, _ = retriever.search("alpha", self.entries, top_k=5)
        self.assertTrue(hits)

    # -- llama.cpp client (mocked HTTP) --------------------------------------
    def _mock_urlopen(self, payload: dict):
        raw = json.dumps(payload).encode("utf-8")

        class FakeResponse:
            def __init__(self, data):
                self._data = data

            def read(self):
                return self._data

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        return lambda request, timeout=None: FakeResponse(raw)

    def test_llama_embedder_normalizes(self) -> None:
        client = LlamaCppEmbedder("http://localhost:8080", "test-model")
        payload = {"data": [{"index": 0, "embedding": [3.0, 4.0]}]}
        with patch("docpuller.semantic.urllib.request.urlopen", self._mock_urlopen(payload)):
            vectors = client.embed(["anything"])
        self.assertEqual(len(vectors), 1)
        norm = sum(v * v for v in vectors[0]) ** 0.5
        self.assertAlmostEqual(norm, 1.0, places=5)

    def test_expand_query(self) -> None:
        client = LlamaCppClient("http://localhost:8080", "test-model")
        payload = {"choices": [{"message": {"content": "alpha, beta, alpha"}}]}
        with patch("docpuller.semantic.urllib.request.urlopen", self._mock_urlopen(payload)):
            expanded = client.expand_query("root query")
        self.assertEqual(expanded[0], "root query")
        self.assertIn("alpha", expanded)
        self.assertIn("beta", expanded)
        self.assertEqual(len(expanded), len(set(e.lower() for e in expanded)))

    def test_expand_query_failure_falls_back_to_original(self) -> None:
        client = LlamaCppClient("http://localhost:8080", "test-model")

        def boom(*args, **kwargs):
            raise RuntimeError("network down")

        with patch("docpuller.semantic.urllib.request.urlopen", boom):
            self.assertEqual(client.expand_query("q"), ["q"])

    def test_summarize_and_cache(self) -> None:
        client = LlamaCppClient("http://localhost:8080", "test-model")
        payload = {"choices": [{"message": {"content": "Does X."}}]}
        with patch("docpuller.semantic.urllib.request.urlopen", self._mock_urlopen(payload)):
            summary = client.summarize_file("a.py", ["f"], "snippet")
        self.assertEqual(summary, "Does X.")

        # Retriever-level caching by content hash + model.
        config = SemanticConfig(
            backend="lexical",
            llm_url="http://localhost:8080",
            llm_model="test-model",
            db_path=str(self.root / ".docpuller_index.db"),
        )
        retriever = SemanticRetriever(config)
        retriever.build_or_update(self.entries)
        calls = {"n": 0}

        class CountingClient:
            def summarize_file(self, rel_path, symbols, snippet):
                calls["n"] += 1
                return "cached summary"

        retriever.llm_client = CountingClient()
        first = retriever.generate_summaries(self.entries)
        self.assertEqual(calls["n"], len(self.entries))
        second = retriever.generate_summaries(self.entries)
        self.assertEqual(calls["n"], len(self.entries))  # unchanged -> no new calls
        self.assertEqual(first.summarized, len(self.entries))
        self.assertEqual(second.summarized, 0)

        # Summaries augment the stored row (and are searchable), not replace it.
        connection = sqlite3.connect(config.db_path)
        try:
            row = connection.execute(
                "SELECT summary, snippet FROM files WHERE rel_path = ?", ("alpha.py",)
            ).fetchone()
        finally:
            connection.close()
        self.assertEqual(row[0], "cached summary")
        self.assertTrue(row[1])  # snippet/symbols still present

    def test_rerank_malformed_json_falls_back(self) -> None:
        client = LlamaCppClient("http://localhost:8080", "test-model")
        payload = {"choices": [{"message": {"content": "Sorry, I cannot answer that."}}]}
        with patch("docpuller.semantic.urllib.request.urlopen", self._mock_urlopen(payload)):
            self.assertEqual(client.rerank("q", [("a.py", "", "text")]), {})

    def test_rerank_timeout_falls_back(self) -> None:
        client = LlamaCppClient("http://localhost:8080", "test-model", timeout=0.01)

        def timeout(*args, **kwargs):
            raise TimeoutError("slow")

        with patch("docpuller.semantic.urllib.request.urlopen", timeout):
            self.assertEqual(client.rerank("q", [("a.py", "", "text")]), {})

    def test_rerank_valid_json(self) -> None:
        client = LlamaCppClient("http://localhost:8080", "test-model")
        payload = {
            "choices": [
                {
                    "message": {
                        "content": '[{"path": "a.py", "score": 8}, {"path": "b.py", "score": 3}]'
                    }
                }
            ]
        }
        with patch("docpuller.semantic.urllib.request.urlopen", self._mock_urlopen(payload)):
            scores = client.rerank("q", [("a.py", "", ""), ("b.py", "", "")])
        self.assertEqual(scores, {"a.py": 8.0, "b.py": 3.0})

    def test_expand_imports_includes_dependency(self) -> None:
        (self.root / "app.py").write_text(
            "from pkg.mod import VALUE\n\ndef run():\n    return VALUE\n",
            encoding="utf-8",
        )
        entries = FileScanner(
            ScanConfig(root=str(self.root), extensions={".py"})
        ).collect().entries
        retriever = self._retriever()
        retriever.build_or_update(entries)

        hits, _ = retriever.search("run", entries, top_k=10, expand_imports=True)
        paths = {hit.entry.rel_path: hit for hit in hits}
        self.assertIn("app.py", paths)
        self.assertIn("pkg/mod.py", paths)
        self.assertTrue(paths["pkg/mod.py"].is_dependency)
        self.assertEqual(paths["pkg/mod.py"].via, "imports")

        # Without expansion the dependency is not forced in.
        hits_no, _ = retriever.search("run", entries, top_k=10, expand_imports=False)
        self.assertNotIn("pkg/mod.py", {hit.entry.rel_path for hit in hits_no})

    # -- estimate_tokens ----------------------------------------------------
    def test_estimate_tokens(self) -> None:
        from docpuller.textio import estimate_tokens

        self.assertEqual(estimate_tokens(0), 0)
        self.assertEqual(estimate_tokens(-5), 0)
        self.assertEqual(estimate_tokens(4), 1)
        self.assertEqual(estimate_tokens(1000), 250)


class TuiSemanticStateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "a.py").write_text("print('alpha')\n", encoding="utf-8")
        (self.root / "b.md").write_text("# Beta\n", encoding="utf-8")
        self.entries = FileScanner(
            ScanConfig(root=str(self.root), extensions={".py", ".md"})
        ).collect().entries

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_show_summary_reports_selected_tokens(self) -> None:
        from docpuller.tui import TUIApp
        from rich.console import Console

        app = TUIApp(start_root=str(self.root))
        app.entries = self.entries
        app.model.select_all(self.entries)
        buffer = io.StringIO()
        app.console = Console(file=buffer, force_terminal=False)
        app.show_summary()
        output = buffer.getvalue()
        self.assertIn("Selected est. tokens", output)
        self.assertIn("~", output)

    def test_batch_select_includes_topic_options(self) -> None:
        import docpuller.tui as tui

        app = tui.TUIApp(start_root=str(self.root))
        app.entries = self.entries
        captured = {}

        def fake_choose(title, options, **kwargs):
            captured["options"] = list(options)
            return len(options) - 1  # Back

        original = tui.choose
        tui.choose = fake_choose
        try:
            app.batch_select()
        finally:
            tui.choose = original
        options = captured["options"]
        self.assertIn("Select by topic / query", options)
        self.assertIn("Build / refresh SLM summaries (optional)", options)
        # Back must remain the last option and be reachable by index.
        self.assertTrue(options[-1].startswith("Back ("))
        self.assertEqual(len(options), 9)


if __name__ == "__main__":
    unittest.main()
