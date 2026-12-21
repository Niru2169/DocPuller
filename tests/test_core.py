"""Unit tests for the headless core (no TUI / prompt_toolkit required).

Run with:  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from docpuller import (
    Compiler,
    FilePreviewer,
    FileScanner,
    ScanConfig,
    SelectionModel,
    TextReader,
)


class CoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "docs").mkdir()
        (self.root / "docs" / "nested").mkdir()
        (self.root / "temp").mkdir()
        self.write("docs/a.md", "Hello from a\n")
        self.write("docs/nested/b.txt", "Second file\n")
        self.write("temp/skip.md", "Should be skipped\n")
        self.write("root.txt", "Root level\n")
        self.write("ignored.py", "print('not included')\n")

    def tearDown(self) -> None:
        self.temp.cleanup()

    def write(self, relative: str, content: str) -> Path:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    # -- scanning & filtering ---------------------------------------------
    def test_scan_collects_md_txt_recursively(self) -> None:
        config = ScanConfig(root=str(self.root))
        result = FileScanner(config).collect()
        names = sorted(e.name for e in result.entries)
        self.assertEqual(names, ["a.md", "b.txt", "root.txt", "skip.md"])
        self.assertFalse(result.truncated)
        self.assertGreater(result.stats.files_examined, 0)

    def test_directory_exclusion_prunes_tree(self) -> None:
        config = ScanConfig(root=str(self.root), exclude_dirs=["temp"])
        result = FileScanner(config).collect()
        names = [e.name for e in result.entries]
        self.assertNotIn("skip.md", names)
        self.assertIn("a.md", names)

    def test_regex_include_and_extension_filters(self) -> None:
        config = ScanConfig(
            root=str(self.root),
            include_patterns=[r"docs/.*\.md$"],
            extensions={".md"},
        )
        result = FileScanner(config).collect()
        self.assertEqual([e.name for e in result.entries], ["a.md"])

    def test_entry_cap_truncates(self) -> None:
        config = ScanConfig(root=str(self.root), max_entries=2)
        result = FileScanner(config).collect()
        self.assertEqual(len(result.entries), 2)
        self.assertTrue(result.truncated)

    def test_relative_paths_use_forward_slashes(self) -> None:
        config = ScanConfig(root=str(self.root))
        result = FileScanner(config).collect()
        nested = next(e for e in result.entries if e.name == "b.txt")
        self.assertEqual(nested.rel_path, "docs/nested/b.txt")
        self.assertEqual(nested.parent_rel, "docs/nested")

    # -- selection --------------------------------------------------------
    def test_batch_selection_operations(self) -> None:
        entries = FileScanner(ScanConfig(root=str(self.root))).collect().entries
        model = SelectionModel()
        model.select_all(entries)
        self.assertEqual(len(model), len(entries))
        model.clear()
        self.assertEqual(len(model), 0)
        self.assertEqual(model.select_by_extension(entries, "md"), 2)
        self.assertEqual(len(model), 2)
        model.invert(entries)
        self.assertEqual(len(model), len(entries) - 2)
        self.assertEqual(model.select_by_pattern(entries, r"nested/"), 1)
        self.assertEqual(model.deselect_by_pattern(entries, r"nested/"), 1)
        model.prune([])
        self.assertEqual(len(model), 0)

    # -- compilation ------------------------------------------------------
    def test_compiler_output_format(self) -> None:
        config = ScanConfig(root=str(self.root))
        entries = FileScanner(config).collect().entries
        output = self.root / "compiled_output.txt"
        result = Compiler().compile(entries, str(output))
        self.assertEqual(result.files_written, len(entries))
        self.assertEqual(result.errors, [])

        text = output.read_text(encoding="utf-8")
        lines = text.splitlines()
        for entry in entries:
            heading = Compiler._heading_for(entry, os.getcwd())
            index = lines.index(f"[{heading}]")
            self.assertEqual(set(lines[index + 1]), {"="})
            self.assertTrue(len(lines[index + 1]) >= 10)
        self.assertIn("Hello from a", text)
        self.assertIn("Second file", text)

    def test_default_output_name_has_timestamp(self) -> None:
        from datetime import datetime

        from docpuller.utils import TIMESTAMP_PATTERN, default_output_name

        self.assertEqual(
            default_output_name(when=datetime(2026, 12, 21, 15, 30, 12)),
            "compiled_output_20261221_153012.txt",
        )
        self.assertTrue(TIMESTAMP_PATTERN.match("20261221_153012"))

    def test_cli_refuses_to_overwrite_without_force(self) -> None:
        import argparse

        import main

        out_dir = self.root / "out"
        out_dir.mkdir()
        output = out_dir / "cli.txt"
        output.write_text("OLD", encoding="utf-8")
        namespace = argparse.Namespace(
            root=str(self.root),
            output=str(output),
            extensions=[".md", ".txt"],
            include_pattern=[],
            exclude_pattern=[],
            include_dir=[],
            exclude_dir=["out"],
            compile_all=True,
            force=False,
            query=None,
            top_k=20,
            semantic_backend="lexical",
            embed_model="BAAI/bge-small-en-v1.5",
            embed_url=None,
            llm_url=None,
            llm_model=None,
            expand_imports=False,
            expand_query=False,
            rerank=False,
            summarize=False,
        )
        self.assertEqual(main.run_cli(namespace), 2)
        self.assertEqual(output.read_text(encoding="utf-8"), "OLD")

        namespace.force = True
        self.assertEqual(main.run_cli(namespace), 0)
        self.assertNotEqual(output.read_text(encoding="utf-8"), "OLD")

    def test_cli_query_lexical_selects_ranked_matches(self) -> None:
        import argparse
        import contextlib
        import io

        import main

        output = self.root / "query_out.txt"
        namespace = argparse.Namespace(
            root=str(self.root),
            output=str(output),
            extensions=[".md", ".txt"],
            include_pattern=[],
            exclude_pattern=[],
            include_dir=[],
            exclude_dir=[],
            compile_all=True,
            force=True,
            query="Hello markdown",
            top_k=20,
            semantic_backend="lexical",
            embed_model="BAAI/bge-small-en-v1.5",
            embed_url=None,
            llm_url=None,
            llm_model=None,
            expand_imports=False,
            expand_query=False,
            rerank=False,
            summarize=False,
        )
        buffer = io.StringIO()
        original_cwd = os.getcwd()
        os.chdir(str(self.root))  # make compiled headings relative to the root
        try:
            with contextlib.redirect_stdout(buffer):
                code = main.run_cli(namespace)
        finally:
            os.chdir(original_cwd)
        self.assertEqual(code, 0)
        text = output.read_text(encoding="utf-8")
        self.assertIn("[docs/a.md]", text)
        self.assertIn("estimated tokens", buffer.getvalue())
        # Only matching files should be compiled, not ignored.py.
        self.assertNotIn("[ignored.py]", text)

    def test_compiler_heading_is_relative_path(self) -> None:
        # An explicit base dir makes the expectation deterministic: headings
        # must contain subdirectories, not just the basename.
        compiler = Compiler(base_dir=str(self.root))
        output = self.root / "relative.txt"
        entries = FileScanner(ScanConfig(root=str(self.root))).collect().entries
        compiler.compile(entries, str(output))
        text = output.read_text(encoding="utf-8")
        self.assertIn("[docs/a.md]", text)
        self.assertIn("[docs/nested/b.txt]", text)
        self.assertIn("[root.txt]", text)
        self.assertNotIn("[b.txt]", text)

    def test_compiler_preserves_original_line_endings(self) -> None:
        # Write bytes directly: text-mode writing on Windows would itself
        # translate "\n" into "\r\n" and double the carriage returns.
        source = self.root / "crlf.md"
        source.write_bytes(b"line1\r\nline2\r\n")
        output = self.root / "out.txt"
        from docpuller.models import FileEntry

        entry = FileEntry(path=str(source), root=str(self.root), size=source.stat().st_size)
        Compiler().compile([entry], str(output))
        data = output.read_bytes()
        self.assertIn(b"line1\r\nline2\r\n", data)

    # -- encoding ---------------------------------------------------------
    def test_cp1252_fallback_and_utf8_output(self) -> None:
        legacy = self.root / "legacy.txt"
        legacy.write_bytes(b"caf\xe9 au lait\n")  # cp1252 for "café"
        reader = TextReader()
        self.assertEqual(reader.resolve_encoding(str(legacy)), "cp1252")
        output = self.root / "encoded.txt"
        from docpuller.models import FileEntry

        entry = FileEntry(path=str(legacy), root=str(self.root), size=legacy.stat().st_size)
        Compiler(reader).compile([entry], str(output))
        self.assertIn("café au lait", output.read_text(encoding="utf-8"))

    def test_utf8_bom_is_stripped(self) -> None:
        bom_file = self.root / "bom.md"
        bom_file.write_bytes(b"\xef\xbb\xbf" + "hello bom".encode("utf-8"))
        reader = TextReader()
        self.assertEqual(reader.resolve_encoding(str(bom_file)), "utf-8-sig")
        decoded = "".join(reader.iter_decoded_chunks(str(bom_file)))
        self.assertEqual(decoded, "hello bom")
        self.assertFalse(decoded.startswith("\ufeff"))

    def test_latin1_last_resort_never_fails(self) -> None:
        # 0x81 is invalid UTF-8 and undefined in cp1252, so latin-1 wins.
        binary = self.root / "odd.txt"
        binary.write_bytes(b"\x81 raw bytes")
        decoded = "".join(TextReader().iter_decoded_chunks(str(binary)))
        self.assertIn("raw bytes", decoded)

    # -- preview ----------------------------------------------------------
    def test_preview_limits_and_truncation_flag(self) -> None:
        huge = self.write("huge.txt", "x" * 10000)
        preview = FilePreviewer(max_chars=50, max_lines=5).preview(str(huge))
        self.assertTrue(preview.truncated)
        self.assertLessEqual(len(preview.text), 50)
        self.assertLessEqual(preview.lines_shown, 5)


if __name__ == "__main__":
    unittest.main()
