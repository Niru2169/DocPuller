"""Tests for the TUI's state logic (no live terminal required).

The prompt_toolkit Application objects only wire keystrokes to these state
classes; testing the classes directly verifies navigation, toggling and
directory traversal deterministically.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from docpuller.models import FileEntry
from docpuller.tui import _Browser, _CheckPicker, _MenuPicker


class TUIStateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = self.temp.name
        for relative in ("a.md", "docs/b.txt", "docs/sub/c.md"):
            path = Path(self.root) / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(relative, encoding="utf-8")
        self.entries = [
            FileEntry(path=str(Path(self.root) / rel), root=self.root, size=1)
            for rel in ("a.md", "docs/b.txt", "docs/sub/c.md")
        ]

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_ask_text_escape_binding_cancels(self) -> None:
        import docpuller.tui as tui
        from prompt_toolkit.keys import Keys

        captured = {}
        original = tui.prompt

        def fake_prompt(message, **kwargs):
            captured.update(kwargs)
            return "ok"

        tui.prompt = fake_prompt
        try:
            tui.ask_text("X: ")
        finally:
            tui.prompt = original

        from types import SimpleNamespace

        escape_bindings = [b for b in captured["key_bindings"].bindings if Keys.Escape in b.keys]
        self.assertTrue(escape_bindings)
        self.assertTrue(escape_bindings[0].eager())

        app = SimpleNamespace(exit=lambda exception=None: setattr(app, "exception", exception))
        escape_bindings[0].handler(SimpleNamespace(app=app))
        self.assertIsInstance(app.exception, EOFError)

    def test_ask_text_only_uses_supported_prompt_kwargs(self) -> None:
        import inspect

        import docpuller.tui as tui

        supported = set(inspect.signature(tui.prompt).parameters)
        captured = {}
        original = tui.prompt

        def fake_prompt(message, **kwargs):
            captured.update(kwargs)
            return "ok"

        tui.prompt = fake_prompt
        try:
            self.assertEqual(tui.ask_text("X: ", default="d"), "ok")
        finally:
            tui.prompt = original
        self.assertTrue(set(captured).issubset(supported))

    def test_refresh_sets_cursor_and_invalidates(self) -> None:
        from types import SimpleNamespace

        from prompt_toolkit.layout.controls import FormattedTextControl

        from docpuller.tui import _refresh

        content = FormattedTextControl(text=lambda: [])
        app = SimpleNamespace(
            invalidate=lambda: None,
            layout=SimpleNamespace(current_window=SimpleNamespace(content=content)),
        )
        event = SimpleNamespace(app=app)
        picker = _MenuPicker("Title", ["one", "two", "three"], "hints")
        picker.index = 2
        _refresh(event, picker)
        self.assertEqual(content.cursor_position, picker.cursor_line)

    def test_menu_picker_cycles(self) -> None:
        picker = _MenuPicker("Title", ["one", "two", "three"], "hints")
        picker.move(-1)
        self.assertEqual(picker.index, 2)
        picker.move(1)
        self.assertEqual(picker.index, 0)
        self.assertTrue(isinstance(picker.render(), list))

    def test_check_picker_toggles(self) -> None:
        picker = _CheckPicker("Title", ["one", "two"], "hints", [0])
        self.assertEqual(picker.checked, {0})
        picker.toggle_current()
        self.assertEqual(picker.checked, set())
        picker.move(1)
        picker.toggle_current()
        self.assertEqual(picker.checked, {1})
        self.assertTrue(isinstance(picker.render(), list))

    def test_save_prompts_and_declines_overwrite_by_default(self) -> None:
        import docpuller.tui as tui

        existing = Path(self.root) / "existing.txt"
        existing.write_text("KEEP", encoding="utf-8")
        chosen = Path(self.root) / "chosen.txt"

        app = tui.TUIApp(output_path=str(chosen))
        app.entries = self.entries
        app.model.select_all(self.entries)

        responses = iter([str(existing), str(chosen)])
        decisions: list = []
        fake_path = lambda message, **kwargs: next(responses)

        def fake_choose(title, options, **kwargs):
            decisions.append((title, kwargs.get("default")))
            return 0  # "No - choose a different name"

        original_path, original_choose = tui.ask_path, tui.choose
        tui.ask_path, tui.choose = fake_path, fake_choose
        try:
            app.compile_output()
        finally:
            tui.ask_path, tui.choose = original_path, original_choose

        self.assertEqual(decisions[0][1], 0)
        self.assertEqual(existing.read_text(encoding="utf-8"), "KEEP")
        self.assertTrue(chosen.exists())
        self.assertEqual(app.output_path, str(chosen))

    def test_save_overwrites_only_after_explicit_yes(self) -> None:
        import docpuller.tui as tui

        existing = Path(self.root) / "existing.txt"
        existing.write_text("OLD", encoding="utf-8")

        app = tui.TUIApp(output_path=str(Path(self.root) / "unused.txt"))
        app.entries = self.entries
        app.model.select_all(self.entries)

        original_path, original_choose = tui.ask_path, tui.choose
        tui.ask_path = lambda message, **kwargs: str(existing)
        tui.choose = lambda title, options, **kwargs: 1  # "Yes - overwrite"
        try:
            app.compile_output()
        finally:
            tui.ask_path, tui.choose = original_path, original_choose

        self.assertNotEqual(existing.read_text(encoding="utf-8"), "OLD")
        self.assertEqual(app.output_path, str(existing))

    def test_browser_builds_directory_rows(self) -> None:
        browser = _Browser(self.root, self.entries, set())
        kinds = [row[0] for row in browser.rows]
        self.assertIn("dir", kinds)
        self.assertIn("file", kinds)
        self.assertNotIn("done", kinds)
        labels = [row[1] for row in browser.rows]
        self.assertTrue(any(label.startswith("a.md") for label in labels))
        self.assertIn("docs/", labels)
        self.assertNotIn("done", [row[0] for row in browser.rows])

    def test_browser_navigation_and_selection(self) -> None:
        browser = _Browser(self.root, self.entries, set())
        docs_index = next(i for i, row in enumerate(browser.rows) if row[1] == "docs/")
        browser.toggle_current()  # Space opens a folder
        self.assertEqual(browser.rel, "docs")
        labels = [row[1] for row in browser.rows]
        self.assertTrue(any(label.startswith("b.txt") for label in labels))
        self.assertIn("sub/", labels)
        self.assertIn("../ (parent)", labels)

        file_index = next(i for i, row in enumerate(browser.rows) if row[1].startswith("b.txt"))
        browser.index = file_index
        browser.toggle_current()  # Space toggles a file
        self.assertEqual(len(browser.selected), 1)
        browser.toggle_current()
        self.assertEqual(len(browser.selected), 0)

        up_index = next(i for i, row in enumerate(browser.rows) if row[0] == "up")
        browser.index = up_index
        browser.toggle_current()  # Space goes up
        self.assertEqual(browser.rel, "")

        # Re-enter docs, toggle b.txt, then accept with Enter.
        docs_index = next(i for i, row in enumerate(browser.rows) if row[1] == "docs/")
        browser.index = docs_index
        browser.toggle_current()
        file_index = next(i for i, row in enumerate(browser.rows) if row[1].startswith("b.txt"))
        browser.index = file_index
        browser.toggle_current()
        browser.accept()  # Enter accepts and commits
        self.assertEqual(browser.result, {str(Path(self.root) / "docs" / "b.txt")})

    def test_browser_caps_large_directories(self) -> None:
        many = Path(self.root) / "many"
        many.mkdir()
        entries = [
            FileEntry(path=str(many / f"f{i}.md"), root=self.root, size=1)
            for i in range(600)
        ]
        browser = _Browser(self.root, entries, set())
        browser.index = next(i for i, row in enumerate(browser.rows) if row[1] == "many/")
        browser.toggle_current()
        file_rows = [row for row in browser.rows if row[0] == "file"]
        note_rows = [row for row in browser.rows if row[0] == "note"]
        self.assertLessEqual(len(file_rows), _Browser.MAX_VISIBLE)
        self.assertTrue(note_rows)

    def test_browser_preserves_callers_selection(self) -> None:
        original = {"some/path.md"}
        browser = _Browser(self.root, self.entries, original)
        browser.selected.add("another/path.md")
        self.assertEqual(original, {"some/path.md"})


    def test_entry_edit_directories_relative_and_toggle(self) -> None:
        from docpuller.tui import _EntryEditor

        editor = _EntryEditor("Include dirs", [], "dir", self.root)
        # Add an absolute directory -> stored relative to root.
        self.assertTrue(editor._add(str(Path(self.root) / "docs")))
        self.assertEqual(editor.items, ["docs"])
        # Duplicate is rejected.
        self.assertFalse(editor._add(str(Path(self.root) / "docs")))
        # Path outside root is rejected.
        outside = Path(self.root).parent / "outside_dir"
        outside.mkdir(exist_ok=True)
        self.assertFalse(editor._add(str(outside)))
        # Toggling a folder adds it; toggling again removes it.
        editor.browse_dir = str(Path(self.root) / "docs")
        editor._rebuild_folders()
        editor.folder_index = next(
            i for i, (_kind, label, _path) in enumerate(editor.folders) if label == "sub/"
        )
        editor._toggle_folder()
        self.assertIn("docs/sub", editor.items)
        editor._toggle_folder()
        self.assertNotIn("docs/sub", editor.items)

    def test_entry_edit_regex_validation(self) -> None:
        from docpuller.tui import _EntryEditor

        editor = _EntryEditor("Regexes", [], "regex", self.root)
        self.assertTrue(editor._add(r"docs/.*\.md$"))
        self.assertEqual(editor.items, [r"docs/.*\.md$"])
        self.assertFalse(editor._add("("))  # invalid regex
        self.assertEqual(editor.items, [r"docs/.*\.md$"])

    def test_entry_edit_blank_add_rejected(self) -> None:
        from docpuller.tui import _EntryEditor

        editor = _EntryEditor("Include dirs", ["docs"], "dir", self.root)
        self.assertFalse(editor._add("   "))
        self.assertEqual(editor.items, ["docs"])

    def test_entry_edit_remove_selected(self) -> None:
        from docpuller.tui import _EntryEditor

        editor = _EntryEditor("Exclude dirs", ["docs", "temp"], "dir", self.root)
        editor.sel_index = 0
        editor._toggle_selected()
        self.assertEqual(editor.items, ["temp"])

    def test_ask_path_blank_cancels(self) -> None:
        from types import SimpleNamespace

        from docpuller.tui import _PathPrompt

        picker = _PathPrompt("", must_exist=True, must_be_dir=False, relative_to=None, start_dir=None)
        picker.buffer.text = "   "
        exited = {}

        def fake_exit(result=None):
            exited["result"] = result

        picker.accept(SimpleNamespace(app=SimpleNamespace(exit=fake_exit)))
        self.assertIsNone(exited.get("result"))


if __name__ == "__main__":
    unittest.main()
