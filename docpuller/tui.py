"""Interactive Text User Interface.

Rendering of headings, tables and panels is done with `rich`; the keyboard
driven menus, check-lists and directory browser are built with
`prompt_toolkit`.  This combination works on Windows, macOS and Linux without
requiring the (often unavailable) ``_curses`` extension.

Design notes:
    * Every picker returns ``None`` when cancelled, so no action is ever
      committed accidentally.
    * The directory browser never mutates the caller's selection set; it
      returns a brand-new set that the application adopts on success.
    * All menus are cyclic (``up`` from the first item wraps to the last).
"""

from __future__ import annotations

import os
import re
from typing import List, Optional, Sequence, Set, Tuple

from prompt_toolkit import Application, prompt
from prompt_toolkit.application.current import get_app
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.filters import Condition
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import Layout
from prompt_toolkit.layout.containers import HSplit, Window
from prompt_toolkit.layout.controls import BufferControl, FormattedTextControl
from prompt_toolkit.styles import Style
from prompt_toolkit.validation import ValidationError, Validator
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from .compiler import Compiler
from .models import FileEntry, ScanConfig, SelectionModel
from .preview import FilePreviewer, Preview
from .scanner import FileScanner
from .textio import TextReader, human_size
from .utils import default_output_name

__all__ = ["TUIApp", "choose", "checklist", "browse", "ask_path"]

STYLE = Style(
    [
        ("title", "bold fg:cyan"),
        ("selected", "bold fg:black bg:#ffcc66"),
        ("hint", "italic fg:#888888"),
        ("dir", "bold fg:blue"),
        ("file", ""),
        ("checked", "bold fg:green"),
        ("warn", "bold fg:yellow"),
        ("ok", "bold fg:green"),
        ("err", "bold fg:red"),
    ]
)

DEFAULT_HINT = "↑/↓ move  •  Enter select  •  Esc cancel  •  Ctrl-C quit"

# prompt_toolkit waits this long after a bare Esc to decide whether it is the
# Esc key or the start of an arrow-key sequence.  The 0.5s default makes Esc
# feel sluggish, so use a short timeout; arrow bytes arrive together and still
# parse correctly.
ESCAPE_TIMEOUT = 0.05


def _shorten_timeouts() -> None:
    """Make Esc and single-key shortcuts feel immediate."""
    app = get_app()
    app.ttimeoutlen = ESCAPE_TIMEOUT
    app.timeoutlen = ESCAPE_TIMEOUT


def _install_quit_binding(bindings: KeyBindings) -> None:
    """Ctrl-C always quits the whole program, never just a local picker."""
    @bindings.add("c-c", eager=True)
    def _quit(event) -> None:
        event.app.exit(exception=KeyboardInterrupt())


# ---------------------------------------------------------------------------
# Validators
# ---------------------------------------------------------------------------
class RegexValidator(Validator):
    """Accept blank input or a compilable regular expression."""

    def __init__(self, required: bool = False) -> None:
        self.required = required
        super().__init__()

    def validate(self, document) -> None:
        text = document.text
        if not text.strip():
            if self.required:
                raise ValidationError(message="A regex is required.", cursor_position=len(text))
            return
        try:
            re.compile(text)
        except re.error as exc:
            raise ValidationError(message=f"Invalid regex: {exc}", cursor_position=len(text))


def ask_text(
    message: str,
    default: str = "",
    validator: Optional[Validator] = None,
) -> str:
    """Prompt for a single line of text with optional validation.

    ``Esc`` cancels the prompt by raising :class:`EOFError`; arrow keys are
    unaffected because prompt_toolkit consumes their full escape sequences as
    single keypresses before this binding can fire.
    """
    bindings = KeyBindings()

    @bindings.add("escape", eager=True)
    def _cancel(event) -> None:
        # Raising directly here would blow up inside prompt_toolkit's event
        # loop.  exit(exception=...) lets the loop shut down cleanly first,
        # then re-raises EOFError to the caller.
        event.app.exit(exception=EOFError())

    _install_quit_binding(bindings)

    return prompt(
        message,
        default=default,
        validator=validator,
        validate_while_typing=False,
        key_bindings=bindings,
        pre_run=_shorten_timeouts,
    ).strip()


# ---------------------------------------------------------------------------
# Generic pickers
# ---------------------------------------------------------------------------
class _MenuPicker:
    def __init__(self, title: str, options: Sequence[str], hints: str, default: int = 0) -> None:
        self.title = title
        self.options = list(options)
        self.hints = hints
        self.index = default if self.options else 0
        self.result: Optional[int] = None

    @property
    def cursor_line(self) -> int:
        """Rendered line of the active option (title + blank line precede it)."""
        return self.index + 2

    def move(self, delta: int) -> None:
        if self.options:
            self.index = (self.index + delta) % len(self.options)

    def render(self):
        fragments = [("class:title", self.title + "\n"), ("", "\n")]
        for index, option in enumerate(self.options):
            if index == self.index:
                fragments.append(("class:selected", f"  > {option}\n"))
            else:
                fragments.append(("", f"    {option}\n"))
        fragments.append(("", "\n"))
        fragments.append(("class:hint", self.hints))
        return fragments


def _run_picker(picker, key_bindings: KeyBindings):
    control = FormattedTextControl(text=picker.render, focusable=True)
    application = Application(
        layout=Layout(Window(content=control)),
        key_bindings=key_bindings,
        full_screen=False,
        erase_when_done=True,
        style=STYLE,
        mouse_support=False,
    )
    application.ttimeoutlen = ESCAPE_TIMEOUT
    application.timeoutlen = ESCAPE_TIMEOUT
    application.run()
    return picker.result


def _refresh(event, picker) -> None:
    """Redraw and keep the active row scrolled into view."""
    try:
        event.app.layout.current_window.content.cursor_position = picker.cursor_line
    except (AttributeError, TypeError):
        pass
    event.app.invalidate()


def choose(
    title: str,
    options: Sequence[str],
    hints: str = DEFAULT_HINT,
    default: int = 0,
) -> Optional[int]:
    """Show a single-choice menu; return the chosen index or ``None``."""
    if not options:
        return None
    picker = _MenuPicker(title, options, hints, default)
    bindings = KeyBindings()

    @bindings.add("up")
    def _up(event) -> None:
        picker.move(-1)
        _refresh(event, picker)

    @bindings.add("down")
    def _down(event) -> None:
        picker.move(1)
        _refresh(event, picker)

    @bindings.add("enter")
    def _enter(event) -> None:
        picker.result = picker.index
        event.app.exit()

    @bindings.add("escape", eager=True)
    def _cancel(event) -> None:
        event.app.exit()

    _install_quit_binding(bindings)

    return _run_picker(picker, bindings)


class _CheckPicker(_MenuPicker):
    def __init__(self, title, options, hints, initially_checked: Sequence[int]) -> None:
        super().__init__(title, options, hints)
        self.checked: Set[int] = set(initially_checked)
        self.result: Optional[Set[int]] = None

    def toggle_current(self) -> None:
        if self.index in self.checked:
            self.checked.discard(self.index)
        else:
            self.checked.add(self.index)

    def render(self):
        fragments = [("class:title", self.title + "\n"), ("", "\n")]
        for index, option in enumerate(self.options):
            mark = "[x]" if index in self.checked else "[ ]"
            label = f"  > {mark} {option}\n" if index == self.index else f"    {mark} {option}\n"
            style = "class:selected" if index == self.index else ("class:checked" if index in self.checked else "")
            fragments.append((style, label))
        fragments.append(("", "\n"))
        fragments.append(("class:hint", self.hints))
        return fragments


def checklist(
    title: str,
    options: Sequence[str],
    initially_checked: Sequence[int] = (),
    hints: str = "↑/↓ move  •  Space toggle  •  Enter apply  •  Esc cancel  •  Ctrl-C quit",
) -> Optional[Set[int]]:
    """Show a multi-select list; return checked indices or ``None``."""
    picker = _CheckPicker(title, options, hints, initially_checked)
    bindings = KeyBindings()

    @bindings.add("up")
    def _up(event) -> None:
        picker.move(-1)
        _refresh(event, picker)

    @bindings.add("down")
    def _down(event) -> None:
        picker.move(1)
        _refresh(event, picker)

    @bindings.add("space")
    def _space(event) -> None:
        picker.toggle_current()
        _refresh(event, picker)

    @bindings.add("a")
    def _all(event) -> None:
        picker.checked = set(range(len(picker.options)))
        _refresh(event, picker)

    @bindings.add("n")
    def _none(event) -> None:
        picker.checked.clear()
        _refresh(event, picker)

    @bindings.add("enter")
    def _enter(event) -> None:
        picker.result = set(picker.checked)
        event.app.exit()

    @bindings.add("escape", eager=True)
    def _cancel(event) -> None:
        event.app.exit()

    _install_quit_binding(bindings)

    return _run_picker(picker, bindings)


# ---------------------------------------------------------------------------
# Directory browser
# ---------------------------------------------------------------------------
class _Browser:
    """Stateful directory browser backed by a flat list of file entries."""

    MAX_VISIBLE = 500  # keep the rendered list responsive in huge directories

    def __init__(self, root: str, entries: Sequence[FileEntry], selected: Set[str]) -> None:
        self.root = root
        self.entries = list(entries)
        self.selected = set(selected)
        self.rel = ""
        self.index = 0
        self.result: Optional[Set[str]] = None
        self.rows: List[Tuple[str, str, Optional[str]]] = []
        self._rebuild()

    def _rebuild(self) -> None:
        rows: List[Tuple[str, str, Optional[str]]] = []
        if self.rel:
            rows.append(("up", "../ (parent)", None))

        prefix = self.rel + "/" if self.rel else ""
        directories: Set[str] = set()
        files: List[FileEntry] = []
        for entry in self.entries:
            rel_path = entry.rel_path
            if prefix and not rel_path.startswith(prefix):
                continue
            rest = rel_path[len(prefix) :] if prefix else rel_path
            if "/" in rest:
                directories.add(rest.split("/", 1)[0])
            else:
                files.append(entry)

        sorted_dirs = sorted(directories, key=str.lower)
        for directory in sorted_dirs[: self.MAX_VISIBLE]:
            rows.append(("dir", directory + "/", prefix + directory))
        if len(sorted_dirs) > self.MAX_VISIBLE:
            rows.append(("note", f"… and {len(sorted_dirs) - self.MAX_VISIBLE} more directories", None))

        sorted_files = sorted(files, key=lambda e: e.name.lower())
        for entry in sorted_files[: self.MAX_VISIBLE]:
            rows.append(("file", f"{entry.name}  ({human_size(entry.size)})", entry.path))
        if len(sorted_files) > self.MAX_VISIBLE:
            rows.append(
                ("note", f"… and {len(sorted_files) - self.MAX_VISIBLE} more files (use batch selection)", None)
            )
        rows.append(("done", "-- Done / apply selection --", None))

        self.rows = rows
        self.index = 0 if rows else 0

    @property
    def cursor_line(self) -> int:
        """Rendered line of the active row (title + blank line precede it)."""
        return self.index + 2

    def move(self, delta: int) -> None:
        if self.rows:
            self.index = (self.index + delta) % len(self.rows)

    def activate(self) -> None:
        """Handle Enter on the current row."""
        if not self.rows:
            return
        kind, _label, value = self.rows[self.index]
        if kind == "file" and value:
            if value in self.selected:
                self.selected.discard(value)
            else:
                self.selected.add(value)
        elif kind == "dir" and value:
            self.rel = value
            self._rebuild()
        elif kind == "up":
            self.rel = self.rel.rsplit("/", 1)[0] if "/" in self.rel else ""
            self._rebuild()
        elif kind == "done":
            self.result = set(self.selected)

    def toggle_current(self) -> None:
        """Handle Space on the current row (files are toggled)."""
        if not self.rows:
            return
        kind, _label, value = self.rows[self.index]
        if kind == "file" and value:
            if value in self.selected:
                self.selected.discard(value)
            else:
                self.selected.add(value)

    def render(self):
        location = os.path.join(self.root, self.rel) if self.rel else self.root
        fragments = [("class:title", f"Browse: {location}\n"), ("", "\n")]
        for index, (kind, label, value) in enumerate(self.rows):
            if kind == "file":
                mark = "[x]" if value in self.selected else "[ ]"
                kind_style = "class:checked" if value in self.selected else "class:file"
            elif kind == "dir":
                mark, kind_style = "[+]", "class:dir"
            elif kind == "up":
                mark, kind_style = "[<]", "class:dir"
            elif kind == "note":
                mark, kind_style = "[…]", "class:hint"
            else:
                mark, kind_style = "[ ]", "class:warn"
            pointer = "  > " if index == self.index else "    "
            style = f"class:selected {kind_style}" if index == self.index else kind_style
            fragments.append((style, pointer + mark + " " + label + "\n"))
        fragments.append(("", "\n"))
        fragments.append(
            (
                "class:hint",
                "↑/↓ move  •  Space/Enter toggle file  •  Enter opens folder  •  Enter on Done applies  •  Esc cancel  •  Ctrl-C quit",
            )
        )
        return fragments


def browse(root: str, entries: Sequence[FileEntry], selected: Set[str]) -> Optional[Set[str]]:
    """Interactive directory browser; return a new selection set or ``None``."""
    browser = _Browser(root, entries, selected)
    bindings = KeyBindings()

    @bindings.add("up")
    def _up(event) -> None:
        browser.move(-1)
        _refresh(event, browser)

    @bindings.add("down")
    def _down(event) -> None:
        browser.move(1)
        _refresh(event, browser)

    @bindings.add("space")
    def _space(event) -> None:
        browser.toggle_current()
        _refresh(event, browser)

    @bindings.add("enter")
    def _enter(event) -> None:
        browser.activate()
        if browser.result is not None:
            event.app.exit()
        else:
            _refresh(event, browser)

    @bindings.add("escape", eager=True)
    def _cancel(event) -> None:
        # Esc is cancel everywhere: leave result None so nothing is applied.
        event.app.exit()

    _install_quit_binding(bindings)

    return _run_picker(browser, bindings)


# ---------------------------------------------------------------------------
# Path prompt (textbox + filesystem browser)
# ---------------------------------------------------------------------------
class _PathPrompt:
    """State for a combined path textbox and filesystem browser.

    The textbox is focused from the start, so typing a path works immediately.
    ``Ctrl-B`` moves focus to the browser for mouse-free navigation; choosing a
    file copies its path back into the textbox, while ``[ Use this folder ]``
    accepts the directory currently being browsed.
    """

    MAX_VISIBLE = 500

    def __init__(
        self,
        default: str,
        must_exist: bool,
        must_be_dir: bool,
        relative_to: Optional[str],
        start_dir: Optional[str],
    ) -> None:
        self.must_exist = must_exist
        self.must_be_dir = must_be_dir
        self.relative_to = os.path.abspath(relative_to) if relative_to else None

        seed = os.path.expanduser(default or "")
        if seed:
            browse_from = seed if os.path.isdir(seed) else os.path.dirname(seed)
        else:
            browse_from = start_dir or os.getcwd()
        self.current_dir = os.path.abspath(browse_from)
        if not os.path.isdir(self.current_dir):
            self.current_dir = os.getcwd()

        self.buffer = Buffer()
        self.buffer.text = default or ""
        self.buffer.cursor_position = len(self.buffer.text)

        self.in_list = False
        self.error = ""
        self.result: Optional[str] = None
        self.rows: List[Tuple[str, str, Optional[str]]] = []
        self.index = 0
        self.text_window: Optional[Window] = None
        self.list_window: Optional[Window] = None
        self._rebuild()

    def _rebuild(self) -> None:
        rows: List[Tuple[str, str, Optional[str]]] = [
            ("select", "[ Use this folder ]", self.current_dir)
        ]
        parent = os.path.dirname(self.current_dir)
        if parent != self.current_dir:
            rows.append(("up", "../ (parent)", parent))

        directories: List[Tuple[str, str]] = []
        files: List[Tuple[str, str]] = []
        try:
            with os.scandir(self.current_dir) as iterator:
                for entry in iterator:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            directories.append((entry.name, entry.path))
                        else:
                            files.append((entry.name, entry.path))
                    except OSError:
                        continue
        except OSError as exc:
            self.error = f"Cannot read {self.current_dir}: {exc}"

        sorted_dirs = sorted(directories, key=lambda item: item[0].lower())
        for name, path in sorted_dirs[: self.MAX_VISIBLE]:
            rows.append(("dir", name + "/", path))
        if len(sorted_dirs) > self.MAX_VISIBLE:
            rows.append(("note", f"… and {len(sorted_dirs) - self.MAX_VISIBLE} more folders", None))

        sorted_files = sorted(files, key=lambda item: item[0].lower())
        for name, path in sorted_files[: self.MAX_VISIBLE]:
            rows.append(("file", name, path))
        if len(sorted_files) > self.MAX_VISIBLE:
            rows.append(("note", f"… and {len(sorted_files) - self.MAX_VISIBLE} more files", None))

        self.rows = rows
        self.index = 0

    def render_list(self):
        fragments = []
        for index, (kind, label, _value) in enumerate(self.rows):
            if kind == "file":
                mark, style = "[ ]", "class:file"
            elif kind == "dir":
                mark, style = "[+]", "class:dir"
            elif kind == "up":
                mark, style = "[<]", "class:dir"
            elif kind == "select":
                mark, style = "[✓]", "class:ok"
            else:
                mark, style = "[…]", "class:hint"
            active = self.in_list and index == self.index
            pointer = "  > " if active else "    "
            fragments.append(((f"class:selected {style}" if active else style), pointer + mark + " " + label + "\n"))
        return fragments

    def move(self, delta: int) -> None:
        if self.rows:
            self.index = (self.index + delta) % len(self.rows)

    def _resolve(self, text: str) -> Optional[str]:
        text = text.strip()
        if not text:
            self.error = "Enter a path."
            return None
        path = os.path.abspath(os.path.expanduser(text))
        if self.must_exist and not os.path.exists(path):
            self.error = "Path does not exist."
            return None
        if self.must_be_dir and not os.path.isdir(path):
            self.error = "Not a directory."
            return None
        if self.relative_to:
            path = os.path.relpath(path, self.relative_to).replace(os.sep, "/")
        self.error = ""
        return path

    def _finish(self, event, text: str) -> None:
        result = self._resolve(text)
        if result is None:
            event.app.invalidate()
            return
        self.result = result
        event.app.exit(result=result)

    def accept(self, event) -> None:
        self._finish(event, self.buffer.text)

    def activate(self, event) -> None:
        if not self.rows:
            return
        kind, _label, value = self.rows[self.index]
        if kind in ("dir", "up") and value:
            self.current_dir = value
            self.error = ""
            self._rebuild()
        elif kind == "select" and value:
            self._finish(event, value)
        elif kind == "file" and value:
            self.buffer.text = value
            self.buffer.cursor_position = len(value)
            self.error = ""
            self.in_list = False
            if self.text_window is not None:
                event.app.layout.focus(self.text_window)
        event.app.invalidate()

    def toggle_focus(self, event) -> None:
        self.in_list = not self.in_list
        self.error = ""
        target = self.list_window if self.in_list else self.text_window
        if target is not None:
            event.app.layout.focus(target)
        event.app.invalidate()


def ask_path(
    message: str,
    default: str = "",
    *,
    must_exist: bool = True,
    must_be_dir: bool = False,
    relative_to: Optional[str] = None,
    start_dir: Optional[str] = None,
) -> Optional[str]:
    """Ask for a path using a focused textbox plus browsable file tree.

    ``Ctrl-B`` switches focus to the browser, ``Enter`` accepts the typed path,
    ``Esc`` cancels (returns ``None``) and ``Ctrl-C`` quits the program.
    """
    picker = _PathPrompt(default, must_exist, must_be_dir, relative_to, start_dir)

    text_control = BufferControl(buffer=picker.buffer, focusable=True)
    picker.text_window = Window(content=text_control, height=1, wrap_lines=False)
    picker.list_window = Window(content=FormattedTextControl(text=picker.render_list, focusable=True))

    def hint():
        if picker.error:
            return [("class:err", picker.error)]
        return [
            (
                "class:hint",
                "Type a path here  •  Ctrl-B browse  •  Enter accept  •  Esc cancel  •  Ctrl-C quit",
            )
        ]

    root = HSplit(
        [
            Window(height=1, content=FormattedTextControl(text=lambda: [("class:title", message)])),
            picker.text_window,
            picker.list_window,
            Window(height=1, content=FormattedTextControl(text=hint)),
        ]
    )

    bindings = KeyBindings()
    in_list = Condition(lambda: picker.in_list)

    @bindings.add("enter", eager=True)
    def _enter(event) -> None:
        if picker.in_list:
            picker.activate(event)
        else:
            picker.accept(event)
        event.app.invalidate()

    @bindings.add("up", filter=in_list)
    def _up(event) -> None:
        picker.move(-1)
        event.app.invalidate()

    @bindings.add("down", filter=in_list)
    def _down(event) -> None:
        picker.move(1)
        event.app.invalidate()

    @bindings.add("c-b", eager=True)
    def _browse(event) -> None:
        picker.toggle_focus(event)

    @bindings.add("escape", eager=True)
    def _cancel(event) -> None:
        event.app.exit()

    _install_quit_binding(bindings)

    application = Application(
        layout=Layout(root, focused_element=picker.text_window),
        key_bindings=bindings,
        full_screen=False,
        erase_when_done=True,
        style=STYLE,
        mouse_support=False,
    )
    application.ttimeoutlen = ESCAPE_TIMEOUT
    application.timeoutlen = ESCAPE_TIMEOUT
    application.run()
    return picker.result


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------
class TUIApp:
    """Top-level application object coordinating scanning, selection and output."""

    def __init__(self, start_root: Optional[str] = None, output_path: Optional[str] = None) -> None:
        self.console = Console()
        self.config = ScanConfig(root=start_root or os.getcwd())
        self.output_path = output_path or default_output_name()
        # True while the user has not chosen a custom output path.  A fresh
        # timestamp is generated for each subsequent save in that case.
        self._auto_output_path = output_path is None
        self.entries: List[FileEntry] = []
        self.stats = None
        self.truncated = False
        self.model = SelectionModel()
        self.reader = TextReader()
        self.previewer = FilePreviewer(self.reader)
        self.compiler = Compiler(self.reader)

    # -- display helpers ---------------------------------------------------
    def banner(self) -> None:
        self.console.print(
            Panel.fit(
                "[bold cyan]DocPuller[/bold cyan]\n"
                "[dim]Consolidate Markdown & text files into one document[/dim]",
                border_style="cyan",
            )
        )

    def show_summary(self) -> None:
        table = Table(title="Current state", show_header=False, expand=False)
        table.add_column("Field", style="bold")
        table.add_column("Value")
        table.add_row("Root", escape(self.config.root))
        table.add_row("Extensions", escape(", ".join(sorted(self.config.normalized_extensions())) or "(none)"))
        table.add_row("Include regexes", str(len(self.config.include_patterns)))
        table.add_row("Exclude regexes", str(len(self.config.exclude_patterns)))
        table.add_row("Include dirs", str(len(self.config.include_dirs)))
        table.add_row("Exclude dirs", str(len(self.config.exclude_dirs)))
        table.add_row("Candidates", str(len(self.entries)) + (" (truncated)" if self.truncated else ""))
        table.add_row("Selected", str(len(self.model)))
        table.add_row("Output", escape(self.output_path))
        table.add_row("Heading base", escape(os.getcwd()))
        if self.stats:
            table.add_row("Directories visited", str(self.stats.directories_visited))
            table.add_row("Files examined", str(self.stats.files_examined))
            table.add_row("Scan issues", str(len(self.stats.errors)))
        self.console.print(table)

    # -- scanning ----------------------------------------------------------
    def rescan(self) -> None:
        scanner = FileScanner(self.config)
        result = scanner.collect()
        self.entries = result.entries
        self.stats = result.stats
        self.truncated = result.truncated
        self.model.prune(entry.path for entry in self.entries)
        if result.truncated:
            self.console.print(
                f"[yellow]Stopped at {self.config.max_entries:,} candidates "
                f"(tree is larger). Narrow the filters to see more.[/yellow]"
            )
        if result.stats.errors:
            self.console.print(f"[yellow]{len(result.stats.errors)} scan issue(s) skipped.[/yellow]")
        self.console.print(
            f"[green]Scan complete:[/green] {len(self.entries):,} candidate(s), "
            f"{self.stats.directories_visited:,} directories visited."
        )

    # -- filter editing ----------------------------------------------------
    def _edit_list(
        self,
        title: str,
        current: List[str],
        validator: Optional[Validator] = None,
        path_mode: bool = False,
    ) -> List[str]:
        self.console.print(f"[bold]{title}[/bold] — current entries: {len(current)}")
        for item in current:
            self.console.print(f"  • {item}")
        if current:
            replace = choose("Replace the current list?", ["Keep and append", "Replace from scratch"])
            result: List[str] = [] if replace == 1 else list(current)
        else:
            result = []
        while True:
            if path_mode:
                value = ask_path("Add an entry (blank to finish): ", default="", must_exist=False, must_be_dir=True)
                if value is None:
                    break
            else:
                value = ask_text("Add an entry (blank to finish): ", validator=validator)
                if not value:
                    break
            result.append(value)
        return result

    def configure_filters(self) -> None:
        while True:
            choice = choose(
                "Configure filters",
                [
                    "Extensions: " + (", ".join(sorted(self.config.normalized_extensions())) or "(none)"),
                    f"Include path regexes ({len(self.config.include_patterns)}) — edit",
                    f"Exclude path regexes ({len(self.config.exclude_patterns)}) — edit",
                    f"Include directories ({len(self.config.include_dirs)}) — edit",
                    f"Exclude directories ({len(self.config.exclude_dirs)}) — edit",
                    "Case-sensitive regex: " + ("ON" if self.config.case_sensitive_regex else "OFF"),
                    "Reset filters to defaults",
                    "Back (rescan with new filters)",
                ],
            )
            if choice is None or choice == 7:
                break
            if choice == 0:
                current = ", ".join(sorted(self.config.normalized_extensions()))
                value = ask_text("Extensions (comma separated): ", default=current)
                self.config.extensions = {
                    part for part in re.split(r"[,\s]+", value) if part.strip()
                }
            elif choice == 1:
                self.config.include_patterns = self._edit_list(
                    "Include path regexes", list(self.config.include_patterns), RegexValidator()
                )
            elif choice == 2:
                self.config.exclude_patterns = self._edit_list(
                    "Exclude path regexes", list(self.config.exclude_patterns), RegexValidator()
                )
            elif choice == 3:
                self.config.include_dirs = self._edit_list(
                    "Include directories (relative to root)", list(self.config.include_dirs), path_mode=True
                )
            elif choice == 4:
                self.config.exclude_dirs = self._edit_list(
                    "Exclude directories (relative to root)", list(self.config.exclude_dirs), path_mode=True
                )
            elif choice == 5:
                self.config.case_sensitive_regex = not self.config.case_sensitive_regex
            elif choice == 6:
                self.config = ScanConfig(
                    root=self.config.root,
                    max_entries=self.config.max_entries,
                )

    # -- selection ---------------------------------------------------------
    def browse_and_select(self) -> None:
        if not self.entries:
            self.console.print("[yellow]No candidates to browse. Adjust filters or rescan.[/yellow]")
            return
        result = browse(self.config.root, self.entries, self.model.paths)
        if result is not None:
            self.model.clear()
            for path in result:
                self.model.select(path)
            self.console.print(f"[green]{len(self.model)} file(s) selected.[/green]")

    def batch_select(self) -> None:
        while True:
            choice = choose(
                "Batch selection",
                [
                    "Select all candidates",
                    "Clear selection",
                    "Invert selection",
                    "Select by extension",
                    "Select by path regex",
                    "Deselect by path regex",
                    f"Back ({len(self.model)} selected)",
                ],
            )
            if choice is None or choice == 6:
                break
            if choice == 0:
                self.model.select_all(self.entries)
                self.console.print(f"[green]Selected all {len(self.entries)} candidate(s).[/green]")
            elif choice == 1:
                self.model.clear()
                self.console.print("[yellow]Selection cleared.[/yellow]")
            elif choice == 2:
                self.model.invert(self.entries)
            elif choice == 3:
                ext = ask_text("Extension to select (e.g. .md): ", default=".md")
                count = self.model.select_by_extension(self.entries, ext)
                self.console.print(f"[green]Matched {count} file(s).[/green]")
            elif choice in (4, 5):
                pattern = ask_text("Path regex: ", validator=RegexValidator(required=True))
                method = self.model.select_by_pattern if choice == 4 else self.model.deselect_by_pattern
                count = method(self.entries, pattern)
                self.console.print(f"[green]Affected {count} file(s).[/green]")

    def _pick_entry(self, title: str) -> Optional[FileEntry]:
        query = ask_text("Filter by path substring (blank for all): ").lower()
        candidates = [e for e in self.entries if query in e.rel_path.lower()]
        if not candidates:
            self.console.print("[yellow]No matching files.[/yellow]")
            return None
        limited = candidates[:200]
        if len(candidates) > len(limited):
            self.console.print(f"[yellow]Showing first {len(limited)} of {len(candidates)} matches.[/yellow]")
        labels = [f"{e.rel_path}  ({human_size(e.size)})" for e in limited]
        index = choose(title, labels)
        return limited[index] if index is not None else None

    def preview_file(self) -> None:
        if not self.entries:
            self.console.print("[yellow]No candidates to preview.[/yellow]")
            return
        entry = self._pick_entry("Select a file to preview")
        if entry is None:
            return
        try:
            preview: Preview = self.previewer.preview(entry.path)
        except (OSError, UnicodeError) as exc:
            self.console.print(f"[red]Could not preview file: {exc}[/red]")
            return
        header = (
            f"[bold]{escape(entry.rel_path)}[/bold]\n"
            f"[dim]{human_size(preview.size)} • decoded as {preview.encoding} • "
            f"{preview.lines_shown} line(s) shown[/dim]"
            + ("\n[yellow]…truncated…[/yellow]" if preview.truncated else "")
        )
        self.console.print(Panel(header + "\n\n" + escape(preview.text), title="Preview", border_style="blue"))
        ask_text("Press Enter to return… ")

    # -- compilation -------------------------------------------------------
    def compile_output(self) -> None:
        if not self.model:
            self.console.print("[yellow]Nothing selected. Choose files first.[/yellow]")
            return

        if self._auto_output_path:
            self.output_path = default_output_name()
        offered = os.path.abspath(self.output_path)
        accepted_default = False

        # Keep asking until we have a name that is either new or explicitly
        # approved for overwrite.  Esc cancels the whole save.
        while True:
            path = ask_path(
                "Save compiled output to: ",
                default=offered,
                must_exist=False,
            )
            if path is None:
                self.console.print("[yellow]Save cancelled.[/yellow]")
                return

            accepted_default = path == offered
            if os.path.exists(path):
                answer = choose(
                    f"WARNING: file already exists:\n  {path}\nOverwrite it?",
                    ["No - choose a different name", "Yes - overwrite"],
                    default=0,  # non-destructive by default; user must move to Yes
                )
                if answer != 1:
                    offered = path
                    continue
            break

        self.output_path = path
        if not accepted_default:
            self._auto_output_path = False

        selected = [e for e in self.entries if e.path in self.model.paths]
        self.console.print(f"[bold]Compiling {len(selected)} file(s) to {self.output_path}…[/bold]")
        try:
            result = self.compiler.compile(selected, self.output_path)
        except OSError as exc:
            self.console.print(f"[red]Failed to write output: {exc}[/red]")
            return
        self.console.print(
            f"[green]Done.[/green] {result.files_written} file(s) written, "
            f"{human_size(result.bytes_written)} total."
        )
        for error in result.errors:
            self.console.print(f"[yellow]Skipped: {error}[/yellow]")

        if self._auto_output_path:
            self.output_path = default_output_name()

    def change_output_path(self) -> None:
        path = ask_path(
            "Output file path: ",
            default=self.output_path,
            must_exist=False,
        )
        if path is not None:
            self.output_path = path
            self._auto_output_path = False

    # -- main loop ---------------------------------------------------------
    def run(self) -> None:
        self.banner()
        root = ask_path(
            "Starting directory: ",
            default=self.config.root,
            must_exist=True,
            must_be_dir=True,
        )
        if root is None:
            self.console.print("[yellow]Cancelled.[/yellow]")
            return
        self.config.root = root
        self.rescan()

        while True:
            choice = choose(
                "Main menu",
                [
                    "Set starting directory / rescan",
                    "Configure filters",
                    "Browse & select files",
                    "Batch selection",
                    "Preview a file",
                    "Show selection summary",
                    "Change output path",
                    "Compile to compiled_output.txt",
                    "Quit",
                ],
            )
            if choice is None or choice == 8:
                self.console.print("[cyan]Goodbye.[/cyan]")
                break
            if choice == 0:
                root = ask_path(
                    "Starting directory: ",
                    default=self.config.root,
                    must_exist=True,
                    must_be_dir=True,
                )
                if root is not None:
                    self.config.root = root
                    self.rescan()
            elif choice == 1:
                self.configure_filters()
                self.rescan()
            elif choice == 2:
                self.browse_and_select()
            elif choice == 3:
                self.batch_select()
            elif choice == 4:
                self.preview_file()
            elif choice == 5:
                self.show_summary()
                ask_text("Press Enter to continue… ")
            elif choice == 6:
                self.change_output_path()
            elif choice == 7:
                self.compile_output()
                if self.model:
                    ask_text("Press Enter to continue… ")
