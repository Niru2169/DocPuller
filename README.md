# DocPuller

DocPuller is a modular Python application that consolidates Markdown (`.md`)
and plain-text (`.txt`) files from a starting directory and all of its
subdirectories into a single `compiled_output.txt` file.

Selection is performed through an interactive, keyboard-driven **Text User
Interface**. The TUI is built with `rich` (panels, tables, styled summaries)
and `prompt_toolkit` (menus, check-lists, directory browser). It intentionally
does **not** use `curses`, because the `_curses` extension is not available on
standard Windows Python installations.

---

## Features

- **Directory browsing** — walk into subfolders, go back to the parent, and
  toggle files with `Space`/`Enter`.
- **Advanced filtering**
  - by extension (default: `.md`, `.txt`)
  - by POSIX-style relative path regex (include and exclude, case insensitive
    by default)
  - by subdirectory inclusion / exclusion (relative paths *or* a bare folder
    name). Excluded directories are pruned **during** traversal, so they are
    never even visited.
- **Batch selection** — select all, clear, invert, select by extension, or
  select / deselect by path regex.
- **Preview** — bounded, encoding-aware peek at file contents before you
  decide, with a visible `…truncated…` marker.
- **Safe saves** — timestamped default filename, a filename prompt before every
  save, and an overwrite confirmation that defaults to **No**.
- **Robust I/O** — UTF-8 preferred; BOM detection; automatic fallback to
  `cp1252` and `latin-1`; per-file errors are recorded and skipped instead of
  aborting.
- **Memory safety** — scanning is a lazy generator, preview and compilation
  are streamed in 64 KiB chunks, and the candidate list is capped
  (`ScanConfig.max_entries`, default 200,000).
- **Clean OOP design** — scanning, filtering, selection, decoding, preview,
  compilation and UI are separate classes with no circular responsibilities.

---

## Installation

```powershell
python -m pip install -r requirements.txt
```

Python 3.9+ is required (the code uses `from __future__ import annotations`).
Verified on Python 3.13 / Windows.

---

## Usage

### Interactive TUI

```powershell
python main.py
```

You will be asked for a starting directory, then presented with the main menu:

```
Set starting directory / rescan
Configure filters
Browse & select files
Batch selection
Preview a file
Show selection summary
Change output path
Compile to compiled_output.txt
Quit
```

#### Keyboard controls

| Key | Action |
| --- | --- |
| `↑` / `↓` | Move through a menu or list (cyclically) |
| `Enter` | Accept/done: commit the highlighted choice and go back |
| `Space` | Toggle / select the highlighted item (file, folder, or list entry) |
| `Tab` / `Ctrl-B` | Switch focus in the path picker and the entry editor |
| `Esc` | Cancel the current picker or prompt and return to the previous menu (never commits; never quits) |
| `a` / `n` | In a checklist: select all / select none |
| `Ctrl-C` | Quit the whole program |

#### Entry editor (include/exclude directories & regexes)

The same editor is used for **include/exclude directories** and **include/exclude
path regexes**. Type a value in the textbox (or press `Ctrl-B` to browse the
filesystem for a directory) and press `Enter` to add it; `Enter` on the empty
textbox or on the selected list finishes. `Space` removes a highlighted entry
or adds/removes the highlighted folder in the browser. `Esc` cancels without
changing anything. Blank input **finishes** the list instead of raising an error.
Directory entries are stored relative to the scan root; the browser cannot leave
that root.

When you choose **Compile**, the program asks for the filename before saving.
The default is timestamped, e.g. `compiled_output_20261221_153012.txt`, in the
current working directory. If that file already exists you get a warning and an
overwrite question whose **default answer is No** — press `↓` then `Enter` to
choose Yes. Choosing No returns you to the filename prompt so you can pick a
different name; `Esc` cancels the save (and cancels any text prompt). Use **Change output path** to set a reusable custom location.

### Non-interactive scripting

For automation, skip the TUI entirely and compile every matching file:

```powershell
python main.py --compile-all --root .\docs `
    --exclude-dir tmp --exclude-pattern 'draft/'
```

Without `--output`, a timestamped name such as
`compiled_output_20261221_153012.txt` is used. `--compile-all` never overwrites
an existing file unless you explicitly pass `--force`.

Run `python main.py --help` for the full option list.

### Semantic / topic-based selection

Describe a feature, bug, or topic and DocPuller ranks the most relevant files
(hybrid lexical + vector, weighted RRF) for pasting into chat AI tools.

Install the optional extras (pulls in `numpy` and `fastembed`; the core works
without them in lexical-only mode):

```powershell
python -m pip install -r requirements-semantic.txt
```

Index data is stored in `<root>/.docpuller_index.db` (SQLite + WAL). Add it to
`.gitignore` (already done in this repo). The index is incremental: unchanged
files are skipped, modified files are re-indexed, and files deleted from disk
are pruned.

Backends (`--semantic-backend`):

- `auto` (default): fastembed if installed, else llama.cpp if `--embed-url` is
  given, else lexical-only (with a clear warning).
- `fastembed`: `BAAI/bge-small-en-v1.5` by default (`--embed-model`, e.g.
  `jinaai/jina-embeddings-v2-base-code` for code-heavy repos).
- `llamacpp`: any OpenAI-compatible `/v1/embeddings` endpoint (`--embed-url`).
- `lexical`: FTS5/BM25 only.

CLI example:

```powershell
python main.py --compile-all --root .\docs --query "retry logic with backoff" `
    --semantic-backend lexical --output ranked.txt
```

Useful flags: `--top-k`, `--expand-imports`, `--expand-query`, `--rerank`,
`--summarize`, `--llm-url`, `--llm-model`.

Opt-in `llama.cpp` SLM features (never automatic): point `--llm-url` at a
`llama-server` for summaries, query expansion, and top-K reranking.

```powershell
# terminal 1: embeddings + chat on one server
llama-server -m models/qwen2.5-1.5b-instruct-q4_k_m.gguf --embeddings --port 8080

# terminal 2: DocPuller with summarization + semantic query
python main.py --compile-all --root .\docs --query "auth token refresh" `
    --semantic-backend llamacpp --embed-url http://127.0.0.1:8080 `
    --llm-url http://127.0.0.1:8080 --llm-model llama3.2 --summarize
```

In the TUI, use **Batch selection → Select by topic / query** to review ranked
results in a checklist (prechecked at the 45% threshold), and
**Build / refresh SLM summaries (optional)** to cache summaries keyed by
content hash + model.

---

## Output format

For every selected file, the compiler writes exactly:

```
[relative/path/from/invocation/directory.md]
================================================================================
<complete content of the source file, encoded as UTF-8>
================================================================================

```

The heading is the file's **path relative to the directory from which the
program was called** (e.g. `docs/guides/intro.txt`), normalized to forward
slashes. Files outside that directory get a `../`-prefixed path; on Windows,
paths on a different drive fall back to the absolute path. A single blank line
separates consecutive file blocks. Line endings from the source are preserved,
and the output itself is always UTF-8. Programmatic callers can override the
heading base with `Compiler(base_dir=...)`.

---

## Architecture

| Module | Responsibility |
| --- | --- |
| `docpuller/models.py` | `FileEntry`, `ScanConfig`, `SelectionModel` (pure data / selection logic) |
| `docpuller/filters.py` | `FilterEngine` — compiled extension, regex and directory rules |
| `docpuller/scanner.py` | `FileScanner` — lazy `os.walk` traversal with pruning and error collection |
| `docpuller/textio.py` | `TextReader` — BOM/encoding detection and chunked decoding; `human_size`, `estimate_tokens` |
| `docpuller/symbols.py` | Pure-stdlib symbol/import/heading extraction and local-import resolution |
| `docpuller/semantic.py` | SQLite+FTS5 index, pluggable embedders, weighted RRF retrieval (no TUI imports) |
| `docpuller/preview.py` | `FilePreviewer` — bounded previews |
| `docpuller/compiler.py` | `Compiler` — streaming writer for `compiled_output.txt` |
| `docpuller/tui.py` | Pickers, directory browser and the `TUIApp` main loop |
| `main.py` | CLI entry point (TUI by default, `--compile-all` for scripting) |

The dependency direction is one-way: `models` → `filters` → `scanner` →
`textio` → `preview`/`compiler` → `tui`. Nothing in the core imports the TUI,
which is why the core can be tested headlessly.

### Robustness details

- **File I/O errors** — `os.walk`'s `onerror` callback and per-file `try/except`
  blocks convert failures into reported warnings and skip only the offending
  item.
- **Encoding mismatches** — UTF-8 is tried first. Byte-order marks for
  UTF-8/16/32 are recognized. A UTF-8 failure falls back through `cp1252` to
  `latin-1`, which can decode any byte sequence. The probe decoder uses
  `final=False`, so a multi-byte character split across the probe boundary is
  not mistaken for invalid data.
- **Very large trees / files** — `os.walk` yields entries lazily; excluded
  trees are pruned in place; the candidate list stops at `max_entries`; the
  preview stops at its character / line limits; and compilation streams
  through an incremental decoder rather than reading whole files.
- **Symlinks** — symlinked directories are not followed by default, avoiding
  infinite loops.

---

## Tests

```powershell
python -m unittest discover -s tests -v
```

The suite covers scanning/filtering, batch selection, output structure,
line-ending preservation, every encoding path, preview limits, entry caps and
the TUI's navigation/selection state machine.
