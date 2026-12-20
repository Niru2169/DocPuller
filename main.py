#!/usr/bin/env python3
"""DocPuller entry point.

Run without arguments to launch the interactive TUI::

    python main.py

For scripting / automation, skip the UI and compile every matching file::

    python main.py --compile-all --root ./docs --output compiled_output.txt

Run ``python main.py --help`` for all options.
"""

from __future__ import annotations

import argparse
import os
import sys

from docpuller import (
    Compiler,
    FileScanner,
    ScanConfig,
    SelectionModel,
    TUIApp,
    default_output_name,
    human_size,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="DocPuller",
        description="Consolidate .md and .txt files into compiled_output.txt.",
    )
    parser.add_argument("--root", default=None, help="Starting directory (default: current directory)")
    parser.add_argument(
        "--output",
        default=None,
        help="Output file path (default: compiled_output_<timestamp>.txt)",
    )
    parser.add_argument(
        "--extensions",
        nargs="+",
        default=[".md", ".txt"],
        help="File extensions to include (default: .md .txt)",
    )
    parser.add_argument("--include-pattern", action="append", default=[], help="Regex a file path must match")
    parser.add_argument("--exclude-pattern", action="append", default=[], help="Regex a file path must not match")
    parser.add_argument("--include-dir", action="append", default=[], help="Relative directory to include")
    parser.add_argument("--exclude-dir", action="append", default=[], help="Relative directory to exclude")
    parser.add_argument(
        "--compile-all",
        action="store_true",
        help="Skip the TUI and compile every matching file",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow --compile-all to overwrite an existing output file",
    )
    return parser


def run_cli(args: argparse.Namespace) -> int:
    """Non-interactive compilation path used by ``--compile-all``."""
    if not args.root:
        raise SystemExit("--root is required when using --compile-all")

    config = ScanConfig(
        root=args.root,
        extensions=set(args.extensions),
        include_patterns=args.include_pattern,
        exclude_patterns=args.exclude_pattern,
        include_dirs=args.include_dir,
        exclude_dirs=args.exclude_dir,
    )
    scanner = FileScanner(config)
    result = scanner.collect()

    model = SelectionModel()
    model.select_all(result.entries)

    compiler = Compiler()
    output_path = args.output or default_output_name()
    if os.path.exists(output_path) and not args.force:
        print(
            f"Refusing to overwrite existing file: {output_path}\n"
            "Use --force to overwrite, or choose a different --output.",
            file=sys.stderr,
        )
        return 2
    compiled = compiler.compile(result.entries, output_path)

    print(
        f"Scanned {result.stats.files_examined:,} file(s) in "
        f"{result.stats.directories_visited:,} directory(ies)."
    )
    if result.truncated:
        print(f"WARNING: candidate list truncated at {config.max_entries:,} entries.")
    for error in result.stats.errors:
        print(f"Scan issue: {error}")
    print(
        f"Compiled {compiled.files_written} file(s) -> {output_path} "
        f"({human_size(compiled.bytes_written)})."
    )
    for error in compiled.errors:
        print(f"Skipped: {error}")
    return 1 if compiled.errors else 0


def main() -> int:
    args = build_parser().parse_args()
    try:
        if args.compile_all:
            return run_cli(args)
        TUIApp(start_root=args.root, output_path=args.output).run()
        return 0
    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        return 130
    except EOFError:
        print("\nCancelled.", file=sys.stderr)
        return 130
    except (OSError, ValueError) as exc:
        print(f"Fatal error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
