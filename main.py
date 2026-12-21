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
    estimate_tokens,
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
    parser.add_argument(
        "--query",
        default=None,
        help="Semantic/topic query to rank and select files (works with --compile-all)",
    )
    parser.add_argument("--top-k", type=int, default=20, help="Number of top semantic hits to select")
    parser.add_argument(
        "--semantic-backend",
        choices=["auto", "fastembed", "llamacpp", "lexical"],
        default="auto",
        help="Embedding backend (default: auto)",
    )
    parser.add_argument(
        "--embed-model",
        default="BAAI/bge-small-en-v1.5",
        help="Embedding model name for fastembed",
    )
    parser.add_argument(
        "--embed-url",
        default=None,
        help="OpenAI-compatible embeddings URL for llamacpp backend (e.g. http://127.0.0.1:8080)",
    )
    parser.add_argument("--llm-url", default=None, help="Optional llama.cpp server URL for summaries/expansion/rerank")
    parser.add_argument("--llm-model", default=None, help="Model name for the llama.cpp chat server")
    parser.add_argument("--expand-imports", action="store_true", help="Include 1-hop local imports in semantic results")
    parser.add_argument("--expand-query", action="store_true", help="Expand the query with the local LLM")
    parser.add_argument("--rerank", action="store_true", help="Re-rank top candidates with the local LLM")
    parser.add_argument("--summarize", action="store_true", help="Generate SLM summaries (requires --llm-url)")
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

    entries = result.entries
    selected = entries

    if getattr(args, "query", None):
        selected = _run_semantic_selection(args, config, result)
        if selected is None:
            return 2

    model = SelectionModel()
    model.select_all(selected)

    compiler = Compiler()
    output_path = args.output or default_output_name()
    if os.path.exists(output_path) and not args.force:
        print(
            f"Refusing to overwrite existing file: {output_path}\n"
            "Use --force to overwrite, or choose a different --output.",
            file=sys.stderr,
        )
        return 2
    compiled = compiler.compile(selected, output_path)

    total_tokens = sum(estimate_tokens(entry.size) for entry in selected)
    print(
        f"Scanned {result.stats.files_examined:,} file(s) in "
        f"{result.stats.directories_visited:,} directory(ies)."
    )
    if result.truncated:
        print(f"WARNING: candidate list truncated at {config.max_entries:,} entries.")
    for error in result.stats.errors:
        print(f"Scan issue: {error}")
    if getattr(args, "query", None):
        print(f"Semantic query selected {len(selected)} file(s) (~{total_tokens:,} estimated tokens).")
    print(
        f"Compiled {compiled.files_written} file(s) -> {output_path} "
        f"({human_size(compiled.bytes_written)}, ~{total_tokens:,} estimated tokens)."
    )
    for error in compiled.errors:
        print(f"Skipped: {error}")
    return 1 if compiled.errors else 0


def _run_semantic_selection(args: argparse.Namespace, config: ScanConfig, result) -> Optional[List["FileEntry"]]:
    """Rank files by ``args.query`` and return the selected entries, or None on refusal."""
    from docpuller.semantic import SemanticConfig, SemanticRetriever

    semantic_config = SemanticConfig(
        backend=args.semantic_backend,
        embed_model=args.embed_model,
        embed_url=args.embed_url,
        llm_url=args.llm_url,
        llm_model=args.llm_model,
        top_k=args.top_k,
        expand_imports=args.expand_imports,
        expand_query=args.expand_query,
        rerank=args.rerank,
        db_path=os.path.join(os.path.abspath(args.root), ".docpuller_index.db"),
    )

    entries = result.entries

    retriever = SemanticRetriever(semantic_config)
    try:
        build_stats = retriever.build_or_update(entries)
        if build_stats.backend_used == "lexical":
            print(
                "WARNING: semantic embeddings unavailable; using lexical-only (FTS5) search.",
                file=sys.stderr,
            )
        for error in build_stats.errors:
            print(f"Index error: {error}")

        if args.summarize:
            if not args.llm_url:
                print("--summarize requires --llm-url.", file=sys.stderr)
                return None
            from docpuller.semantic import LlamaCppClient

            retriever.llm_client = LlamaCppClient(args.llm_url, args.llm_model, timeout=30.0)
            summary_stats = retriever.generate_summaries(entries)
            for error in summary_stats.errors:
                print(f"Summary error: {error}")

        hits, _ = retriever.search(
            args.query,
            entries,
            top_k=args.top_k,
            expand_imports=args.expand_imports,
            expand_query=args.expand_query,
            rerank=args.rerank,
        )
    except Exception as exc:  # noqa: BLE001
        retriever.close()
        print(f"Semantic search failed: {exc}", file=sys.stderr)
        return None

    if not hits:
        retriever.close()
        print("No matching files found for query.", file=sys.stderr)
        return []

    print(f"Ranked {len(hits)} file(s) for query: {args.query!r}")
    for hit in hits:
        tag = "[dep] " if hit.is_dependency else ""
        print(
            f"  {hit.score_norm * 100:4.0f}%  {tag}{hit.entry.rel_path}  "
            f"(~{estimate_tokens(hit.entry.size):,} tok)"
        )
    retriever.close()
    return [hit.entry for hit in hits]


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
