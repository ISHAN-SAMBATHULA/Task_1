#!/usr/bin/env python
"""CLI ingestion and offline chunking preview/comparison.

Examples:
    python ingest.py data/sample                          # ingest a folder (recursive)
    python ingest.py report.pdf notes.md                  # ingest specific files
    python ingest.py data/sample --strategy markdown      # choose chunking strategy
    python ingest.py data/sample --dry-run                # preview chunks offline (no store/API)
    python ingest.py data/sample/rag_overview.md --compare  # compare strategies offline
    python ingest.py --list                               # list indexed documents
    python ingest.py --delete report.pdf                  # remove a document
    python ingest.py data/sample --force                  # re-ingest even if unchanged
"""
from __future__ import annotations

import argparse
import sys
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Optional

from rag.chunking import ChunkStats, list_strategies
from rag.config import Settings
from rag.gemini_client import GeminiClient, create_client
from rag.loaders import SUPPORTED_EXTENSIONS
from rag.pipeline import IngestionPipeline
from rag.store import VectorStore


def _create_embed_client(settings: Settings):
    """Instantiate the active client, falling back to Gemini if Spark uses Gemini embeddings."""
    provider = settings.llm_provider.strip().lower()
    if provider != "gemini" and not settings.spark_api_key and settings.api_key:
        return GeminiClient(settings)
    return create_client(settings)


def _collect_files(raw_paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for p in map(Path, raw_paths):
        if p.is_dir():
            files += [f for f in sorted(p.rglob("*")) if f.suffix.lower() in SUPPORTED_EXTENSIONS]
        elif p.exists():
            files.append(p)
        else:
            print(f"! not found: {p}")
    return files


def _build_strategy_overrides(args: argparse.Namespace, settings: Settings, strategy: str) -> dict:
    overrides: dict = {}
    if args.chunk_size is not None:
        if strategy in ("fixed", "recursive"):
            overrides["chunk_size"] = args.chunk_size
            if args.chunk_overlap is None and settings.chunk_overlap >= args.chunk_size:
                overrides["chunk_overlap"] = min(settings.chunk_overlap, max(0, args.chunk_size - 1))
        else:
            overrides["max_chunk_chars"] = args.chunk_size
            if strategy == "markdown" and args.chunk_overlap is None and settings.chunk_overlap >= args.chunk_size:
                overrides["chunk_overlap"] = min(settings.chunk_overlap, max(0, args.chunk_size - 1))

    if args.chunk_overlap is not None and strategy in ("fixed", "recursive", "markdown"):
        overrides["chunk_overlap"] = args.chunk_overlap

    if args.sentences_per_chunk is not None and strategy == "sentence":
        overrides["sentences_per_chunk"] = args.sentences_per_chunk
        if args.sentence_overlap is None and settings.sentence_overlap >= args.sentences_per_chunk:
            overrides["sentence_overlap"] = max(0, args.sentences_per_chunk - 1)

    if args.sentence_overlap is not None and strategy == "sentence":
        overrides["sentence_overlap"] = args.sentence_overlap

    if args.percentile is not None and strategy == "semantic":
        overrides["breakpoint_percentile"] = args.percentile

    return overrides


def _build_compare_overrides(args: argparse.Namespace) -> dict:
    overrides: dict = {}
    if args.chunk_size is not None:
        overrides["chunk_size"] = args.chunk_size
    if args.chunk_overlap is not None:
        overrides["chunk_overlap"] = args.chunk_overlap
    if args.sentences_per_chunk is not None:
        overrides["sentences_per_chunk"] = args.sentences_per_chunk
    if args.sentence_overlap is not None:
        overrides["sentence_overlap"] = args.sentence_overlap
    if args.percentile is not None:
        overrides["breakpoint_percentile"] = args.percentile
    return overrides


def _print_comparison_table(path: Path, results: dict[str, ChunkStats]) -> None:
    print(f"\n=== Strategy Comparison: {path} ===")
    header = f"{'Strategy':<12} {'Chunks':>7} {'Total':>8} {'Min':>7} {'Max':>7} {'Avg':>8} {'Median':>8}"
    print(header)
    print("-" * len(header))
    for strat, st in results.items():
        print(
            f"{strat:<12} {st.n_chunks:7d} {st.total_chars:8d} "
            f"{st.min_chars:7d} {st.max_chars:7d} {st.avg_chars:8.1f} {st.median_chars:8.1f}"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", help="Files or folders to ingest")
    ap.add_argument("--force", action="store_true", help="Re-ingest unchanged files")
    ap.add_argument("--list", action="store_true", help="List indexed documents")
    ap.add_argument("--delete", metavar="NAME", help="Delete a document by name")
    ap.add_argument("--percentile", type=float, help="Semantic breakpoint percentile (default 90)")
    ap.add_argument(
        "--strategy",
        choices=list_strategies(),
        default=None,
        help="Chunking strategy (default: CHUNK_STRATEGY from .env or 'semantic')",
    )
    ap.add_argument("--chunk-size", type=int, default=None, help="Chunk size in chars (or max_chunk_chars)")
    ap.add_argument("--chunk-overlap", type=int, default=None, help="Chunk overlap in chars (fixed/recursive/markdown)")
    ap.add_argument("--sentences-per-chunk", type=int, default=None, help="Sentences per chunk (sentence strategy)")
    ap.add_argument("--sentence-overlap", type=int, default=None, help="Sentence overlap (sentence strategy)")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Chunk without embedding or saving to disk (works offline for non-semantic strategies)",
    )
    ap.add_argument(
        "--compare",
        action="store_true",
        help="Compare chunking strategies on input files without modifying the index",
    )
    args = ap.parse_args()

    s = Settings.from_env()
    if args.percentile is not None:
        s = replace(s, breakpoint_percentile=args.percentile)
    if args.strategy is not None:
        s = replace(s, chunk_strategy=args.strategy)

    if args.list:
        with VectorStore(s.index_dir, s.embed_dim) as store:
            for d in store.list_documents():
                strat = d.get("chunk_strategy", "semantic")
                print(f"{d['name']:50s} {d['n_chunks']:5d} chunks   [{strat}]   {d['created_at']}")
            print(store.stats())
        return 0

    if args.delete:
        with VectorStore(s.index_dir, s.embed_dim) as store:
            print("Deleted." if store.delete_document(args.delete) else "Not found.")
        return 0

    if not args.paths:
        ap.print_help()
        return 1

    files = _collect_files(args.paths)

    if args.compare:
        client = _create_embed_client(s) if s.has_embedding_key() else None
        pipeline = IngestionPipeline(None, client, s)
        compare_overrides = _build_compare_overrides(args)
        for f in files:
            try:
                results = pipeline.compare_path(f, **compare_overrides)
                _print_comparison_table(f, results)
            except Exception as e:
                print(f"-> {f}\n   ERROR: {e}")
        return 0

    active_strategy = (args.strategy or s.chunk_strategy).strip().lower()
    overrides = _build_strategy_overrides(args, s, active_strategy)
    needs_client = (not args.dry_run) or (active_strategy == "semantic")
    client = _create_embed_client(s) if needs_client else None
    store: Optional[VectorStore] = None if args.dry_run else VectorStore(s.index_dir, s.embed_dim)

    try:
        pipeline = IngestionPipeline(store, client, s)
        batch_ctx = store.batch() if store is not None else nullcontext()
        with batch_ctx:
            for f in files:
                last = {"stage": ""}

                def progress(stage: str, frac: float) -> None:
                    if stage != last["stage"]:
                        last["stage"] = stage
                        print(f"   {frac * 100:5.1f}%  {stage}", flush=True)

                print(f"-> {f}")
                try:
                    res = pipeline.ingest_path(
                        f,
                        force=args.force,
                        progress=progress,
                        strategy=active_strategy,
                        dry_run=args.dry_run,
                        **overrides,
                    )
                    print(f"   {res.status}: {res.n_chunks} chunks [{res.strategy}]")
                    if args.dry_run and res.chunks:
                        lengths = [len(c) for c in res.chunks]
                        print(
                            f"   summary: total={sum(lengths)} chars  min={min(lengths)}  "
                            f"max={max(lengths)}  avg={sum(lengths) / len(lengths):.1f}"
                        )
                except Exception as e:  # keep going on bad files
                    print(f"   ERROR: {e}")

        if store is not None:
            print(store.stats())
    finally:
        if store is not None:
            store.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
