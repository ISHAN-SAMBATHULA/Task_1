#!/usr/bin/env python
"""CLI question answering.   python query.py "What is semantic chunking?" [--top-k 5] [--alpha 0.5]"""
from __future__ import annotations

import argparse
import sys

from rag.config import Settings
from rag.gemini_client import create_client
from rag.pipeline import RAGPipeline
from rag.store import VectorStore


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=0.5, help="1=dense only, 0=BM25 only")
    ap.add_argument("--fusion", choices=["rrf", "weighted"], default="rrf")
    ap.add_argument("--retrieve-only", action="store_true", help="Skip generation (saves quota)")
    args = ap.parse_args()

    s = Settings.from_env()
    needs_client = (not args.retrieve_only) or (args.alpha > 0)
    client = create_client(s) if needs_client else None

    with VectorStore(s.index_dir, s.embed_dim) as store:
        rag = RAGPipeline(store, client, s)

        hits = rag.retrieve(args.question, top_k=args.top_k, alpha=args.alpha, fusion=args.fusion)
        if not args.retrieve_only:
            print("\n--- Answer ---")
            for piece in rag.stream_answer(args.question, hits):
                print(piece, end="", flush=True)
            print()

        print("\n--- Sources ---")
        for i, h in enumerate(hits, 1):
            page = f" p.{h.chunk.page}" if h.chunk.page else ""
            print(f"[{i}] {h.chunk.doc_name}{page}  score={h.score:.4f}  dense#{h.dense_rank}  bm25#{h.bm25_rank}")
            print(f"    {h.chunk.text[:200].replace(chr(10), ' ')}...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
