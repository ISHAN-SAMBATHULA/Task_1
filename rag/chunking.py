"""Multi-strategy text chunking: fixed, recursive, sentence, markdown, and semantic.

Semantic chunking algorithm
---------------------------
1. Split text into sentences.
2. Embed every sentence together with `buffer_size` neighbours on each side
   (a sliding window gives smoother, less noisy similarity signals).
3. Compute the cosine distance between consecutive windows.
4. Place a breakpoint wherever the distance is above the `breakpoint_percentile`
   percentile -> topic shifts become chunk boundaries.
5. Enforce size limits: merge tiny groups, split oversized ones.
6. Optionally prepend `overlap_sentences` sentences of the previous chunk for context.
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from statistics import median
from typing import Callable, Optional, Protocol, Sequence, runtime_checkable

import numpy as np

from .config import Settings

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_PARA_SPLIT = re.compile(r"\n\s*\n")
_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_FENCE_CLOSE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})\s*$")
_HEADING_RE = re.compile(r"^ {0,3}(#{1,6})\s+(.+?)\s*#*$")

EmbedFn = Callable[[list[str]], np.ndarray]  # must return L2-normalised rows


def _chars(sentences: list[str]) -> int:
    return sum(len(s) for s in sentences) + max(len(sentences) - 1, 0)


def split_sentences(text: str, max_chars: int = 1800) -> list[str]:
    sentences: list[str] = []
    for para in _PARA_SPLIT.split(text):
        para = re.sub(r"\s+", " ", para).strip()
        if not para:
            continue
        for s in _SENT_SPLIT.split(para):
            s = s.strip()
            if not s:
                continue
            while len(s) > max_chars:  # hard-split pathological sentences
                cut = s.rfind(" ", 0, max_chars)
                cut = cut if cut > 0 else max_chars
                part = s[:cut].strip()
                if part:
                    sentences.append(part)
                s = s[cut:].strip()
            if s:
                sentences.append(s)
    return sentences


@runtime_checkable
class Chunker(Protocol):
    name: str

    def split(self, text: str) -> list[str]: ...


class BaseChunker(ABC):
    name: str = "base"

    @abstractmethod
    def split(self, text: str) -> list[str]:
        """Split input text into a list of non-empty chunks."""


class FixedSizeChunker(BaseChunker):
    name = "fixed"

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be > 0")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split(self, text: str) -> list[str]:
        text = text.strip()
        if not text:
            return []
        chunks: list[str] = []
        start = 0
        step = self.chunk_size - self.chunk_overlap
        while start < len(text):
            end = start + self.chunk_size
            piece = text[start:end].strip()
            if piece:
                chunks.append(piece)
            if end >= len(text):
                break
            start += step
        return chunks


class RecursiveCharacterChunker(BaseChunker):
    name = "recursive"

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separators: Sequence[str] = ("\n\n", "\n", ". ", " ", ""),
    ):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be > 0")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = tuple(separators)

    def _hard_slice(self, text: str) -> list[tuple[str, bool]]:
        out: list[tuple[str, bool]] = []
        step = max(1, self.chunk_size - self.chunk_overlap)
        for idx, i in enumerate(range(0, len(text), step)):
            part = text[i : i + self.chunk_size].strip()
            if part:
                out.append((part, idx > 0))
            if i + self.chunk_size >= len(text):
                break
        return out

    def _split_recursive(self, text: str, separators: tuple[str, ...]) -> list[tuple[str, bool]]:
        text = text.strip()
        if not text:
            return []
        if len(text) <= self.chunk_size:
            return [(text, False)]

        sep: Optional[str] = None
        remaining: tuple[str, ...] = ()
        for i, candidate_sep in enumerate(separators):
            if candidate_sep == "":
                sep = ""
                remaining = ()
                break
            if candidate_sep in text:
                sep = candidate_sep
                remaining = separators[i + 1 :]
                break

        if sep is None or sep == "":
            return self._hard_slice(text)

        merged: list[tuple[str, bool]] = []
        current_parts: list[str] = []

        def flush() -> None:
            if current_parts:
                joined = sep.join(current_parts).strip()
                if joined:
                    merged.append((joined, False))
                current_parts.clear()

        for raw_piece in text.split(sep):
            piece = raw_piece.strip()
            if not piece:
                continue
            if len(piece) > self.chunk_size:
                flush()
                merged.extend(self._split_recursive(piece, remaining))
            elif not current_parts:
                current_parts.append(piece)
            else:
                candidate = sep.join(current_parts + [piece])
                if len(candidate) <= self.chunk_size:
                    current_parts.append(piece)
                else:
                    flush()
                    current_parts.append(piece)

        flush()
        return merged

    def split(self, text: str) -> list[str]:
        text = text.strip()
        if not text:
            return []
        if len(text) <= self.chunk_size:
            return [text]

        raw_chunks = self._split_recursive(text, self.separators)
        if not raw_chunks or self.chunk_overlap == 0 or len(raw_chunks) == 1:
            return [c for c, _ in raw_chunks]

        chunks: list[str] = [raw_chunks[0][0]]
        for i in range(1, len(raw_chunks)):
            prev, _ = raw_chunks[i - 1]
            curr, has_overlap = raw_chunks[i]
            if has_overlap:
                chunks.append(curr)
                continue
            max_overlap = max(0, self.chunk_size - len(curr) - 1)
            budget = min(self.chunk_overlap, max_overlap)
            if budget > 0:
                raw_prefix = prev[-budget:]
                if len(prev) > budget and not prev[-budget - 1].isspace():
                    sp = raw_prefix.find(" ")
                    if sp != -1 and sp + 1 < len(raw_prefix):
                        raw_prefix = raw_prefix[sp + 1 :]
                prefix = raw_prefix.strip()
                if prefix:
                    candidate = f"{prefix} {curr}"
                    if len(candidate) <= self.chunk_size:
                        chunks.append(candidate)
                        continue
            chunks.append(curr)
        return chunks


class SentenceChunker(BaseChunker):
    name = "sentence"

    def __init__(
        self,
        sentences_per_chunk: int = 5,
        sentence_overlap: int = 1,
        max_chunk_chars: int = 1800,
    ):
        if sentences_per_chunk < 1:
            raise ValueError("sentences_per_chunk must be >= 1")
        if sentence_overlap < 0 or sentence_overlap >= sentences_per_chunk:
            raise ValueError("sentence_overlap must satisfy 0 <= sentence_overlap < sentences_per_chunk")
        if max_chunk_chars <= 0:
            raise ValueError("max_chunk_chars must be > 0")
        self.sentences_per_chunk = sentences_per_chunk
        self.sentence_overlap = sentence_overlap
        self.max_chunk_chars = max_chunk_chars

    def split(self, text: str) -> list[str]:
        sentences = split_sentences(text, max_chars=self.max_chunk_chars)
        if not sentences:
            return []

        chunks: list[str] = []
        i = 0
        while i < len(sentences):
            group: list[str] = []
            cur_len = 0
            for s in sentences[i : i + self.sentences_per_chunk]:
                added_len = len(s) + (1 if group else 0)
                if group and cur_len + added_len > self.max_chunk_chars:
                    break
                group.append(s)
                cur_len += added_len
            chunks.append(" ".join(group))
            if i + len(group) >= len(sentences):
                break
            i += max(1, len(group) - self.sentence_overlap)
        return chunks


class MarkdownChunker(BaseChunker):
    name = "markdown"

    def __init__(
        self,
        max_chunk_chars: int = 1800,
        chunk_overlap: int = 100,
        preserve_headings: bool = True,
    ):
        if max_chunk_chars <= 0:
            raise ValueError("max_chunk_chars must be > 0")
        if chunk_overlap < 0 or chunk_overlap >= max_chunk_chars:
            raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < max_chunk_chars")
        self.max_chunk_chars = max_chunk_chars
        self.chunk_overlap = chunk_overlap
        self.preserve_headings = preserve_headings

    def _emit_section(self, breadcrumb: list[str], body: str) -> list[str]:
        if not body:
            if not breadcrumb:
                return []
            bc = list(breadcrumb) if self.preserve_headings else [breadcrumb[-1]]
            while len("\n".join(bc)) > self.max_chunk_chars and len(bc) > 1:
                bc.pop(0)
            heading_text = "\n".join(bc).strip()
            if not heading_text:
                return []
            if len(heading_text) <= self.max_chunk_chars:
                return [heading_text]
            return RecursiveCharacterChunker(
                chunk_size=self.max_chunk_chars,
                chunk_overlap=self.chunk_overlap,
                separators=("\n", ". ", " ", ""),
            ).split(heading_text)

        if not self.preserve_headings or not breadcrumb:
            if len(body) <= self.max_chunk_chars:
                return [body]
            return RecursiveCharacterChunker(
                chunk_size=self.max_chunk_chars,
                chunk_overlap=self.chunk_overlap,
                separators=("\n\n", "\n", ". ", " ", ""),
            ).split(body)

        bc = list(breadcrumb)
        min_body = max(1, self.max_chunk_chars // 4)
        max_prefix_len = self.max_chunk_chars - min_body
        prefix = "\n".join(bc) + "\n\n"

        while len(prefix) > max_prefix_len and len(bc) > 1:
            bc.pop(0)
            prefix = "\n".join(bc) + "\n\n"

        if len(prefix) > max_prefix_len:
            heading_line = bc[0]
            if self.max_chunk_chars <= 4 or max_prefix_len <= 2:
                prefix = ""
            else:
                trunc_len = max(0, max_prefix_len - 2)
                truncated = heading_line[:trunc_len].rstrip()
                prefix = f"{truncated}\n\n" if truncated else ""

        if len(prefix) + len(body) <= self.max_chunk_chars:
            combined = (prefix + body).strip()
            return [combined] if combined else []

        avail_chars = self.max_chunk_chars - len(prefix)
        sub_overlap = min(self.chunk_overlap, max(0, avail_chars - 1))
        sub_chunks = RecursiveCharacterChunker(
            chunk_size=avail_chars,
            chunk_overlap=sub_overlap,
            separators=("\n\n", "\n", ". ", " ", ""),
        ).split(body)

        out: list[str] = []
        for sub in sub_chunks:
            piece = (prefix + sub).strip()
            if piece:
                out.append(piece)
        return out

    def split(self, text: str) -> list[str]:
        text = text.strip()
        if not text:
            return []

        lines = text.splitlines()
        fence_char: Optional[str] = None
        fence_len: int = 0
        heading_stack: list[tuple[int, str]] = []
        body_lines: list[str] = []
        sections: list[tuple[list[str], str]] = []
        has_any_heading = False
        pending_headings = False

        for line in lines:
            if fence_char is not None:
                body_lines.append(line)
                if line.strip():
                    pending_headings = False
                close_match = _FENCE_CLOSE_RE.match(line)
                if (
                    close_match
                    and close_match.group(1)[0] == fence_char
                    and len(close_match.group(1)) >= fence_len
                ):
                    fence_char = None
                    fence_len = 0
                continue

            open_match = _FENCE_RE.match(line)
            if open_match:
                fence_token = open_match.group(1)
                fence_char = fence_token[0]
                fence_len = len(fence_token)
                body_lines.append(line)
                pending_headings = False
                continue

            heading_match = _HEADING_RE.match(line)
            if heading_match:
                has_any_heading = True
                body = "\n".join(body_lines).strip()
                if body:
                    sections.append(([h for _, h in heading_stack], body))
                body_lines = []

                level = len(heading_match.group(1))
                heading_line = f"{heading_match.group(1)} {heading_match.group(2).strip()}"
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, heading_line))
                pending_headings = True
                continue

            body_lines.append(line)
            if line.strip():
                pending_headings = False

        if not has_any_heading:
            return RecursiveCharacterChunker(
                chunk_size=self.max_chunk_chars,
                chunk_overlap=self.chunk_overlap,
            ).split(text)

        trailing_body = "\n".join(body_lines).strip()
        if trailing_body:
            sections.append(([h for _, h in heading_stack], trailing_body))
        elif pending_headings and heading_stack:
            sections.append(([h for _, h in heading_stack], ""))

        chunks: list[str] = []
        for breadcrumb, body in sections:
            chunks.extend(self._emit_section(breadcrumb, body))
        return chunks


class SemanticChunker(BaseChunker):
    name = "semantic"

    def __init__(
        self,
        embed_fn: EmbedFn,
        *,
        breakpoint_percentile: float = 90.0,
        buffer_size: int = 1,
        min_chunk_chars: int = 300,
        max_chunk_chars: int = 1800,
        overlap_sentences: int = 1,
    ):
        self.embed_fn = embed_fn
        self.percentile = breakpoint_percentile
        self.buffer = buffer_size
        self.min_chars = min_chunk_chars
        self.max_chars = max_chunk_chars
        self.overlap = overlap_sentences

    # ------------------------------------------------------------------ public
    def split(self, text: str) -> list[str]:
        sentences = split_sentences(text, self.max_chars)
        if not sentences:
            return []
        if len(sentences) < 3:
            return [" ".join(sentences)]
        groups = self._semantic_groups(sentences)
        groups = self._enforce_sizes(groups)
        return self._render(groups)

    # ------------------------------------------------------------------ internals
    def _semantic_groups(self, sentences: list[str]) -> list[list[str]]:
        n, b = len(sentences), self.buffer
        windows = [" ".join(sentences[max(0, i - b) : min(n, i + b + 1)]) for i in range(n)]
        emb = self.embed_fn(windows)
        distances = 1.0 - np.einsum("ij,ij->i", emb[:-1], emb[1:])
        threshold = np.percentile(distances, self.percentile)

        groups: list[list[str]] = []
        current = [sentences[0]]
        for i, d in enumerate(distances):
            if d > threshold:
                groups.append(current)
                current = []
            current.append(sentences[i + 1])
        groups.append(current)
        return groups

    def _enforce_sizes(self, groups: list[list[str]]) -> list[list[str]]:
        # 1) split oversized groups in O(n) using running char length
        sized: list[list[str]] = []
        for g in groups:
            cur: list[str] = []
            cur_len = 0
            for s in g:
                added_len = len(s) + (1 if cur else 0)
                if cur and cur_len + added_len > self.max_chars:
                    sized.append(cur)
                    cur = []
                    cur_len = 0
                cur.append(s)
                cur_len += len(s) + (1 if len(cur) > 1 else 0)
            if cur:
                sized.append(cur)

        # 2) merge undersized groups into neighbours (without exceeding max)
        merged: list[list[str]] = []
        for g in sized:
            if merged and _chars(merged[-1]) < self.min_chars and _chars(merged[-1] + g) <= self.max_chars:
                merged[-1] = merged[-1] + g
            else:
                merged.append(g)
        if len(merged) > 1 and _chars(merged[-1]) < self.min_chars and _chars(merged[-2] + merged[-1]) <= self.max_chars:
            merged[-2] = merged[-2] + merged.pop()
        return merged

    def _render(self, groups: list[list[str]]) -> list[str]:
        chunks = []
        for i, g in enumerate(groups):
            prefix = groups[i - 1][-self.overlap :] if (i > 0 and self.overlap > 0) else []
            chunks.append(" ".join(prefix + g))
        return chunks


CHUNKING_STRATEGIES: dict[str, type[BaseChunker]] = {
    "fixed": FixedSizeChunker,
    "recursive": RecursiveCharacterChunker,
    "sentence": SentenceChunker,
    "markdown": MarkdownChunker,
    "semantic": SemanticChunker,
}

STRATEGY_DESCRIPTIONS: dict[str, str] = {
    "fixed": "Fixed character-length windows with configurable character overlap.",
    "recursive": "Hierarchical separator splitting (paragraphs, lines, sentences, words) with overlap.",
    "sentence": "Sentence-boundary grouping with configurable sentence count and overlap.",
    "markdown": "Markdown section splitting with code-fence awareness and heading breadcrumbs.",
    "semantic": "Embedding similarity breakpoint splitting on topic shifts (requires embed_fn).",
}

_STRATEGY_KWARGS: dict[str, set[str]] = {
    "fixed": {"chunk_size", "chunk_overlap"},
    "recursive": {"chunk_size", "chunk_overlap", "separators"},
    "sentence": {"sentences_per_chunk", "sentence_overlap", "max_chunk_chars"},
    "markdown": {"max_chunk_chars", "chunk_overlap", "preserve_headings"},
    "semantic": {
        "breakpoint_percentile",
        "buffer_size",
        "min_chunk_chars",
        "max_chunk_chars",
        "overlap_sentences",
    },
}


def list_strategies() -> list[str]:
    return list(CHUNKING_STRATEGIES.keys())


def create_chunker(
    strategy: str,
    *,
    settings: Optional[Settings] = None,
    embed_fn: Optional[EmbedFn] = None,
    **overrides,
) -> BaseChunker:
    strategy_key = strategy.strip().lower()
    if strategy_key not in CHUNKING_STRATEGIES:
        raise ValueError(
            f"Unknown chunking strategy '{strategy_key}'. Choose from: {sorted(CHUNKING_STRATEGIES)}"
        )

    valid_keys = _STRATEGY_KWARGS[strategy_key]
    unexpected = sorted(set(overrides) - valid_keys)
    if unexpected:
        raise TypeError(
            f"create_chunker('{strategy_key}') got unexpected keyword argument(s): {', '.join(unexpected)}"
        )

    s = settings or Settings()
    if strategy_key == "fixed":
        params: dict = {"chunk_size": s.chunk_size, "chunk_overlap": s.chunk_overlap}
    elif strategy_key == "recursive":
        params = {"chunk_size": s.chunk_size, "chunk_overlap": s.chunk_overlap}
    elif strategy_key == "sentence":
        params = {
            "sentences_per_chunk": s.sentences_per_chunk,
            "sentence_overlap": s.sentence_overlap,
            "max_chunk_chars": s.max_chunk_chars,
        }
    elif strategy_key == "markdown":
        params = {
            "max_chunk_chars": s.max_chunk_chars,
            "chunk_overlap": min(s.chunk_overlap, max(0, s.max_chunk_chars - 1)),
            "preserve_headings": True,
        }
    else:  # "semantic"
        params = {
            "breakpoint_percentile": s.breakpoint_percentile,
            "buffer_size": s.buffer_size,
            "min_chunk_chars": s.min_chunk_chars,
            "max_chunk_chars": s.max_chunk_chars,
            "overlap_sentences": s.overlap_sentences,
        }

    params.update(overrides)

    if strategy_key == "semantic":
        if embed_fn is None:
            raise ValueError("Semantic chunking requires an embedding function (embed_fn).")
        return SemanticChunker(embed_fn, **params)

    cls = CHUNKING_STRATEGIES[strategy_key]
    return cls(**params)


@dataclass(frozen=True)
class ChunkStats:
    strategy: str
    n_chunks: int
    total_chars: int
    min_chars: int
    max_chars: int
    avg_chars: float
    median_chars: float
    chunks: list[str]


def chunk_stats(chunks: list[str], strategy: str) -> ChunkStats:
    if not chunks:
        return ChunkStats(
            strategy=strategy,
            n_chunks=0,
            total_chars=0,
            min_chars=0,
            max_chars=0,
            avg_chars=0.0,
            median_chars=0.0,
            chunks=[],
        )
    lengths = [len(c) for c in chunks]
    total = sum(lengths)
    return ChunkStats(
        strategy=strategy,
        n_chunks=len(chunks),
        total_chars=total,
        min_chars=min(lengths),
        max_chars=max(lengths),
        avg_chars=total / len(chunks),
        median_chars=float(median(lengths)),
        chunks=list(chunks),
    )


def compare_strategies(
    text: str,
    strategies: Optional[Sequence[str]] = None,
    *,
    settings: Optional[Settings] = None,
    embed_fn: Optional[EmbedFn] = None,
    **overrides,
) -> dict[str, ChunkStats]:
    s = settings or Settings()
    if strategies is None:
        selected: list[str] = ["fixed", "recursive", "sentence", "markdown"]
        if embed_fn is not None:
            selected.append("semantic")
    else:
        selected = [strat.strip().lower() for strat in strategies]

    results: dict[str, ChunkStats] = {}
    for strategy_key in selected:
        valid_keys = _STRATEGY_KWARGS.get(strategy_key)
        if valid_keys is None:
            raise ValueError(
                f"Unknown chunking strategy '{strategy_key}'. Choose from: {sorted(CHUNKING_STRATEGIES)}"
            )
        strat_overrides = {k: v for k, v in overrides.items() if k in valid_keys}

        if (
            "chunk_size" in overrides
            and strategy_key in ("sentence", "markdown", "semantic")
            and "max_chunk_chars" not in overrides
        ):
            strat_overrides["max_chunk_chars"] = overrides["chunk_size"]

        if strategy_key in ("fixed", "recursive", "markdown") and (
            "chunk_size" in overrides or "max_chunk_chars" in overrides
        ):
            effective_size = (
                strat_overrides.get("chunk_size", s.chunk_size)
                if strategy_key in ("fixed", "recursive")
                else strat_overrides.get("max_chunk_chars", s.max_chunk_chars)
            )
            effective_overlap = strat_overrides.get("chunk_overlap", s.chunk_overlap)
            if effective_size > 0 and effective_overlap >= effective_size:
                strat_overrides["chunk_overlap"] = min(effective_overlap, max(0, effective_size - 1))

        if strategy_key == "sentence" and "sentences_per_chunk" in overrides:
            eff_spc = strat_overrides["sentences_per_chunk"]
            eff_so = strat_overrides.get("sentence_overlap", s.sentence_overlap)
            if eff_spc > 0 and eff_so >= eff_spc:
                strat_overrides["sentence_overlap"] = max(0, eff_spc - 1)

        chunker = create_chunker(strategy_key, settings=s, embed_fn=embed_fn, **strat_overrides)
        chunks = chunker.split(text)
        results[strategy_key] = chunk_stats(chunks, strategy_key)
    return results
