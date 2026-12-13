"""Offline black-box unit tests for multi-strategy chunking (no API key needed).

Run:  python tests/test_chunking.py     (or: pytest tests/test_chunking.py)
"""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.chunking import (  # noqa: E402
    CHUNKING_STRATEGIES,
    STRATEGY_DESCRIPTIONS,
    BaseChunker,
    Chunker,
    ChunkStats,
    FixedSizeChunker,
    MarkdownChunker,
    RecursiveCharacterChunker,
    SemanticChunker,
    SentenceChunker,
    chunk_stats,
    compare_strategies,
    create_chunker,
    list_strategies,
    split_sentences,
)
from rag.config import Settings  # noqa: E402

DIM = 128


def fake_embed(texts: list[str]) -> np.ndarray:
    """Deterministic L2-normalized bag-of-words embedder (zero network/API calls)."""
    out = np.zeros((len(texts), DIM), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in re.findall(r"\w+", t.lower()):
            out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return out / norms


def _assert_raises(exc_type: type[BaseException], fn, *args, **kwargs) -> BaseException:
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        return exc
    except Exception as other:
        raise AssertionError(f"Expected {exc_type.__name__}, got {type(other).__name__}: {other}") from other
    raise AssertionError(f"Expected {exc_type.__name__}, but no exception was raised")


# ---------------------------------------------------------------------------
# 1. Registry, Protocols & Abstractions
# ---------------------------------------------------------------------------
def test_registry_and_protocols():
    strategies = list_strategies()
    assert strategies == list(CHUNKING_STRATEGIES.keys())
    assert set(strategies) == {"fixed", "recursive", "sentence", "markdown", "semantic"}

    for name in strategies:
        assert name in STRATEGY_DESCRIPTIONS
        assert isinstance(STRATEGY_DESCRIPTIONS[name], str) and STRATEGY_DESCRIPTIONS[name].strip()
        cls = CHUNKING_STRATEGIES[name]
        assert issubclass(cls, BaseChunker)

    instances = [
        FixedSizeChunker(),
        RecursiveCharacterChunker(),
        SentenceChunker(),
        MarkdownChunker(),
        SemanticChunker(fake_embed),
    ]
    for name, inst in zip(["fixed", "recursive", "sentence", "markdown", "semantic"], instances):
        assert isinstance(inst, BaseChunker)
        assert isinstance(inst, Chunker)
        assert inst.name == name


# ---------------------------------------------------------------------------
# 2. Universal Empty / Whitespace & Validation Contracts
# ---------------------------------------------------------------------------
def test_empty_and_whitespace_inputs():
    chunkers = [
        FixedSizeChunker(chunk_size=100, chunk_overlap=10),
        RecursiveCharacterChunker(chunk_size=100, chunk_overlap=10),
        SentenceChunker(sentences_per_chunk=3, sentence_overlap=1, max_chunk_chars=200),
        MarkdownChunker(max_chunk_chars=200, chunk_overlap=20),
        SemanticChunker(fake_embed, min_chunk_chars=50, max_chunk_chars=200),
    ]
    for ch in chunkers:
        assert ch.split("") == [], f"{ch.name} failed on empty string"
        assert ch.split("   \n\t  \r\n ") == [], f"{ch.name} failed on whitespace string"


def test_validation_errors():
    # FixedSizeChunker
    _assert_raises(ValueError, FixedSizeChunker, chunk_size=0)
    _assert_raises(ValueError, FixedSizeChunker, chunk_size=-10)
    _assert_raises(ValueError, FixedSizeChunker, chunk_size=100, chunk_overlap=-1)
    _assert_raises(ValueError, FixedSizeChunker, chunk_size=100, chunk_overlap=100)
    _assert_raises(ValueError, FixedSizeChunker, chunk_size=100, chunk_overlap=150)

    # RecursiveCharacterChunker
    _assert_raises(ValueError, RecursiveCharacterChunker, chunk_size=0)
    _assert_raises(ValueError, RecursiveCharacterChunker, chunk_size=-5)
    _assert_raises(ValueError, RecursiveCharacterChunker, chunk_size=80, chunk_overlap=-1)
    _assert_raises(ValueError, RecursiveCharacterChunker, chunk_size=80, chunk_overlap=80)
    _assert_raises(ValueError, RecursiveCharacterChunker, chunk_size=80, chunk_overlap=120)

    # SentenceChunker
    _assert_raises(ValueError, SentenceChunker, sentences_per_chunk=0)
    _assert_raises(ValueError, SentenceChunker, sentences_per_chunk=-2)
    _assert_raises(ValueError, SentenceChunker, sentences_per_chunk=3, sentence_overlap=-1)
    _assert_raises(ValueError, SentenceChunker, sentences_per_chunk=3, sentence_overlap=3)
    _assert_raises(ValueError, SentenceChunker, sentences_per_chunk=3, sentence_overlap=5)
    _assert_raises(ValueError, SentenceChunker, sentences_per_chunk=3, sentence_overlap=1, max_chunk_chars=0)
    _assert_raises(ValueError, SentenceChunker, sentences_per_chunk=3, sentence_overlap=1, max_chunk_chars=-1)

    # MarkdownChunker
    _assert_raises(ValueError, MarkdownChunker, max_chunk_chars=0)
    _assert_raises(ValueError, MarkdownChunker, max_chunk_chars=-20)
    _assert_raises(ValueError, MarkdownChunker, max_chunk_chars=100, chunk_overlap=-1)
    _assert_raises(ValueError, MarkdownChunker, max_chunk_chars=100, chunk_overlap=100)
    _assert_raises(ValueError, MarkdownChunker, max_chunk_chars=100, chunk_overlap=200)

    # Factory validation
    _assert_raises(ValueError, create_chunker, "nonexistent_strategy")
    _assert_raises(ValueError, create_chunker, "")
    _assert_raises(ValueError, create_chunker, "semantic")  # embed_fn is None

    # Unexpected kwargs must raise TypeError (prevent silent typos)
    _assert_raises(TypeError, create_chunker, "fixed", sentences_per_chunk=3)
    _assert_raises(TypeError, create_chunker, "recursive", preserve_headings=True)
    _assert_raises(TypeError, create_chunker, "sentence", chunk_size=100)
    _assert_raises(TypeError, create_chunker, "markdown", separators=(",",))
    _assert_raises(TypeError, create_chunker, "semantic", embed_fn=fake_embed, chunk_size=100)


# ---------------------------------------------------------------------------
# 3. FixedSizeChunker
# ---------------------------------------------------------------------------
def test_fixed_size_chunker():
    # Short text <= chunk_size -> 1 chunk
    ch = FixedSizeChunker(chunk_size=50, chunk_overlap=10)
    short = "  Short single chunk text.  "
    assert ch.split(short) == ["Short single chunk text."]

    exact = "x" * 50
    assert ch.split(exact) == [exact]

    # Overlap continuity & full coverage without dropping tail characters
    alphabet_stream = "".join(f"[{i:03d}]" for i in range(40))  # 200 chars, no spaces
    ch2 = FixedSizeChunker(chunk_size=40, chunk_overlap=10)
    chunks = ch2.split(alphabet_stream)
    assert len(chunks) >= 5
    for c in chunks:
        assert 1 <= len(c) <= 40
        assert c.strip() == c

    # Consecutive chunks overlap by exactly 10 chars when no whitespace trimming occurs
    for prev_c, next_c in zip(chunks, chunks[1:]):
        assert prev_c[-10:] == next_c[:10], (prev_c, next_c)

    # Start and tail are fully preserved
    assert chunks[0].startswith("[000]")
    assert chunks[-1].endswith("[039]")

    # Determinism & zero overlap
    ch_zero = FixedSizeChunker(chunk_size=25, chunk_overlap=0)
    text = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcdefghijklmnopqrstuvwxyz"
    chunks_zero = ch_zero.split(text)
    assert chunks_zero == ch_zero.split(text)
    assert "".join(chunks_zero) == text
    assert all(1 <= len(c) <= 25 for c in chunks_zero)


# ---------------------------------------------------------------------------
# 4. RecursiveCharacterChunker
# ---------------------------------------------------------------------------
def test_recursive_character_chunker():
    # Separator hierarchy: paragraph breaks ("\n\n") preferred when fitting chunk_size
    p1 = "Paragraph one talks about retrieval. It stays concise."
    p2 = "Paragraph two explains indexing. It also fits neatly."
    p3 = "Paragraph three covers evaluation. Short and clear."
    text = f"{p1}\n\n{p2}\n\n{p3}"

    ch = RecursiveCharacterChunker(chunk_size=75, chunk_overlap=0)
    chunks = ch.split(text)
    assert chunks == [p1, p2, p3]

    # Unbroken long token fallback ("a" * 2500)
    long_token = "a" * 2500
    ch_long = RecursiveCharacterChunker(chunk_size=200, chunk_overlap=25)
    long_chunks = ch_long.split(long_token)
    assert len(long_chunks) >= 13
    for c in long_chunks:
        assert 1 <= len(c) <= 200
        assert set(c) == {"a"}
    assert sum(len(c) for c in long_chunks) >= 2500

    # Custom separators WITHOUT "" fallback must still enforce <= chunk_size
    ch_custom = RecursiveCharacterChunker(chunk_size=60, chunk_overlap=10, separators=("|", ","))
    mixed = "alpha,beta|" + ("x" * 175) + "|gamma,delta"
    custom_chunks = ch_custom.split(mixed)
    assert len(custom_chunks) >= 4
    for c in custom_chunks:
        assert bool(c.strip())
        assert 1 <= len(c) <= 60
    joined = "".join(custom_chunks)
    assert "alpha" in joined and "delta" in joined

    # Short text returns single trimmed chunk
    assert ch_custom.split("  fits easily  ") == ["fits easily"]

    # Mixed overlap boundary where next_piece == chunk_size must not exceed chunk_size
    edge_text = "word " * 10 + ("Q" * 50) + " tail"
    ch_edge = RecursiveCharacterChunker(chunk_size=50, chunk_overlap=15)
    edge_chunks = ch_edge.split(edge_text)
    assert all(1 <= len(c) <= 50 for c in edge_chunks)
    assert any("Q" * 50 in c for c in edge_chunks)


# ---------------------------------------------------------------------------
# 5. SentenceChunker
# ---------------------------------------------------------------------------
def test_sentence_chunker():
    sentences = [
        "First sentence.",
        "Second sentence.",
        "Third sentence.",
        "Fourth sentence.",
        "Fifth sentence.",
    ]
    text = " ".join(sentences)

    # sentences_per_chunk=3, sentence_overlap=1 -> [S1, S2, S3], [S3, S4, S5]
    ch = SentenceChunker(sentences_per_chunk=3, sentence_overlap=1, max_chunk_chars=500)
    chunks = ch.split(text)
    assert len(chunks) == 2
    assert chunks[0] == "First sentence. Second sentence. Third sentence."
    assert chunks[1] == "Third sentence. Fourth sentence. Fifth sentence."

    # No redundant trailing overlap-only chunk for various counts/overlaps
    for count in (4, 5, 6, 7):
        sample = " ".join(f"Sentence number {i}." for i in range(1, count + 1))
        for spc, ov in ((3, 1), (3, 2), (4, 2)):
            ch_var = SentenceChunker(sentences_per_chunk=spc, sentence_overlap=ov, max_chunk_chars=500)
            out = ch_var.split(sample)
            assert out
            assert f"Sentence number {count}." in out[-1]
            if len(out) >= 2:
                assert not out[-2].endswith(out[-1]), (
                    f"Redundant trailing overlap-only chunk emitted for count={count}, spc={spc}, ov={ov}: {out}"
                )

    # max_chunk_chars cap splits earlier than sentences_per_chunk
    ch_cap = SentenceChunker(sentences_per_chunk=5, sentence_overlap=1, max_chunk_chars=40)
    capped_chunks = ch_cap.split(text)
    assert len(capped_chunks) >= 3
    for c in capped_chunks:
        assert 1 <= len(c) <= 40

    # Oversized single sentence (both spaced and unspaced)
    oversized_spaced = " ".join(["longword"] * 40) + "."
    oversized_unspaced = "Z" * 260 + "."
    ch_over = SentenceChunker(sentences_per_chunk=3, sentence_overlap=1, max_chunk_chars=80)
    for txt in (oversized_spaced, oversized_unspaced):
        over_chunks = ch_over.split(txt)
        assert len(over_chunks) >= 3
        for c in over_chunks:
            assert 1 <= len(c) <= 80


# ---------------------------------------------------------------------------
# 6. MarkdownChunker
# ---------------------------------------------------------------------------
def test_markdown_chunker():
    # Heading breadcrumb preservation across split subsections
    md_doc = (
        "# Architecture\n"
        "## Ingestion\n"
        + " ".join(f"Ingestion detail sentence {i}." for i in range(1, 20))
        + "\n\n## Retrieval\n"
        + "Retrieval uses hybrid dense and BM25 scoring."
    )
    ch = MarkdownChunker(max_chunk_chars=180, chunk_overlap=20, preserve_headings=True)
    chunks = ch.split(md_doc)
    assert len(chunks) >= 4
    for c in chunks:
        assert 1 <= len(c) <= 180
        assert c.strip()

    ingestion_chunks = [c for c in chunks if "Ingestion detail sentence" in c]
    assert len(ingestion_chunks) >= 2
    for c in ingestion_chunks:
        assert "# Architecture" in c and "## Ingestion" in c, f"Missing breadcrumb in: {c!r}"

    retrieval_chunks = [c for c in chunks if "Retrieval uses hybrid" in c]
    assert len(retrieval_chunks) == 1
    assert "# Architecture" in retrieval_chunks[0] and "## Retrieval" in retrieval_chunks[0]

    # Consecutive headings without body (# H1\n## H2\nBody) must NOT emit empty # H1 chunk
    consec = "# H1\n## H2\nBody paragraph under H2."
    consec_chunks = MarkdownChunker(max_chunk_chars=300, chunk_overlap=20).split(consec)
    assert len(consec_chunks) == 1
    assert "# H1" in consec_chunks[0]
    assert "## H2" in consec_chunks[0]
    assert "Body paragraph under H2." in consec_chunks[0]

    # Trailing heading-only EOF section handled cleanly without empty chunks
    trailing = "# H1\nBody text.\n\n## Trailing Heading Only"
    trailing_chunks = MarkdownChunker(max_chunk_chars=300, chunk_overlap=20).split(trailing)
    assert len(trailing_chunks) >= 1
    assert all(1 <= len(c) <= 300 and c.strip() for c in trailing_chunks)
    assert any("## Trailing Heading Only" in c for c in trailing_chunks)

    # Fenced code blocks (``` and ~~~) with '#' comments MUST NOT trigger headings
    fenced_doc = (
        "# Guide\n"
        "Intro text.\n\n"
        "```python\n"
        "# This is a Python comment, NOT a heading\n"
        "## Also a comment inside backtick fence\n"
        "x = 1\n"
        "```\n\n"
        "~~~bash\n"
        "# Shell comment inside tilde fence\n"
        "echo hi\n"
        "~~~\n\n"
        "## Real Next Section\n"
        "Actual body here."
    )
    fenced_chunks = MarkdownChunker(max_chunk_chars=500, chunk_overlap=20).split(fenced_doc)
    assert len(fenced_chunks) == 2
    assert "# This is a Python comment, NOT a heading" in fenced_chunks[0]
    assert "# Shell comment inside tilde fence" in fenced_chunks[0]
    assert "# Guide" in fenced_chunks[1] and "## Real Next Section" in fenced_chunks[1]
    assert "# This is a Python comment" not in fenced_chunks[1]

    # Headingless fallback
    plain = ("Plain sentence without markdown headings. " * 12).strip()
    plain_chunks = MarkdownChunker(max_chunk_chars=120, chunk_overlap=15).split(plain)
    assert len(plain_chunks) >= 3
    assert all(1 <= len(c) <= 120 for c in plain_chunks)

    # preserve_headings=False
    no_bc = MarkdownChunker(max_chunk_chars=120, chunk_overlap=10, preserve_headings=False).split(md_doc)
    assert len(no_bc) >= 3
    assert all(1 <= len(c) <= 120 for c in no_bc)

    # Small max_chunk_chars (< 100) strict bound invariant even with deep/long headings
    tight_md = (
        "# Very Long Top Level Heading Title For Testing Bounds\n"
        "## Very Long Second Level Subheading Title For Testing\n"
        "### Third Level\n"
        + ("Word " * 40)
    )
    for limit in (60, 35, 15):
        tight_chunks = MarkdownChunker(max_chunk_chars=limit, chunk_overlap=min(5, limit - 1)).split(tight_md)
        assert tight_chunks
        for c in tight_chunks:
            assert 1 <= len(c) <= limit, f"Exceeded max_chunk_chars={limit}: len={len(c)} ({c!r})"


# ---------------------------------------------------------------------------
# 7. SemanticChunker & split_sentences (Backward Compatibility)
# ---------------------------------------------------------------------------
def test_semantic_chunker_and_split_sentences():
    # split_sentences basic & hard-split
    sents = split_sentences("One. Two!\n\nThree? " + ("W" * 120), max_chars=50)
    assert sents[0] == "One."
    assert sents[1] == "Two!"
    assert sents[2] == "Three?"
    assert all(1 <= len(s) <= 50 for s in sents)
    assert split_sentences("   \n\n  ") == []

    # SemanticChunker backward compatibility
    cats = " ".join(["Cats purr softly. Kittens chase yarn and cats nap. A cat grooms fur."] * 3)
    cars = " ".join(["Engines burn fuel. Cars need tyres and fuel. Pistons move fast."] * 3)
    ch = SemanticChunker(
        fake_embed,
        breakpoint_percentile=85.0,
        buffer_size=1,
        min_chunk_chars=50,
        max_chunk_chars=1800,
        overlap_sentences=0,
    )
    assert ch.name == "semantic"
    assert isinstance(ch, BaseChunker)
    chunks = ch.split(cats + " " + cars)
    assert len(chunks) >= 2
    assert all(c.strip() and len(c) <= 1800 for c in chunks)

    # Short text (< 3 sentences)
    assert ch.split("One short sentence. Two short sentence.") == ["One short sentence. Two short sentence."]


# ---------------------------------------------------------------------------
# 8. create_chunker Factory & Settings Mapping
# ---------------------------------------------------------------------------
def test_create_chunker_and_settings_mapping():
    s = Settings(
        chunk_strategy="recursive",
        chunk_size=333,
        chunk_overlap=33,
        sentences_per_chunk=4,
        sentence_overlap=1,
        min_chunk_chars=111,
        max_chunk_chars=444,
        breakpoint_percentile=88.0,
        buffer_size=2,
        overlap_sentences=0,
    )

    fixed = create_chunker("  FIXED ", settings=s)
    assert isinstance(fixed, FixedSizeChunker)
    fixed_out = fixed.split("x" * 500)
    assert len(fixed_out) >= 2 and all(1 <= len(c) <= 333 for c in fixed_out)

    rec = create_chunker("Recursive", settings=s, chunk_size=222)
    assert isinstance(rec, RecursiveCharacterChunker)
    rec_out = rec.split("x" * 500)
    assert len(rec_out) >= 3 and all(1 <= len(c) <= 222 for c in rec_out)

    sent = create_chunker("sentence", settings=s)
    assert isinstance(sent, SentenceChunker)
    sent_out = sent.split(" ".join(f"Sentence {i}." for i in range(10)))
    assert len(sent_out) >= 3 and all(1 <= len(c) <= 444 for c in sent_out)

    # Markdown clamps s.chunk_overlap safely when s.chunk_overlap >= s.max_chunk_chars
    tight_s = Settings(chunk_overlap=500, max_chunk_chars=200)
    md = create_chunker("markdown", settings=tight_s)
    assert isinstance(md, MarkdownChunker)
    md_out = md.split("# Heading\n\n" + ("word " * 100))
    assert len(md_out) >= 3 and all(1 <= len(c) <= 200 for c in md_out)

    sem = create_chunker("semantic", settings=s, embed_fn=fake_embed)
    assert isinstance(sem, SemanticChunker)
    sem_out = sem.split("One sentence. Two sentence.")
    assert sem_out == ["One sentence. Two sentence."]


# ---------------------------------------------------------------------------
# 9. chunk_stats & compare_strategies
# ---------------------------------------------------------------------------
def test_chunk_stats_and_compare_strategies():
    empty = chunk_stats([], "fixed")
    assert empty == ChunkStats(
        strategy="fixed",
        n_chunks=0,
        total_chars=0,
        min_chars=0,
        max_chars=0,
        avg_chars=0.0,
        median_chars=0.0,
        chunks=[],
    )

    stats = chunk_stats(["ab", "abcd", "abcdef"], "recursive")
    assert stats.strategy == "recursive"
    assert stats.n_chunks == 3
    assert stats.total_chars == 12
    assert stats.min_chars == 2
    assert stats.max_chars == 6
    assert stats.avg_chars == 4.0
    assert stats.median_chars == 4.0
    assert stats.chunks == ["ab", "abcd", "abcdef"]

    sample_doc = (
        "# Overview\n"
        "Retrieval-augmented generation grounds LLM responses in external documents.\n\n"
        "## Chunking\n"
        + " ".join(f"Chunking sentence {i} explains trade-offs in retrieval precision." for i in range(1, 18))
        + "\n\n## Evaluation\n"
        + " ".join(f"Evaluation metric {i} measures recall and groundedness." for i in range(1, 12))
    )

    # Without embed_fn -> 4 offline strategies
    res_offline = compare_strategies(sample_doc)
    assert set(res_offline.keys()) == {"fixed", "recursive", "sentence", "markdown"}
    for strat, st in res_offline.items():
        assert isinstance(st, ChunkStats)
        assert st.strategy == strat
        assert st.n_chunks == len(st.chunks) >= 1
        assert st.total_chars == sum(len(c) for c in st.chunks)
        assert st.min_chars == min(len(c) for c in st.chunks)
        assert st.max_chars == max(len(c) for c in st.chunks)

    # With embed_fn -> includes semantic
    res_all = compare_strategies(sample_doc, embed_fn=fake_embed, chunk_size=500, chunk_overlap=50)
    assert set(res_all.keys()) == {"fixed", "recursive", "sentence", "markdown", "semantic"}
    for strat in ("fixed", "recursive", "sentence", "markdown"):
        assert res_all[strat].max_chars <= 500

    # Small chunk_size=150 (< default chunk_overlap=200) must auto-clamp and succeed seamlessly
    res_small = compare_strategies(sample_doc, chunk_size=150)
    assert set(res_small.keys()) == {"fixed", "recursive", "sentence", "markdown"}
    for strat, st in res_small.items():
        assert st.n_chunks >= 3
        assert st.max_chars <= 150, f"{strat} exceeded chunk_size=150: max_chars={st.max_chars}"


# ---------------------------------------------------------------------------
# 10. Boundary & Regression Cases
# ---------------------------------------------------------------------------
def test_fixed_chunk_size_one_and_whitespace_slice_skipping():
    # chunk_size=1, chunk_overlap=0 skips whitespace-only slices
    ch_one = FixedSizeChunker(chunk_size=1, chunk_overlap=0)
    assert ch_one.split("a b") == ["a", "b"]

    # Intermediate whitespace-only window is skipped without emitting empty chunks
    ch_ws = FixedSizeChunker(chunk_size=10, chunk_overlap=0)
    spaced = "start" + (" " * 20) + "end"
    out = ch_ws.split(spaced)
    assert out == ["start", "end"]
    assert all(1 <= len(c) <= 10 and c.strip() for c in out)


def test_recursive_adjacent_separators():
    text = "Alpha.\n\n\n\nBeta.\n\n\n\nGamma."
    ch = RecursiveCharacterChunker(chunk_size=10, chunk_overlap=0)
    chunks = ch.split(text)
    assert chunks == ["Alpha.", "Beta.", "Gamma."]
    assert all(1 <= len(c) <= 10 and c.strip() for c in chunks)


def test_sentence_exact_boundary_and_single_sentence_chunks():
    # Exact sentences_per_chunk boundary with sentence_overlap = sentences_per_chunk - 1
    ch_exact = SentenceChunker(sentences_per_chunk=3, sentence_overlap=2, max_chunk_chars=500)
    assert ch_exact.split("S1. S2. S3.") == ["S1. S2. S3."]
    assert ch_exact.split("S1. S2. S3. S4.") == ["S1. S2. S3.", "S2. S3. S4."]

    # sentences_per_chunk=1, sentence_overlap=0
    ch_single = SentenceChunker(sentences_per_chunk=1, sentence_overlap=0, max_chunk_chars=500)
    assert ch_single.split("S1. S2. S3.") == ["S1.", "S2.", "S3."]


def test_markdown_nested_fences_crlf_and_tiny_bounds():
    # Nested ~~~~ inside ``` fence must NOT close outer ``` fence
    nested_doc = (
        "# Outer\n"
        "```markdown\n"
        "~~~~\n"
        "# Inside nested tilde fence\n"
        "~~~~\n"
        "```\n"
        "## After\n"
        "Body"
    )
    nested_chunks = MarkdownChunker(max_chunk_chars=500, chunk_overlap=20).split(nested_doc)
    assert len(nested_chunks) == 2
    assert "# Inside nested tilde fence" in nested_chunks[0]
    assert "# Outer" in nested_chunks[1] and "## After" in nested_chunks[1]
    assert "# Inside nested tilde fence" not in nested_chunks[1]

    # Deep consecutive headings (# A\n## B\n### C\nBody) emit 1 chunk with full breadcrumb
    deep = "# A\n## B\n### C\nBody"
    deep_chunks = MarkdownChunker(max_chunk_chars=300, chunk_overlap=20).split(deep)
    assert len(deep_chunks) == 1
    assert "# A" in deep_chunks[0] and "## B" in deep_chunks[0] and "### C" in deep_chunks[0]
    assert "Body" in deep_chunks[0]

    # Tiny max_chunk_chars in (10, 4, 1) with huge breadcrumbs
    huge_bc_doc = (
        "# Extremely Long Top Level Heading Exceeding All Small Bounds\n"
        "## Extremely Long Second Level Subheading Exceeding Bounds\n"
        "Body words here."
    )
    for limit in (10, 4, 1):
        tiny_chunks = MarkdownChunker(max_chunk_chars=limit, chunk_overlap=0).split(huge_bc_doc)
        assert tiny_chunks
        for c in tiny_chunks:
            assert 1 <= len(c) <= limit and c.strip(), f"limit={limit} violated by {c!r}"

    # CRLF (\r\n) line endings
    crlf_doc = "# H1\r\n## H2\r\nFirst line.\r\n\r\n```py\r\n# comment\r\n```\r\n\r\n## H3\r\nSecond."
    crlf_chunks = MarkdownChunker(max_chunk_chars=500, chunk_overlap=20).split(crlf_doc)
    assert len(crlf_chunks) == 2
    assert "# comment" in crlf_chunks[0]
    assert "# H1" in crlf_chunks[1] and "## H3" in crlf_chunks[1]


def test_compare_strategies_heterogeneous_overrides():
    doc = (
        "# Section One\n"
        + " ".join(f"Sentence {i} discusses chunking strategies and overlap clamping." for i in range(1, 15))
        + "\n\n## Section Two\n"
        + " ".join(f"Sentence {i} covers semantic similarity and embeddings." for i in range(1, 15))
    )
    overrides = dict(
        chunk_size=50,
        chunk_overlap=200,
        sentences_per_chunk=2,
        sentence_overlap=4,
        breakpoint_percentile=80,
    )

    res_no_sem = compare_strategies(doc, **overrides)
    assert set(res_no_sem.keys()) == {"fixed", "recursive", "sentence", "markdown"}
    for strat, st in res_no_sem.items():
        assert st.n_chunks >= 5
        assert st.max_chars <= 50, f"{strat} exceeded chunk_size=50: max_chars={st.max_chars}"

    res_with_sem = compare_strategies(doc, embed_fn=fake_embed, **overrides)
    assert set(res_with_sem.keys()) == {"fixed", "recursive", "sentence", "markdown", "semantic"}
    assert res_with_sem["semantic"].n_chunks >= 1


if __name__ == "__main__":
    tests = [fn for name, fn in list(globals().items()) if name.startswith("test_") and callable(fn)]
    for test_fn in tests:
        test_fn()
    print(f"All {len(tests)} chunking unit tests passed [OK]")
