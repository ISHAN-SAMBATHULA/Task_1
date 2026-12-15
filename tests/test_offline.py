"""Offline smoke & integration tests (no API key needed): uses a deterministic fake embedder and mocks.
Run:  python tests/test_offline.py     (or: pytest tests)"""
import contextlib
import hashlib
import io
import json
import os
import re
import sqlite3
import sys
import tempfile
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ingest  # noqa: E402
from rag.chunking import SemanticChunker  # noqa: E402
from rag.config import Settings  # noqa: E402
from rag.gemini_client import (  # noqa: E402
    GeminiClient,
    OpenAICompatibleClient,
    SparkClient,
    create_client,
    redact_secrets,
    validate_base_url,
)
from rag.loaders import load_file, safe_resolve_under, sanitize_filename  # noqa: E402
from rag.pipeline import IngestionPipeline, RAGPipeline  # noqa: E402
from rag.store import VectorStore  # noqa: E402

DIM = 128
SAMPLE_MD = Path(__file__).resolve().parent.parent / "data/sample/rag_overview.md"


class FakeClient:
    """Hashed bag-of-words embeddings: similar vocab -> similar vectors."""
    dim = DIM

    def embed(self, texts, task_type="RETRIEVAL_DOCUMENT", progress=None):
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"\w+", t.lower()):
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1
        n = np.linalg.norm(out, axis=1, keepdims=True)
        n[n == 0] = 1
        return out / n

    def generate(self, prompt, system=None, temperature=0.0):
        return "fake"

    def generate_stream(self, prompt, system=None, temperature=0.2):
        yield "fake answer [1]"


def make_settings(tmp: Path) -> Settings:
    return replace(Settings.from_env(), data_dir=tmp, embed_dim=DIM, min_chunk_chars=100, max_chunk_chars=600)


def _assert_raises(exc_type: type[BaseException], fn, *args, **kwargs) -> BaseException:
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        return exc
    except Exception as other:
        raise AssertionError(f"Expected {exc_type.__name__}, got {type(other).__name__}: {other}") from other
    raise AssertionError(f"Expected {exc_type.__name__}, but no exception was raised")


# ---------------------------------------------------------------------------
# Existing baseline tests (preserved intact)
# ---------------------------------------------------------------------------
def test_chunker_splits_on_topic_shift():
    cats = " ".join(["Cats purr and meow. Kittens chase yarn and cats sleep. A cat grooms its fur."] * 3)
    cars = " ".join(["Engines burn fuel. Cars need tyres and fuel. A car engine has pistons."] * 3)
    ch = SemanticChunker(FakeClient().embed, breakpoint_percentile=85, min_chunk_chars=50, max_chunk_chars=2000, overlap_sentences=0)
    chunks = ch.split(cats + " " + cars)
    assert len(chunks) >= 2, chunks
    assert all(len(c) <= 2000 for c in chunks)


def test_end_to_end_persistence_and_hybrid():
    with tempfile.TemporaryDirectory() as d:
        s = make_settings(Path(d))
        client = FakeClient()
        store = VectorStore(s.index_dir, DIM)
        store2 = None
        store3 = None
        try:
            ing = IngestionPipeline(store, client, s)

            res = ing.ingest_path(Path(__file__).resolve().parent.parent / "data/sample/rag_overview.md", progress=lambda *_: None)
            assert res.status == "ingested" and res.n_chunks >= 2
            assert ing.ingest_path(Path(__file__).resolve().parent.parent / "data/sample/rag_overview.md").status == "skipped"

            # --- persistence: brand-new store object reads the same data from disk
            n = store.stats()["chunks"]
            store2 = VectorStore(s.index_dir, DIM)
            assert store2.stats() == store.stats() and store2.index.ntotal == n

            # --- auto-rebuild when the FAISS file is lost
            store2.index_path.unlink()
            store3 = VectorStore(s.index_dir, DIM)
            assert store3.index.ntotal == n

            # --- hybrid retrieval
            rag = RAGPipeline(store3, client, s)
            hits = rag.retrieve("Reciprocal Rank Fusion", top_k=3)
            assert hits and any("Reciprocal Rank Fusion" in h.chunk.text for h in hits)
            assert any(h.bm25_rank for h in hits) and any(h.dense_rank for h in hits)
            for fusion in ("rrf", "weighted"):
                for alpha in (0.0, 0.5, 1.0):
                    assert rag.retrieve("FAISS index on disk", top_k=3, alpha=alpha, fusion=fusion)
            assert "".join(rag.stream_answer("q", hits)).startswith("fake")

            # --- delete
            assert store3.delete_document("rag_overview.md")
            assert store3.stats()["chunks"] == 0 and store3.index.ntotal == 0
            assert rag.retrieve("anything") == []
        finally:
            if store3 is not None:
                store3.close()
            if store2 is not None:
                store2.close()
            store.close()


# ---------------------------------------------------------------------------
# Multi-strategy ingestion, retrieval & re-ingestion
# ---------------------------------------------------------------------------
def test_multi_strategy_ingestion_and_retrieval():
    strategies = ("fixed", "recursive", "sentence", "markdown", "semantic")
    for strat in strategies:
        with tempfile.TemporaryDirectory() as d:
            s = replace(
                make_settings(Path(d)),
                chunk_size=350,
                chunk_overlap=40,
                sentences_per_chunk=3,
                sentence_overlap=1,
            )
            client = FakeClient()
            store = VectorStore(s.index_dir, DIM)
            try:
                ing = IngestionPipeline(store, client, s)
                doc_name = f"rag_{strat}.md"
                res = ing.ingest_path(SAMPLE_MD, name=doc_name, strategy=strat)
                assert res.status == "ingested"
                assert res.strategy == strat
                assert res.n_chunks >= 1

                doc = store.get_document(doc_name)
                assert doc is not None
                assert doc["chunk_strategy"] == strat
                params = json.loads(doc["chunk_params"])
                assert isinstance(params, dict) and params

                docs = store.list_documents()
                assert len(docs) == 1 and docs[0]["chunk_strategy"] == strat

                rag = RAGPipeline(store, client, s)
                hits = rag.retrieve("Reciprocal Rank Fusion", top_k=3)
                assert hits and any("Reciprocal Rank Fusion" in h.chunk.text for h in hits)
            finally:
                store.conn.close()


def test_strategy_change_triggers_reingestion():
    with tempfile.TemporaryDirectory() as d:
        s = replace(make_settings(Path(d)), chunk_size=300, chunk_overlap=40)
        client = FakeClient()
        store = VectorStore(s.index_dir, DIM)
        try:
            ing = IngestionPipeline(store, client, s)

            r1 = ing.ingest_path(SAMPLE_MD, strategy="fixed")
            assert r1.status == "ingested" and r1.strategy == "fixed"
            assert store.get_document("rag_overview.md")["chunk_strategy"] == "fixed"

            # Same file + same strategy -> skipped
            r2 = ing.ingest_path(SAMPLE_MD, strategy="fixed")
            assert r2.status == "skipped" and r2.strategy == "fixed"

            # Same file (unchanged SHA-256) + different strategy -> re-ingests automatically
            r3 = ing.ingest_path(SAMPLE_MD, strategy="markdown")
            assert r3.status == "ingested" and r3.strategy == "markdown"
            assert store.stats()["documents"] == 1
            doc = store.get_document("rag_overview.md")
            assert doc["chunk_strategy"] == "markdown"
        finally:
            store.conn.close()


# ---------------------------------------------------------------------------
# Legacy SQLite migration
# ---------------------------------------------------------------------------
def test_legacy_sqlite_migration():
    with tempfile.TemporaryDirectory() as d:
        index_dir = Path(d) / "index"
        index_dir.mkdir(parents=True, exist_ok=True)
        db_path = index_dir / "chunks.db"

        vec = np.zeros(DIM, dtype=np.float32)
        vec[0] = 1.0

        raw = sqlite3.connect(db_path)
        raw.executescript(
            """
            CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE documents(
                doc_id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                sha256 TEXT NOT NULL,
                n_chunks INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE chunks(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id INTEGER NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                chunk_idx INTEGER NOT NULL,
                page INTEGER,
                text TEXT NOT NULL,
                embedding BLOB NOT NULL
            );
            """
        )
        raw.execute("INSERT INTO meta VALUES('dim', ?)", (str(DIM),))
        cur = raw.execute(
            "INSERT INTO documents(name, sha256, n_chunks, created_at) VALUES(?,?,?,?)",
            ("legacy.txt", "deadbeef", 1, "2025-01-01T00:00:00+00:00"),
        )
        legacy_doc_id = cur.lastrowid
        raw.execute(
            "INSERT INTO chunks(doc_id, chunk_idx, page, text, embedding) VALUES(?,?,?,?,?)",
            (legacy_doc_id, 0, None, "Legacy persisted chunk text.", vec.tobytes()),
        )
        raw.commit()
        raw.close()

        store = VectorStore(index_dir, DIM)
        try:
            cols = {r["name"] for r in store.conn.execute("PRAGMA table_info(documents)").fetchall()}
            assert "chunk_strategy" in cols
            assert "chunk_params" in cols

            doc = store.get_document("legacy.txt")
            assert doc is not None
            assert doc["chunk_strategy"] == "semantic"
            assert doc["chunk_params"] == "{}"

            assert store.stats() == {"documents": 1, "chunks": 1, "vectors": 1, "dim": DIM}
            hits = store.search(vec, k=1)
            assert len(hits) == 1
            chunks = store.get_chunks([hits[0][0]])
            assert chunks[hits[0][0]].text == "Legacy persisted chunk text."

            # Rebuild & new multi-strategy write succeed on migrated DB
            rebuilt = store.rebuild_index()
            assert rebuilt.ntotal == 1

            vec2 = np.zeros(DIM, dtype=np.float32)
            vec2[1] = 1.0
            store.add_document(
                "new_doc.md",
                "cafebabe",
                [{"text": "New markdown chunk.", "page": None, "chunk_idx": 0}],
                vec2.reshape(1, DIM),
                chunk_strategy="markdown",
                chunk_params={"max_chunk_chars": 500},
            )
            new_doc = store.get_document("new_doc.md")
            assert new_doc["chunk_strategy"] == "markdown"
            assert json.loads(new_doc["chunk_params"]) == {"max_chunk_chars": 500}
            assert store.stats() == {"documents": 2, "chunks": 2, "vectors": 2, "dim": DIM}
            assert store.delete_document("legacy.txt")
            assert store.stats()["documents"] == 1
        finally:
            store.conn.close()


# ---------------------------------------------------------------------------
# Offline dry-run, preview_path & compare_path (store=None, client=None)
# ---------------------------------------------------------------------------
def test_offline_dry_run_preview_and_compare():
    with tempfile.TemporaryDirectory() as d:
        s = make_settings(Path(d))
        ing = IngestionPipeline(None, None, s)

        dry = ing.ingest_path(SAMPLE_MD, strategy="recursive", dry_run=True, chunk_size=250, chunk_overlap=30)
        assert dry.status == "dry_run"
        assert dry.strategy == "recursive"
        assert dry.n_chunks >= 2
        assert len(dry.chunks) == dry.n_chunks
        assert all(1 <= len(c) <= 250 for c in dry.chunks)

        preview = ing.preview_path(SAMPLE_MD, strategy="markdown", max_chunk_chars=250)
        assert len(preview) >= 2
        for idx, item in enumerate(preview):
            assert item["chunk_idx"] == idx
            assert item["strategy"] == "markdown"
            assert 1 <= len(item["text"]) <= 250

        cmp_res = ing.compare_path(SAMPLE_MD, chunk_size=300)
        assert set(cmp_res.keys()) == {"fixed", "recursive", "sentence", "markdown"}
        for st in cmp_res.values():
            assert st.n_chunks >= 1
            assert st.max_chars <= 300

        # Zero SQLite/FAISS side effects
        assert not s.index_dir.exists()

        # Guardrails when store or client is missing
        _assert_raises(ValueError, ing.ingest_path, SAMPLE_MD, strategy="fixed", dry_run=False)
        _assert_raises(ValueError, ing.ingest_path, SAMPLE_MD, strategy="semantic", dry_run=True)


# ---------------------------------------------------------------------------
# Settings.from_env() & key helpers
# ---------------------------------------------------------------------------
def test_settings_from_env_and_key_helpers():
    managed_keys = {
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "GEMINI_EMBED_MODEL",
        "GEMINI_GEN_MODEL",
        "EMBED_DIM",
        "EMBED_BATCH_SIZE",
        "EMBED_MIN_INTERVAL",
        "MAX_RETRIES",
        "LLM_PROVIDER",
        "SPARK_API_KEY",
        "OPENAI_API_KEY",
        "SPARK_BASE_URL",
        "OPENAI_BASE_URL",
        "SPARK_MODEL",
        "OPENAI_MODEL",
        "SPARK_EMBED_MODEL",
        "DATA_DIR",
        "CHUNK_STRATEGY",
        "CHUNK_SIZE",
        "CHUNK_OVERLAP",
        "SENTENCES_PER_CHUNK",
        "SENTENCE_OVERLAP",
        "BREAKPOINT_PERCENTILE",
        "BUFFER_SIZE",
        "MIN_CHUNK_CHARS",
        "MAX_CHUNK_CHARS",
        "OVERLAP_SENTENCES",
    }
    base_env = {k: v for k, v in os.environ.items() if k not in managed_keys}

    # Defaults + empty env var fallback
    empty_env = dict(
        base_env,
        CHUNK_SIZE="",
        CHUNK_OVERLAP="",
        EMBED_DIM="",
        BREAKPOINT_PERCENTILE="",
        CHUNK_STRATEGY="",
        LLM_PROVIDER="",
    )
    with patch.dict(os.environ, empty_env, clear=True):
        s_def = Settings.from_env()
        assert s_def.llm_provider == "gemini"
        assert s_def.gen_model == "gemini-3.5-flash"
        assert s_def.chunk_strategy == "semantic"
        assert s_def.chunk_size == 1000
        assert s_def.chunk_overlap == 200
        assert s_def.embed_dim == 768
        assert s_def.breakpoint_percentile == 90.0
        assert not s_def.has_generation_key()
        assert not s_def.has_embedding_key()

    # Spark + Gemini Flash overrides
    spark_env = dict(
        base_env,
        GEMINI_API_KEY="gem-key",
        GEMINI_GEN_MODEL="gemini-3.5-flash-lite",
        LLM_PROVIDER="  Spark ",
        SPARK_API_KEY="sp-key",
        SPARK_BASE_URL="https://spark.example.com/v1",
        SPARK_MODEL="4.0Ultra",
        SPARK_EMBED_MODEL="spark-embed-1",
        CHUNK_STRATEGY="  Markdown ",
        CHUNK_SIZE="640",
        CHUNK_OVERLAP="64",
        SENTENCES_PER_CHUNK="4",
        SENTENCE_OVERLAP="1",
    )
    with patch.dict(os.environ, spark_env, clear=True):
        s_sp = Settings.from_env()
        assert s_sp.llm_provider == "spark"
        assert s_sp.gen_model == "gemini-3.5-flash-lite"
        assert s_sp.spark_api_key == "sp-key"
        assert s_sp.spark_base_url == "https://spark.example.com/v1"
        assert s_sp.spark_model == "4.0Ultra"
        assert s_sp.spark_embed_model == "spark-embed-1"
        assert s_sp.chunk_strategy == "markdown"
        assert s_sp.chunk_size == 640 and s_sp.chunk_overlap == 64
        assert s_sp.sentences_per_chunk == 4 and s_sp.sentence_overlap == 1
        assert s_sp.has_generation_key()
        assert s_sp.has_embedding_key()

    # OPENAI_* fallback env vars & key helper combinations
    openai_env = dict(
        base_env,
        LLM_PROVIDER="openai_compatible",
        OPENAI_API_KEY="oa-key",
        OPENAI_BASE_URL="https://oa.example.com/v1",
        OPENAI_MODEL="gpt-4o-mini",
    )
    with patch.dict(os.environ, openai_env, clear=True):
        s_oa = Settings.from_env()
        assert s_oa.spark_api_key == "oa-key"
        assert s_oa.spark_base_url == "https://oa.example.com/v1"
        assert s_oa.spark_model == "gpt-4o-mini"
        assert s_oa.has_generation_key() is True
        assert s_oa.has_embedding_key() is False  # no GEMINI_API_KEY and no SPARK_EMBED_MODEL

    assert Settings(llm_provider="gemini", api_key="k").has_generation_key() is True
    assert Settings(llm_provider="gemini", api_key="k").has_embedding_key() is True
    assert Settings(llm_provider="unknown", api_key="k", spark_api_key="s").has_generation_key() is False


# ---------------------------------------------------------------------------
# OpenAICompatibleClient / SparkClient + create_client() with mocked urlopen
# ---------------------------------------------------------------------------
class _FakeHTTPResponse:
    def __init__(self, *, lines: list[bytes] | None = None, body: bytes = b"", content_type: str = "text/event-stream"):
        self._lines = lines or []
        self._body = body
        self.headers = {"Content-Type": content_type}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def __iter__(self):
        return iter(self._lines)

    def read(self) -> bytes:
        return self._body


def test_openai_compatible_client_and_factory():
    assert SparkClient is OpenAICompatibleClient

    # Factory routing & validation
    assert isinstance(create_client(Settings(llm_provider="gemini", api_key="gem")), GeminiClient)
    assert isinstance(
        create_client(Settings(llm_provider="spark", spark_api_key="sp")),
        OpenAICompatibleClient,
    )
    assert isinstance(
        create_client(Settings(llm_provider="openai_compatible", spark_api_key="oa")),
        OpenAICompatibleClient,
    )
    _assert_raises(ValueError, create_client, Settings(llm_provider="bogus", spark_api_key="sp"))
    _assert_raises(ValueError, OpenAICompatibleClient, Settings(llm_provider="spark", spark_api_key=""))
    _assert_raises(
        ValueError,
        OpenAICompatibleClient,
        Settings(llm_provider="spark", spark_api_key="sp", spark_base_url="file:///etc/passwd"),
    )
    _assert_raises(
        ValueError,
        OpenAICompatibleClient,
        Settings(llm_provider="spark", spark_api_key="sp", spark_base_url="https://"),
    )

    s = Settings(
        llm_provider="spark",
        spark_api_key="test-spark-key",
        spark_base_url="https://mock.spark.local/v1/",
        spark_model="lite",
        spark_embed_model="embed-v1",
        embed_dim=4,
        embed_min_interval=0.0,
    )
    client = OpenAICompatibleClient(s)

    # 1) SSE streaming: space/no-space after `data:`, empty choices, None content, comment, [DONE]
    sse_lines = [
        b": heartbeat\n",
        b"\n",
        b'data: {"choices": []}\n',
        b'data: {"choices": [{"delta": {"content": null}}]}\n',
        b'data: {"choices": [{"delta": {"content": "Hello"}}]}\n',
        b'data:{"choices": [{"delta": {"content": " world"}}]}\n',
        b"data: [DONE]\n",
    ]
    recorded_reqs: list[urllib.request.Request] = []

    def fake_urlopen_sse(req, timeout=60):
        recorded_reqs.append(req)
        return _FakeHTTPResponse(lines=sse_lines, content_type="text/event-stream")

    with patch("urllib.request.urlopen", side_effect=fake_urlopen_sse):
        out = "".join(client.generate_stream("Hi", system="Be concise"))
    assert out == "Hello world"
    assert recorded_reqs[0].full_url == "https://mock.spark.local/v1/chat/completions"
    assert recorded_reqs[0].headers.get("Authorization") == "Bearer test-spark-key"

    # 2) Non-streaming application/json fallback in generate_stream + generate()
    json_body = json.dumps({"choices": [{"message": {"content": "  JSON reply  "}}]}).encode("utf-8")
    with patch(
        "urllib.request.urlopen",
        return_value=_FakeHTTPResponse(body=json_body, content_type="application/json"),
    ):
        assert "".join(client.generate_stream("Hi")) == "  JSON reply  "
        assert client.generate("Hi") == "JSON reply"

    # 3) embed(texts=[]): returns (0, dim) without calling urlopen
    with patch("urllib.request.urlopen", side_effect=AssertionError("Should not make HTTP call")):
        empty_emb = client.embed([])
        assert empty_emb.shape == (0, 4) and empty_emb.dtype == np.float32

    # 4) embed(): out-of-order `index`, dim > 4 truncation + L2 normalization
    emb_payload = json.dumps(
        {
            "data": [
                {"index": 1, "embedding": [0.0, 3.0, 4.0, 0.0, 99.0, 99.0]},
                {"index": 0, "embedding": [3.0, 4.0, 0.0, 0.0, 88.0, 88.0]},
            ]
        }
    ).encode("utf-8")
    with patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(body=emb_payload, content_type="application/json")):
        arr = client.embed(["first", "second"])
    assert arr.shape == (2, 4) and arr.dtype == np.float32
    assert np.allclose(np.linalg.norm(arr, axis=1), 1.0, atol=1e-5)
    assert np.allclose(arr[0], [0.6, 0.8, 0.0, 0.0], atol=1e-5)
    assert np.allclose(arr[1], [0.0, 0.6, 0.8, 0.0], atol=1e-5)

    # 5) Error on undersized embedding dimension
    small_payload = json.dumps({"data": [{"index": 0, "embedding": [1.0, 2.0]}]}).encode("utf-8")
    with patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(body=small_payload, content_type="application/json")):
        _assert_raises(ValueError, client.embed, ["too short"])

    # 6) Missing embedding key when neither spark_embed_model nor api_key is configured
    no_embed_client = OpenAICompatibleClient(
        Settings(llm_provider="spark", spark_api_key="sp", spark_embed_model="", api_key="")
    )
    _assert_raises(ValueError, no_embed_client.embed, ["hello"])


# ---------------------------------------------------------------------------
# ingest.py CLI --compare and --dry-run offline (zero index/ side effects)
# ---------------------------------------------------------------------------
def test_ingest_cli_compare_and_dry_run():
    with tempfile.TemporaryDirectory() as d:
        tmp_data = Path(d)
        offline_settings = Settings(api_key="", spark_api_key="", data_dir=tmp_data, embed_dim=DIM)

        # --compare
        buf_cmp = io.StringIO()
        with (
            patch("ingest.Settings.from_env", return_value=offline_settings),
            patch.object(sys, "argv", ["ingest.py", str(SAMPLE_MD), "--compare", "--chunk-size", "250"]),
            contextlib.redirect_stdout(buf_cmp),
        ):
            rc = ingest.main()
        assert rc == 0
        out_cmp = buf_cmp.getvalue()
        assert "Strategy Comparison" in out_cmp
        for strat in ("fixed", "recursive", "sentence", "markdown"):
            assert strat in out_cmp
        assert not (tmp_data / "index").exists()

        # --dry-run --strategy markdown
        buf_dry = io.StringIO()
        with (
            patch("ingest.Settings.from_env", return_value=offline_settings),
            patch.object(
                sys,
                "argv",
                ["ingest.py", str(SAMPLE_MD), "--dry-run", "--strategy", "markdown", "--chunk-size", "200"],
            ),
            contextlib.redirect_stdout(buf_dry),
        ):
            rc_dry = ingest.main()
        assert rc_dry == 0
        out_dry = buf_dry.getvalue()
        assert "dry_run:" in out_dry and "[markdown]" in out_dry
        assert not (tmp_data / "index").exists()


# ---------------------------------------------------------------------------
# Gate 2 Challenger regression & boundary tests
# ---------------------------------------------------------------------------
def test_semantic_dry_run_with_fake_client():
    with tempfile.TemporaryDirectory() as d:
        s = make_settings(Path(d))
        ing = IngestionPipeline(None, FakeClient(), s)
        res = ing.ingest_path(SAMPLE_MD, strategy="semantic", dry_run=True)
        assert res.status == "dry_run"
        assert res.strategy == "semantic"
        assert res.n_chunks >= 2
        assert len(res.chunks) == res.n_chunks
        assert not s.index_dir.exists()


def test_ingest_cli_fixed_autoclamp_and_semantic_missing_key():
    with tempfile.TemporaryDirectory() as d:
        tmp_data = Path(d)
        settings_with_big_overlap = Settings(
            api_key="",
            spark_api_key="",
            data_dir=tmp_data,
            embed_dim=DIM,
            chunk_size=1000,
            chunk_overlap=200,
        )

        # --strategy fixed --dry-run --chunk-size 100 auto-clamps chunk_overlap=200 -> 99
        buf_fixed = io.StringIO()
        with (
            patch("ingest.Settings.from_env", return_value=settings_with_big_overlap),
            patch.object(
                sys,
                "argv",
                ["ingest.py", str(SAMPLE_MD), "--strategy", "fixed", "--dry-run", "--chunk-size", "100"],
            ),
            contextlib.redirect_stdout(buf_fixed),
        ):
            rc = ingest.main()
        assert rc == 0
        out = buf_fixed.getvalue()
        assert "dry_run:" in out and "[fixed]" in out
        assert not (tmp_data / "index").exists()

        # --strategy semantic --dry-run with missing API key raises ValueError cleanly
        with (
            patch("ingest.Settings.from_env", return_value=settings_with_big_overlap),
            patch.object(
                sys,
                "argv",
                ["ingest.py", str(SAMPLE_MD), "--strategy", "semantic", "--dry-run"],
            ),
        ):
            _assert_raises(ValueError, ingest.main)
        assert not (tmp_data / "index").exists()


def test_openai_compatible_retries_errors_and_gemini_fallback():
    s = Settings(
        llm_provider="spark",
        spark_api_key="test-spark-key",
        spark_base_url="https://mock.spark.local/v1",
        spark_model="lite",
        spark_embed_model="embed-v1",
        embed_dim=4,
        embed_min_interval=0.0,
        max_retries=4,
    )
    client = OpenAICompatibleClient(s)

    # 1) Retry on HTTP 429 and 503, then succeed
    ok_body = json.dumps({"choices": [{"message": {"content": "Recovered"}}]}).encode("utf-8")
    err_429 = urllib.error.HTTPError(
        "https://mock.spark.local/v1/chat/completions", 429, "Too Many Requests", {"Retry-After": "0.1"}, None
    )
    err_503 = urllib.error.HTTPError(
        "https://mock.spark.local/v1/chat/completions", 503, "Service Unavailable", {}, None
    )
    side_effects = [err_429, err_503, _FakeHTTPResponse(body=ok_body, content_type="application/json")]

    with (
        patch("urllib.request.urlopen", side_effect=side_effects) as mock_open,
        patch("time.sleep") as mock_sleep,
    ):
        assert client.generate("Hi") == "Recovered"
    assert mock_open.call_count == 3
    assert mock_sleep.call_count == 2

    # 2) Immediate raise on non-retryable HTTP 401 (zero retries / zero sleep)
    err_401 = urllib.error.HTTPError(
        "https://mock.spark.local/v1/chat/completions", 401, "Unauthorized", {}, None
    )
    with (
        patch("urllib.request.urlopen", side_effect=err_401) as mock_open_401,
        patch("time.sleep") as mock_sleep_401,
    ):
        raised = _assert_raises(urllib.error.HTTPError, client.generate, "Hi")
        assert raised.code == 401
    assert mock_open_401.call_count == 1
    assert mock_sleep_401.call_count == 0

    # 3) Embedding count mismatch raises ValueError
    mismatch_body = json.dumps({"data": [{"index": 0, "embedding": [1.0, 0.0, 0.0, 0.0]}]}).encode("utf-8")
    with patch(
        "urllib.request.urlopen",
        return_value=_FakeHTTPResponse(body=mismatch_body, content_type="application/json"),
    ):
        _assert_raises(ValueError, client.embed, ["first", "second"])

    # 4) Spark -> Gemini embedding fallback when spark_embed_model == "" and api_key is set
    s_fallback = Settings(
        llm_provider="spark",
        spark_api_key="test-spark-key",
        spark_base_url="https://mock.spark.local/v1",
        spark_model="lite",
        spark_embed_model="",
        api_key="gem-fallback-key",
        embed_dim=4,
        embed_min_interval=0.0,
    )
    fb_client = OpenAICompatibleClient(s_fallback)
    expected_vec = np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    mock_gem_inst = MagicMock()
    mock_gem_inst.embed.return_value = expected_vec

    with (
        patch("rag.gemini_client.GeminiClient", return_value=mock_gem_inst) as mock_gem_cls,
        patch("urllib.request.urlopen", side_effect=AssertionError("Should delegate to GeminiClient")),
    ):
        out1 = fb_client.embed(["hello"], task_type="RETRIEVAL_QUERY")
        out2 = fb_client.embed(["world"], task_type="RETRIEVAL_DOCUMENT")
    assert np.allclose(out1, expected_vec)
    assert np.allclose(out2, expected_vec)
    assert mock_gem_cls.call_count == 1  # cached on self._gemini_embedder
    assert mock_gem_inst.embed.call_count == 2


def test_unicode_index_path_persistence():
    with tempfile.TemporaryDirectory() as d:
        s = make_settings(Path(d) / "ドキュメント")
        client = FakeClient()
        store = VectorStore(s.index_dir, DIM)
        store2 = None
        try:
            ing = IngestionPipeline(store, client, s)
            res = ing.ingest_path(SAMPLE_MD, strategy="markdown")
            assert res.status == "ingested" and res.n_chunks >= 2
            store2 = VectorStore(s.index_dir, DIM)
            assert store2.stats() == store.stats()
            hits = RAGPipeline(store2, client, s).retrieve("Reciprocal Rank Fusion", top_k=3)
            assert hits
        finally:
            if store2 is not None:
                store2.close()
            store.close()


def test_security_url_validation_redaction_and_response_cap():
    for bad_url in (
        "https://user:pass@api.example.com/v1",
        "http://127.0.0.1:11434/v1",
        "http://localhost:8000/v1",
        "http://169.254.169.254/latest/meta-data",
        "http://10.0.0.5/v1",
        "http://metadata.google.internal/v1",
    ):
        _assert_raises(ValueError, validate_base_url, bad_url, allow_private=False)

    assert validate_base_url("http://127.0.0.1:11434/v1", allow_private=True) == "http://127.0.0.1:11434/v1"
    assert validate_base_url("https://api.example.com/v1/", allow_private=False) == "https://api.example.com/v1"

    msg = "Failed Bearer super-secret-tok with AIzaSyDummyKey12345678901234567890 and custom-secret-key"
    redacted = redact_secrets(msg, "custom-secret-key")
    assert "super-secret-tok" not in redacted
    assert "AIzaSyDummyKey" not in redacted
    assert "custom-secret-key" not in redacted
    assert "[REDACTED]" in redacted

    s = Settings(
        llm_provider="spark",
        spark_api_key="sp-key",
        spark_base_url="https://mock.spark.local/v1",
        max_response_bytes=16,
        max_retries=1,
    )
    client = OpenAICompatibleClient(s)
    oversized = b'{"choices": [{"message": {"content": "this payload exceeds sixteen bytes"}}]}'
    with patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(body=oversized, content_type="application/json")):
        _assert_raises(ValueError, client.generate, "Hi")


def test_security_filename_sanitization_and_file_size_limit():
    with tempfile.TemporaryDirectory() as d:
        base = Path(d) / "uploads"
        base.mkdir()
        resolved = safe_resolve_under(base, "../../etc/passwd\x00.txt")
        assert resolved.parent == base.resolve()
        assert resolved.name == "passwd_.txt"
        assert sanitize_filename("..\\..\\evil.md") == "evil.md"
        _assert_raises(ValueError, sanitize_filename, "..")

        big = Path(d) / "big.txt"
        big.write_text("x" * 100, encoding="utf-8")
        _assert_raises(ValueError, load_file, big, max_file_bytes=50)


def test_performance_store_batching_bind_limit_and_bm25_cache():
    with tempfile.TemporaryDirectory() as d:
        s = replace(make_settings(Path(d)), chunk_size=200, chunk_overlap=20)
        client = FakeClient()
        docs = []
        for idx in range(3):
            p = Path(d) / f"doc_{idx}.md"
            p.write_text(f"# Doc {idx}\nAlpha topic {idx} with unique keyword kw_{idx}.", encoding="utf-8")
            docs.append(p)

        store = VectorStore(s.index_dir, DIM)
        try:
            ing = IngestionPipeline(store, client, s)
            with patch.object(store, "_save", wraps=store._save) as spy_save:
                results = ing.ingest_paths(docs, strategy="fixed")
            assert len(results) == 3 and all(r.status == "ingested" for r in results)
            assert spy_save.call_count == 1  # saved once for the whole batch

            # Large get_chunks(>900 ids) succeeds beyond SQLite's 999 bind-parameter limit
            many_pieces = [{"text": f"chunk {i}", "page": None, "chunk_idx": i} for i in range(950)]
            many_vecs = np.ones((950, DIM), dtype=np.float32) / np.sqrt(DIM)
            store.add_document("bulk.txt", "bulksha", many_pieces, many_vecs, chunk_strategy="fixed")
            all_ids = [cid for cid, _ in store.all_texts()]
            assert len(all_ids) > 950
            fetched = store.get_chunks(all_ids)
            assert len(fetched) == len(all_ids)

            # Incremental BM25 token cache: adding a new doc only tokenizes new chunks
            rag = RAGPipeline(store, client, s)
            hits1 = rag.retrieve("unique keyword kw_0", top_k=2, alpha=0.0)
            assert hits1 and "kw_0" in hits1[0].chunk.text

            extra = Path(d) / "doc_extra.md"
            extra.write_text("Extra document about zephyrus retrieval.", encoding="utf-8")
            with patch("rag.retrieval.tokenize", wraps=rag.retriever._ensure_bm25.__globals__["tokenize"]) as spy_tok:
                ing.ingest_path(extra, strategy="fixed")
                hits2 = rag.retrieve("zephyrus", top_k=2, alpha=0.0)
            assert hits2 and "zephyrus" in hits2[0].chunk.text
            # 1 call for the 1 new chunk + 1 call for the query = 2 (not 950+!)
            assert spy_tok.call_count <= 3
        finally:
            store.close()


if __name__ == "__main__":
    tests = [fn for name, fn in list(globals().items()) if name.startswith("test_") and callable(fn)]
    for test_fn in tests:
        test_fn()
    print(f"All {len(tests)} offline tests passed [OK]")
