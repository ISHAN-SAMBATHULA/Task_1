"""Streamlit front-end for the Multi-Strategy Gemini/Spark + FAISS hybrid RAG system.   Run:  streamlit run app.py"""
from __future__ import annotations

import tempfile
from dataclasses import replace
from pathlib import Path

import streamlit as st

from rag.chunking import STRATEGY_DESCRIPTIONS, compare_strategies
from rag.config import Settings
from rag.gemini_client import create_client, redact_secrets
from rag.loaders import SUPPORTED_EXTENSIONS, safe_resolve_under, sanitize_filename
from rag.pipeline import IngestionPipeline, RAGPipeline
from rag.store import VectorStore

st.set_page_config(page_title="Multi-Strategy RAG", page_icon="📚", layout="wide")
BASE = Settings.from_env()
SAMPLE_FILE = Path(__file__).resolve().parent / "data" / "sample" / "rag_overview.md"


# --------------------------------------------------------------------------- cached resources
@st.cache_resource(show_spinner=False)
def get_store(index_dir: str, dim: int) -> VectorStore:
    return VectorStore(Path(index_dir), dim)  # loads persisted FAISS index from disk


@st.cache_resource(show_spinner=False)
def get_client(
    llm_provider: str,
    api_key: str,
    embed_model: str,
    gen_model: str,
    dim: int,
    spark_api_key: str,
    spark_base_url: str,
    spark_model: str,
    spark_embed_model: str,
):
    cfg = replace(
        BASE,
        llm_provider=llm_provider,
        api_key=api_key,
        embed_model=embed_model,
        gen_model=gen_model,
        embed_dim=dim,
        spark_api_key=spark_api_key,
        spark_base_url=spark_base_url,
        spark_model=spark_model,
        spark_embed_model=spark_embed_model,
    )
    return create_client(cfg)


def render_sources(sources: list[dict]) -> None:
    with st.expander(f"📎 Sources ({len(sources)})"):
        for s in sources:
            page = f" · page {s['page']}" if s.get("page") else ""
            ranks = f"dense #{s['dense_rank'] or '–'} · bm25 #{s['bm25_rank'] or '–'}"
            st.markdown(f"**[{s['n']}] {s['source']}**{page}  \n`score {s['score']}` · {ranks}")
            st.caption(s["text"][:700] + ("…" if len(s["text"]) > 700 else ""))
            st.divider()


# --------------------------------------------------------------------------- state
ss = st.session_state
ss.setdefault("messages", [])
ss.setdefault("uploader_key", 0)
ss.setdefault("ingest_log", [])

try:
    store = get_store(str(BASE.index_dir), BASE.embed_dim)
except ValueError as e:  # embedding-dimension mismatch with persisted index
    st.error(str(e))
    st.stop()

# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("📚 Multi-Strategy RAG")

    st.subheader("🔑 API & Model Configuration")
    providers = ["gemini", "spark", "openai_compatible"]
    default_provider_idx = providers.index(BASE.llm_provider) if BASE.llm_provider in providers else 0
    llm_provider = st.selectbox("Provider", providers, index=default_provider_idx)

    api_key = BASE.api_key
    gen_model = BASE.gen_model
    spark_api_key = BASE.spark_api_key
    spark_base_url = BASE.spark_base_url
    spark_model = BASE.spark_model
    spark_embed_model = BASE.spark_embed_model

    if llm_provider == "gemini":
        api_key = (
            st.text_input(
                "Gemini API key",
                type="password",
                placeholder="loaded from .env" if BASE.api_key else "paste key",
                help="Free key: https://aistudio.google.com/apikey",
            )
            or BASE.api_key
        )
        flash_presets = ["gemini-3.5-flash", "gemini-3.5-flash-lite", "Custom..."]
        default_preset_idx = flash_presets.index(BASE.gen_model) if BASE.gen_model in flash_presets[:2] else 2
        preset_choice = st.selectbox("Generation model", flash_presets, index=default_preset_idx)
        if preset_choice == "Custom...":
            gen_model = st.text_input("Custom Gemini model", BASE.gen_model).strip() or BASE.gen_model
        else:
            gen_model = preset_choice
    else:
        spark_api_key = (
            st.text_input(
                "Spark / OpenAI-compatible API key",
                type="password",
                placeholder="loaded from .env" if BASE.spark_api_key else "paste key",
            )
            or BASE.spark_api_key
        )
        spark_base_url = (
            st.text_input(
                "Base URL",
                BASE.spark_base_url,
                help="OpenAI-compatible endpoint base URL (e.g. https://spark-api-open.xf-yun.com/v1)",
            ).strip()
            or BASE.spark_base_url
        )
        spark_model = (
            st.text_input(
                "Generation model",
                BASE.spark_model,
                help="e.g. lite, generalv3.5, 4.0Ultra, or an OpenAI-compatible model ID",
            ).strip()
            or BASE.spark_model
        )
        spark_embed_model = st.text_input(
            "Embedding model (optional)",
            BASE.spark_embed_model,
            placeholder="leave blank to use Gemini embeddings",
            help="Optional OpenAI-compatible embedding model ID. If blank, Gemini embeddings are used.",
        ).strip()
        api_key = (
            st.text_input(
                "Fallback Gemini API key (embeddings)",
                type="password",
                placeholder="loaded from .env" if BASE.api_key else "needed if Embedding model is blank",
                help="Used for embeddings when Embedding model is empty.",
            )
            or BASE.api_key
        )

    cfg = replace(
        BASE,
        llm_provider=llm_provider,
        api_key=api_key,
        gen_model=gen_model,
        spark_api_key=spark_api_key,
        spark_base_url=spark_base_url,
        spark_model=spark_model,
        spark_embed_model=spark_embed_model,
    )

    client = None
    client_error = None
    if cfg.has_generation_key():
        try:
            client = get_client(
                cfg.llm_provider,
                cfg.api_key,
                cfg.embed_model,
                cfg.gen_model,
                cfg.embed_dim,
                cfg.spark_api_key,
                cfg.spark_base_url,
                cfg.spark_model,
                cfg.spark_embed_model,
            )
        except ValueError as e:
            client_error = redact_secrets(str(e), api_key, spark_api_key)

    embed_client = client
    if embed_client is None and cfg.has_embedding_key() and cfg.api_key:
        try:
            embed_client = get_client(
                "gemini",
                cfg.api_key,
                cfg.embed_model,
                cfg.gen_model,
                cfg.embed_dim,
                "",
                cfg.spark_base_url,
                cfg.spark_model,
                "",
            )
        except ValueError:
            embed_client = None

    if client_error:
        st.error(client_error)
    elif not cfg.has_generation_key() and not cfg.has_embedding_key():
        st.warning("No API keys configured. Enter a key to ingest and chat (Chunking Lab works offline).")
    elif not cfg.has_generation_key():
        st.warning(
            f"Missing {llm_provider} generation API key for Chat. "
            "Embeddings are ready for Ingest, and Chunking Lab works offline."
        )
    elif not cfg.has_embedding_key():
        st.warning(
            "Missing embedding key: add a Gemini API key or set an Embedding model to enable Ingest and Chat."
        )

    st.subheader("📥 Ingest documents")
    files = st.file_uploader(
        "PDF, DOCX, TXT, MD",
        type=[e.lstrip(".") for e in sorted(SUPPORTED_EXTENSIONS)],
        accept_multiple_files=True,
        key=f"uploader_{ss.uploader_key}",
    )

    strategy_options = ["semantic", "recursive", "markdown", "sentence", "fixed"]
    default_strat_idx = strategy_options.index(BASE.chunk_strategy) if BASE.chunk_strategy in strategy_options else 0
    strategy = st.selectbox("Chunking strategy", strategy_options, index=default_strat_idx)
    quota_note = (
        "2 embedding passes (sentence windows + final chunks)"
        if strategy == "semantic"
        else "1 embedding pass (final chunks only)"
    )
    st.caption(f"{STRATEGY_DESCRIPTIONS[strategy]} Quota: {quota_note}.")

    ingest_cfg = replace(cfg, chunk_strategy=strategy)
    ingest_overrides: dict = {}

    with st.expander(f"{strategy.capitalize()} chunking settings"):
        if strategy == "semantic":
            pct = st.slider(
                "Breakpoint percentile",
                50,
                99,
                int(BASE.breakpoint_percentile),
                help="Higher = fewer, larger chunks.",
            )
            min_c, max_c = st.slider(
                "Chunk size range (chars)",
                100,
                4000,
                (BASE.min_chunk_chars, BASE.max_chunk_chars),
                step=50,
            )
            overlap_s = st.slider("Overlap (sentences)", 0, 3, BASE.overlap_sentences)
            ingest_cfg = replace(
                ingest_cfg,
                breakpoint_percentile=float(pct),
                min_chunk_chars=min_c,
                max_chunk_chars=max_c,
                overlap_sentences=overlap_s,
            )
        elif strategy in ("fixed", "recursive"):
            c_size = st.slider("Chunk size (chars)", 100, 4000, int(BASE.chunk_size), step=50)
            max_ov = max(0, c_size - 1)
            ov_key = f"ingest_{strategy}_chunk_overlap"
            ss.setdefault(ov_key, min(int(BASE.chunk_overlap), max_ov))
            ss[ov_key] = min(int(ss[ov_key]), max_ov)
            c_overlap = st.slider(
                "Chunk overlap (chars)",
                0,
                max_ov,
                step=10,
                key=ov_key,
            )
            ingest_cfg = replace(ingest_cfg, chunk_size=c_size, chunk_overlap=c_overlap)
        elif strategy == "sentence":
            spc = st.slider("Sentences per chunk", 1, 25, int(BASE.sentences_per_chunk))
            max_so = max(0, spc - 1)
            so_key = "ingest_sentence_overlap"
            ss.setdefault(so_key, min(int(BASE.sentence_overlap), max_so))
            ss[so_key] = min(int(ss[so_key]), max_so)
            if max_so == 0:
                s_overlap = st.slider(
                    "Sentence overlap",
                    0,
                    1,
                    disabled=True,
                    key=so_key,
                )
            else:
                s_overlap = st.slider(
                    "Sentence overlap",
                    0,
                    max_so,
                    key=so_key,
                )
            max_c = st.slider("Max chunk chars", 100, 4000, int(BASE.max_chunk_chars), step=50)
            ingest_cfg = replace(
                ingest_cfg,
                sentences_per_chunk=spc,
                sentence_overlap=s_overlap,
                max_chunk_chars=max_c,
            )
        elif strategy == "markdown":
            max_c = st.slider("Max chunk chars", 100, 4000, int(BASE.max_chunk_chars), step=50)
            max_ov = max(0, max_c - 1)
            ov_key = "ingest_markdown_chunk_overlap"
            ss.setdefault(ov_key, min(int(BASE.chunk_overlap), max_ov))
            ss[ov_key] = min(int(ss[ov_key]), max_ov)
            c_overlap = st.slider(
                "Chunk overlap (chars)",
                0,
                max_ov,
                step=10,
                key=ov_key,
            )
            preserve_headings = st.checkbox("Preserve heading breadcrumbs", True)
            ingest_cfg = replace(ingest_cfg, max_chunk_chars=max_c, chunk_overlap=c_overlap)
            ingest_overrides["preserve_headings"] = preserve_headings

        force = st.checkbox("Force re-ingest unchanged files", False)

    if st.button("Ingest", type="primary", disabled=not (files and cfg.has_embedding_key() and embed_client is not None), use_container_width=True):
        ingestor = IngestionPipeline(store, embed_client, ingest_cfg)
        BASE.uploads_dir.mkdir(parents=True, exist_ok=True)
        bar = st.progress(0.0)
        log = []
        with store.batch():
            for f in files:
                try:
                    file_size = getattr(f, "size", None)
                    if file_size is not None and file_size > BASE.max_file_bytes:
                        raise ValueError(
                            f"File exceeds max_file_bytes ({BASE.max_file_bytes} bytes)."
                        )
                    safe_name = sanitize_filename(f.name)
                    dest = safe_resolve_under(BASE.uploads_dir, safe_name)
                    dest.write_bytes(f.getbuffer())
                    res = ingestor.ingest_path(
                        dest,
                        name=safe_name,
                        force=force,
                        strategy=strategy,
                        progress=lambda stage, frac, n=safe_name: bar.progress(
                            min(max(frac, 0.0), 1.0), text=f"{n}: {stage}"
                        ),
                        **ingest_overrides,
                    )
                    icon = "✅" if res.status == "ingested" else "⏭️"
                    log.append(f"{icon} {res.name}: {res.status} ({res.n_chunks} chunks, {res.strategy})")
                except Exception as e:
                    safe_err = redact_secrets(str(e), api_key, spark_api_key)
                    log.append(f"❌ {f.name}: {safe_err}")
        ss.ingest_log = log
        ss.uploader_key += 1
        st.rerun()

    for line in ss.ingest_log:
        st.caption(line)

    st.subheader("🗂️ Indexed documents")
    stats = store.stats()
    st.caption(
        f"{stats['documents']} docs · {stats['chunks']} chunks · dim {stats['dim']} · "
        f"persisted in `{BASE.index_dir.name}/`"
    )
    for d in store.list_documents():
        strat_tag = d.get("chunk_strategy", "semantic")
        c1, c2 = st.columns([5, 1])
        c1.markdown(f"**{d['name']}**  \n`{d['n_chunks']} chunks` · `{strat_tag}`")
        if c2.button("🗑", key=f"del_{d['doc_id']}", help="Delete from index"):
            store.delete_document(d["name"])
            try:
                safe_resolve_under(BASE.uploads_dir, d["name"]).unlink(missing_ok=True)
            except ValueError:
                pass
            st.rerun()
    if st.button("↻ Reload index from disk", use_container_width=True):
        store.reload()
        st.rerun()

    st.subheader("🔎 Retrieval")
    top_k = st.slider("Top-K chunks", 1, 15, BASE.top_k)
    alpha = st.slider(
        "Dense ↔ BM25 weight",
        0.0,
        1.0,
        BASE.alpha,
        0.05,
        help="1.0 = semantic only, 0.0 = keyword only",
    )
    fusion = st.selectbox("Fusion", ["rrf", "weighted"], help="RRF = Reciprocal Rank Fusion")
    rewrite = st.checkbox("Rewrite follow-ups (+1 LLM call)", True)

    if st.button("Clear chat", use_container_width=True):
        ss.messages = []
        st.rerun()

# --------------------------------------------------------------------------- main mode switcher
mode = st.radio(
    "Mode",
    ["💬 Chat", "🧩 Chunking Lab (Offline Preview)"],
    horizontal=True,
    label_visibility="collapsed",
)

if mode == "💬 Chat":
    active_model_label = cfg.gen_model if cfg.llm_provider == "gemini" else f"{cfg.llm_provider}:{cfg.spark_model}"
    st.header("Chat with your documents")
    st.caption(
        f"Hybrid retrieval (FAISS + BM25) · active LLM `{active_model_label}` · persistent index"
    )

    for m in ss.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("sources"):
                render_sources(m["sources"])

    has_docs = stats["chunks"] > 0
    if not has_docs:
        st.info("No documents indexed yet. Upload files in the sidebar (try `data/sample/rag_overview.md`).")

    can_chat = bool(client and cfg.has_generation_key() and cfg.has_embedding_key() and has_docs)
    question = st.chat_input("Ask a question about your documents…", disabled=not can_chat)
    if question:
        history = [{"role": m["role"], "content": m["content"]} for m in ss.messages]
        ss.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            try:
                rag = RAGPipeline(store, client, cfg)
                with st.spinner("Retrieving…"):
                    search_q = rag.condense_question(question, history) if rewrite else question
                    hits = rag.retrieve(search_q, top_k=top_k, alpha=alpha, fusion=fusion)
                if search_q != question:
                    st.caption(f"🔍 Searched for: *{search_q}*")
                answer = st.write_stream(rag.stream_answer(question, hits, history))
                sources = [h.to_dict(i) for i, h in enumerate(hits, 1)]
                if sources:
                    render_sources(sources)
                ss.messages.append({"role": "assistant", "content": answer, "sources": sources})
            except Exception as e:
                st.error(f"Request failed: {redact_secrets(str(e), api_key, spark_api_key)}")
                st.caption(
                    "On free tiers this is often a rate limit (429). Wait a minute, or try "
                    "`gemini-3.5-flash-lite` or another configured provider."
                )

else:
    st.header("🧩 Chunking Lab (Offline Preview)")
    st.caption(
        "Compare fixed, recursive, sentence, and markdown chunking offline with zero API keys "
        "(optionally include semantic chunking when an embedding key is configured)."
    )

    source_mode = st.radio(
        "Input source",
        ["Sample file (data/sample/rag_overview.md)", "Upload file", "Paste custom text"],
        horizontal=True,
    )

    c_col1, c_col2, c_col3, c_col4 = st.columns(4)
    lab_chunk_size = c_col1.number_input("Chunk size / max chars", min_value=50, max_value=4000, value=500, step=50)
    max_lab_ov = max(0, int(lab_chunk_size) - 1)
    ss.setdefault("lab_char_overlap", min(100, max_lab_ov))
    ss["lab_char_overlap"] = min(int(ss["lab_char_overlap"]), max_lab_ov)
    lab_overlap = c_col2.number_input(
        "Char overlap",
        min_value=0,
        max_value=max_lab_ov,
        step=10,
        key="lab_char_overlap",
    )
    lab_spc = c_col3.number_input("Sentences / chunk", min_value=1, max_value=25, value=4, step=1)
    max_lab_so = max(0, int(lab_spc) - 1)
    ss.setdefault("lab_sentence_overlap", min(1, max_lab_so))
    ss["lab_sentence_overlap"] = min(int(ss["lab_sentence_overlap"]), max_lab_so)
    if max_lab_so == 0:
        lab_so = c_col4.number_input(
            "Sentence overlap",
            min_value=0,
            max_value=1,
            step=1,
            disabled=True,
            key="lab_sentence_overlap",
        )
    else:
        lab_so = c_col4.number_input(
            "Sentence overlap",
            min_value=0,
            max_value=max_lab_so,
            step=1,
            key="lab_sentence_overlap",
        )

    can_semantic = bool(cfg.has_embedding_key() and embed_client is not None)
    include_semantic = st.checkbox(
        "Include semantic strategy (requires embedding API key)",
        value=False,
        disabled=not can_semantic,
    )
    lab_strategies = ["fixed", "recursive", "sentence", "markdown"]
    if include_semantic and can_semantic:
        lab_strategies.append("semantic")

    lab_results = None
    lab_error = None
    lab_overrides = {
        "chunk_size": int(lab_chunk_size),
        "chunk_overlap": int(lab_overlap),
        "sentences_per_chunk": int(lab_spc),
        "sentence_overlap": int(lab_so),
    }

    if source_mode.startswith("Sample file"):
        if SAMPLE_FILE.exists():
            try:
                lab_pipeline = IngestionPipeline(None, embed_client if include_semantic else None, cfg)
                lab_results = lab_pipeline.compare_path(SAMPLE_FILE, strategies=lab_strategies, **lab_overrides)
            except Exception as e:
                lab_error = str(e)
        else:
            st.warning(f"Sample file not found at `{SAMPLE_FILE}`.")
    elif source_mode == "Upload file":
        lab_file = st.file_uploader(
            "Choose a PDF, DOCX, TXT, or MD file",
            type=[e.lstrip(".") for e in sorted(SUPPORTED_EXTENSIONS)],
            key="lab_file_uploader",
        )
        if lab_file is not None:
            try:
                file_size = getattr(lab_file, "size", None)
                if file_size is not None and file_size > BASE.max_file_bytes:
                    raise ValueError(
                        f"File exceeds max_file_bytes ({BASE.max_file_bytes} bytes)."
                    )
                with tempfile.TemporaryDirectory() as tmp_dir:
                    tmp_path = safe_resolve_under(Path(tmp_dir), lab_file.name)
                    tmp_path.write_bytes(lab_file.getbuffer())
                    lab_pipeline = IngestionPipeline(None, embed_client if include_semantic else None, cfg)
                    lab_results = lab_pipeline.compare_path(tmp_path, strategies=lab_strategies, **lab_overrides)
            except Exception as e:
                lab_error = redact_secrets(str(e), api_key, spark_api_key)
        else:
            st.info("Upload a file above to preview and compare chunking strategies.")
    else:
        default_text = SAMPLE_FILE.read_text(encoding="utf-8") if SAMPLE_FILE.exists() else ""
        pasted_text = st.text_area("Paste text or Markdown", value=default_text, height=220)
        if pasted_text.strip():
            try:
                embed_fn = (
                    (lambda texts: embed_client.embed(texts, "SEMANTIC_SIMILARITY"))
                    if (include_semantic and embed_client is not None)
                    else None
                )
                lab_results = compare_strategies(
                    pasted_text,
                    strategies=lab_strategies,
                    settings=cfg,
                    embed_fn=embed_fn,
                    **lab_overrides,
                )
            except Exception as e:
                lab_error = str(e)
        else:
            st.info("Paste some text above to run the offline chunking comparison.")

    if lab_error:
        st.error(f"Chunking preview failed: {lab_error}")
    elif lab_results:
        st.subheader("Strategy Comparison")
        table_rows = [
            {
                "strategy": st_obj.strategy,
                "n_chunks": st_obj.n_chunks,
                "total_chars": st_obj.total_chars,
                "min_chars": st_obj.min_chars,
                "max_chars": st_obj.max_chars,
                "avg_chars": round(st_obj.avg_chars, 1),
                "median_chars": round(st_obj.median_chars, 1),
            }
            for st_obj in lab_results.values()
        ]
        st.dataframe(table_rows, use_container_width=True, hide_index=True)

        st.subheader("Inspect Individual Chunks")
        inspect_strategy = st.selectbox("Strategy to inspect", list(lab_results.keys()))
        inspected = lab_results[inspect_strategy]
        st.caption(
            f"`{inspected.strategy}` produced **{inspected.n_chunks}** chunks "
            f"(avg {inspected.avg_chars:.1f} chars, range {inspected.min_chars}–{inspected.max_chars})."
        )
        for idx, chunk_text in enumerate(inspected.chunks, 1):
            with st.expander(f"Chunk {idx} · {len(chunk_text)} chars", expanded=(idx <= 3)):
                st.code(chunk_text, language="markdown")
