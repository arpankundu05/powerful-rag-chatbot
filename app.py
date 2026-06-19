from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

from rag_chatbot.config import Settings
from rag_chatbot.loaders import SUPPORTED_EXTENSIONS, load_file, load_uploaded_file
from rag_chatbot.pipeline import RAGPipeline


st.set_page_config(page_title="Atlas RAG", page_icon="◈", layout="wide")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: radial-gradient(circle at 15% 0%, #18243c 0, #0b1020 38%, #070a12 75%); color: #eef2ff; }
[data-testid="stSidebar"] { background: rgba(10, 15, 29, .96); border-right: 1px solid #26324d; }
.hero { padding: 2.1rem 2.4rem; border: 1px solid #2d3d62; border-radius: 22px; background: linear-gradient(135deg, rgba(35,51,84,.82), rgba(12,18,34,.78)); margin-bottom: 1.4rem; }
.hero h1 { font-size: 2.8rem; margin: 0 0 .4rem; letter-spacing: -.06em; background: linear-gradient(90deg, #fff, #9dc7ff); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.hero p { color: #aebbd3; margin: 0; font-size: 1.05rem; }
.status { display:inline-block; margin-top:1rem; padding:.35rem .7rem; border-radius:999px; background:#132f2a; color:#79e5c1; font-size:.82rem; border:1px solid #24594d; }
[data-testid="stChatMessage"] { background: rgba(20, 28, 48, .72); border: 1px solid #283654; border-radius: 16px; padding: .45rem .7rem; }
.source-card { padding:.8rem 1rem; border-left:3px solid #6ba5ff; background:#111a2c; border-radius:8px; margin:.4rem 0; color:#cbd5e1; }
.small-muted { color:#8290aa; font-size:.82rem; }
.stButton > button { border-radius: 10px; border:1px solid #39517d; }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading retrieval model…")
def get_pipeline(backend: str, provider: str, model: str, base_url: str, api_key: str) -> RAGPipeline:
    settings = Settings(
        embedding_backend=backend,
        llm_provider=provider,
        llm_model=model,
        llm_base_url=base_url,
        llm_api_key=api_key,
    )
    return RAGPipeline(settings)


with st.sidebar:
    st.markdown("## ◈ Atlas RAG")
    st.caption("Private, grounded document intelligence")
    st.markdown("---")
    backend = st.selectbox(
        "Embedding model",
        ["auto", "tfidf", "sentence-transformers"],
        help="Auto uses semantic embeddings when installed and TF-IDF otherwise.",
    )
    provider = st.selectbox("Answer engine", ["extractive", "ollama", "openai-compatible"])
    if provider == "extractive":
        model, base_url, api_key = "local-extractive", "", ""
        st.caption("No API key or model server required.")
    elif provider == "ollama":
        model = st.text_input("Model", "llama3.2:3b")
        base_url = st.text_input("Ollama URL", "http://localhost:11434")
        api_key = ""
    else:
        model = st.text_input("Model", "your-model-name")
        base_url = st.text_input("API base URL", "http://localhost:1234")
        api_key = st.text_input("API key", type="password")

    st.markdown("---")
    st.markdown("### Knowledge base")
    uploads = st.file_uploader(
        "Add documents",
        type=[item[1:] for item in sorted(SUPPORTED_EXTENSIONS)],
        accept_multiple_files=True,
    )
    ingest_clicked = st.button("Index documents", type="primary", use_container_width=True, disabled=not uploads)
    sample_clicked = st.button("Load sample handbook", use_container_width=True)

pipeline = get_pipeline(backend, provider, model, base_url, api_key)


def source_card(source: dict) -> str:
    name = html.escape(str(source["name"]))
    text = html.escape(str(source["text"]))
    return (
        f"<div class='source-card'><b>{name}</b> · relevance {source['score']:.0%}<br>"
        f"<span class='small-muted'>{text}</span></div>"
    )

with st.sidebar:
    if ingest_clicked:
        try:
            with st.spinner("Reading, chunking, and indexing…"):
                count = pipeline.ingest([load_uploaded_file(file) for file in uploads])
            st.success(f"Indexed {count} new chunks.")
        except Exception as exc:
            st.error(f"Indexing failed: {exc}")
    if sample_clicked:
        try:
            sample_path = Path(__file__).parent / "sample_data" / "company_handbook.md"
            count = pipeline.ingest([load_file(sample_path)])
            st.success(f"Sample ready ({count} chunks).")
        except Exception as exc:
            st.error(f"Could not load sample: {exc}")

    col1, col2 = st.columns(2)
    col1.metric("Documents", pipeline.document_count)
    col2.metric("Chunks", pipeline.chunk_count)
    if st.button("Clear knowledge base", use_container_width=True, disabled=not pipeline.store.ready):
        pipeline.clear()
        st.session_state.messages = []
        st.rerun()

st.markdown(
    f"""<div class="hero"><h1>Ask your knowledge.</h1>
    <p>Upload documents, retrieve the strongest evidence, and answer with traceable sources.</p>
    <span class="status">● {pipeline.store.embedder.name} · {provider}</span></div>""",
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []

if not pipeline.store.ready:
    st.info("Start by adding documents in the sidebar, or load the sample handbook for a quick tour.")
    st.markdown("#### Try asking")
    st.caption("How much is the learning budget?  ·  How many remote days are allowed?  ·  What should I do after a phishing attempt?")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander(f"Evidence · {len(message['sources'])} sources"):
                for source in message["sources"]:
                    st.markdown(source_card(source), unsafe_allow_html=True)

question = st.chat_input("Ask a question about your documents…", disabled=not pipeline.store.ready)
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the evidence…"):
                answer = pipeline.ask(question, st.session_state.messages[:-1])
            st.markdown(answer.text)
            sources = [
                {
                    "name": result.chunk.source,
                    "score": result.score,
                    "text": result.chunk.text[:500] + ("…" if len(result.chunk.text) > 500 else ""),
                }
                for result in answer.sources
            ]
            if sources:
                with st.expander(f"Evidence · {len(sources)} sources"):
                    for source in sources:
                        st.markdown(source_card(source), unsafe_allow_html=True)
            st.session_state.messages.append({"role": "assistant", "content": answer.text, "sources": sources})
        except Exception as exc:
            error = f"I couldn't complete that answer: {exc}"
            st.error(error)
            st.session_state.messages.append({"role": "assistant", "content": error})
