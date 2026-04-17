# main.py
import streamlit as st
from pathlib import Path

from langchain_core.messages import HumanMessage, AIMessage

from app import (
    load_documents,
    split_documents,
    build_retriever,
    build_rag_chain,
    answer_question,
    AZURE_MODEL,
)

# ── Page Config – WIDE LAYOUT ───────────────────────────────
st.set_page_config(
    page_title="HR Policy Assistant",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Full-Width CSS Override ──────────────────────────────────
st.markdown(
    """
    <style>
    /* Remove default padding and max-width constraints */
    .block-container {
        max-width: 100% !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
        padding-top: 1rem !important;
    }

    /* Make main area stretch fully */
    [data-testid="stMain"] {
        width: 100% !important;
    }

    /* Chat messages full width */
    [data-testid="stChatMessage"] {
        max-width: 100% !important;
        width: 100% !important;
    }

    /* Chat input full width */
    [data-testid="stChatInput"] {
        max-width: 100% !important;
    }

    /* Sidebar styling */
    [data-testid="stSidebar"] {
        min-width: 280px;
        max-width: 320px;
    }

    [data-testid="stSidebar"] .block-container {
        padding-top: 1rem !important;
    }

    /* Source badges */
    .source-badge {
        display: inline-block;
        background-color: #e8f0fe;
        color: #1a73e8;
        padding: 3px 12px;
        border-radius: 14px;
        font-size: 0.82em;
        margin-right: 6px;
        margin-top: 4px;
        font-weight: 500;
    }

    /* Answer block */
    .chat-answer {
        background-color: #f7f7f8;
        border-left: 4px solid #1a73e8;
        padding: 14px 20px;
        border-radius: 6px;
        margin-bottom: 8px;
        line-height: 1.6;
        font-size: 1rem;
    }

    /* Chunk preview */
    .chunk-preview {
        background-color: #fafafa;
        border: 1px solid #e0e0e0;
        padding: 12px 16px;
        border-radius: 6px;
        font-size: 0.85em;
        margin-bottom: 8px;
        white-space: pre-wrap;
        word-wrap: break-word;
    }

    /* Header area */
    .main-header {
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #e8f0fe;
        margin-bottom: 1rem;
    }

    /* Footer buttons */
    .footer-section {
        border-top: 1px solid #e0e0e0;
        padding-top: 0.8rem;
        margin-top: 1rem;
    }

    /* Hide Streamlit deploy button (optional) */
    [data-testid="stToolbar"] {
        display: none;
    }

    /* Sidebar sample question buttons */
    [data-testid="stSidebar"] button {
        font-size: 0.85em !important;
        text-align: left !important;
    }

    /* Make expander full width */
    [data-testid="stExpander"] {
        width: 100% !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Initialization (cached) ─────────────────────────────────
@st.cache_resource(show_spinner="Loading documents & building retriever …")
def initialize_pipeline():
    """Load docs, chunk, build retriever & LLM chain once."""
    documents = load_documents()
    chunks = split_documents(documents)
    retriever = build_retriever(chunks)
    chain = build_rag_chain()
    return documents, chunks, retriever, chain


documents, chunks, retriever, rag_chain = initialize_pipeline()


# ── Sidebar ──────────────────────────────────────────────────
with st.sidebar:
    st.header("ℹ️ System Info")

    info_col1, info_col2 = st.columns(2)
    with info_col1:
        st.metric("Documents", len(documents))
    with info_col2:
        st.metric("Chunks", len(chunks))

    st.markdown(f"**Model:** `{AZURE_MODEL}`")
    st.markdown(
        f"**LLM mode:** `Azure OpenAI`"
    )

    st.divider()

    st.subheader("📄 Loaded Sources")
    for doc in documents:
        name = Path(doc.metadata.get("source", "")).name
        st.markdown(f"- `{name}`")

    st.divider()

    st.subheader("💡 Quick Questions")
    sample_questions = [
        "How many annual leave days do employees get?",
        "What is the maternity leave policy?",
        "What are the standard working hours?",
        "What is the dress code policy?",
        "How does the probation period work?",
    ]
    for q in sample_questions:
        if st.button(q, key=f"sample_{q}", use_container_width=True):
            st.session_state["prefill_question"] = q

    st.divider()

    # Clear and reload in sidebar too
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.chat_history = []
        st.rerun()

    if st.button("🔄 Reload Documents", use_container_width=True):
        initialize_pipeline.clear()
        st.rerun()


# ── Chat history ─────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ── Header ───────────────────────────────────────────────────
st.markdown(
    """
    <div class="main-header">
        <h1>📋 HR Policy Assistant</h1>
        <p style="color: #666; margin-top: -10px;">
            Ask any question about company HR policies. Answers are grounded in the uploaded policy documents.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Render chat history ──────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"], unsafe_allow_html=True)
        if msg["role"] == "assistant" and msg.get("sources"):
            source_html = " ".join(
                f'<span class="source-badge">{s}</span>' for s in msg["sources"]
            )
            st.markdown(f"**Sources:** {source_html}", unsafe_allow_html=True)

            if msg.get("retrieved_chunks"):
                with st.expander("🔍 Retrieved chunks"):
                    for i, chunk in enumerate(msg["retrieved_chunks"], 1):
                        st.markdown(
                            f'<div class="chunk-preview"><strong>Chunk {i}</strong><br/>{chunk}</div>',
                            unsafe_allow_html=True,
                        )

# ── Handle prefilled question from sidebar ───────────────────
prefill = st.session_state.pop("prefill_question", None)

# ── Chat input ───────────────────────────────────────────────
user_input = st.chat_input("Ask a question about HR policies …")
question = prefill or user_input

if question:
    # Display user message
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Generate answer
    with st.chat_message("assistant"):
        with st.spinner("Thinking …"):
            answer, docs = answer_question(
                rag_chain, retriever, question, st.session_state.chat_history
            )

        # Update conversation history
        st.session_state.chat_history.append(HumanMessage(content=question))
        st.session_state.chat_history.append(AIMessage(content=answer))

        sources = sorted({Path(d.metadata.get("source", "")).name for d in docs})
        retrieved_chunks = [d.page_content for d in docs]

        # Render answer
        st.markdown(
            f'<div class="chat-answer">{answer}</div>', unsafe_allow_html=True
        )

        # Render sources
        if sources:
            source_html = " ".join(
                f'<span class="source-badge">{s}</span>' for s in sources
            )
            st.markdown(f"**Sources:** {source_html}", unsafe_allow_html=True)

        # Expandable retrieved chunks
        if retrieved_chunks:
            with st.expander("🔍 Retrieved chunks"):
                for i, chunk in enumerate(retrieved_chunks, 1):
                    st.markdown(
                        f'<div class="chunk-preview"><strong>Chunk {i}</strong><br/>{chunk}</div>',
                        unsafe_allow_html=True,
                    )

        # Save to history
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": f'<div class="chat-answer">{answer}</div>',
                "sources": sources,
                "retrieved_chunks": retrieved_chunks,
            }
        )