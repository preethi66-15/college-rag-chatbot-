"""Streamlit UI for the RAG-Based Dataset Chatbot.

Provides dataset upload (CSV/JSON), cleaning & indexing statistics,
configurable Groq LLM and retrieval parameters, suggested questions,
conversation history, source record inspection, and strict grounding states.
"""

from __future__ import annotations

import streamlit as st

from config import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_GROQ_MODEL,
    DEFAULT_SIMILARITY_THRESHOLD,
    DEFAULT_TOP_K,
    DEFAULT_DATASET_PATH,
    FALLBACK_RESPONSE,
    GROQ_API_KEY,
    SUPPORTED_GROQ_MODELS,
)
from ingest import DatasetStats, ingest_dataset
from rag_pipeline import RAGPipeline, RAGResponse

st.set_page_config(
    page_title="CampusRAG | Dataset-Grounded AI Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle custom styling for badges and source cards
st.markdown(
    """
    <style>
    .status-badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-bottom: 0.4rem;
    }
    .badge-grounded {
        background-color: #dcfce7;
        color: #166534;
        border: 1px solid #86efac;
    }
    .badge-fallback {
        background-color: #fef3c7;
        color: #92400e;
        border: 1px solid #fcd34d;
    }
    .source-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 0.5rem;
        padding: 0.75rem 1rem;
        margin-bottom: 0.6rem;
        font-size: 0.9rem;
    }
    .source-meta {
        color: #475569;
        font-size: 0.8rem;
        font-weight: 600;
        margin-bottom: 0.35rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading SentenceTransformer & ChromaDB...")
def get_pipeline(embedding_model: str) -> RAGPipeline:
    """Cache the embedding model and ChromaDB client across Streamlit reruns."""
    pipeline = RAGPipeline(embedding_model_name=embedding_model)
    # Trigger lazy load once inside cached resource
    _ = pipeline.embedder
    return pipeline


def init_session_state() -> None:
    """Initialize Streamlit session state variables."""
    defaults = {
        "messages": [],
        "dataset_stats": None,
        "collection_name": None,
        "cleaned_df": None,
        "active_dataset_key": None,
        "pending_question": None,
        "last_index_status": "",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def load_and_index(
    pipeline: RAGPipeline,
    source,
    filename: str,
    force_reindex: bool = False,
) -> None:
    """Ingest a CSV/JSON dataset and index it into its isolated ChromaDB collection."""
    with st.spinner(f"Cleaning and indexing '{filename}'..."):
        records, stats, cleaned_df = ingest_dataset(source, filename=filename)
        col_name, newly_indexed = pipeline.index_documents(
            records=records,
            dataset_hash=stats.dataset_hash,
            dataset_name=stats.source_name,
            force_reindex=force_reindex,
        )
        st.session_state.dataset_stats = stats
        st.session_state.collection_name = col_name
        st.session_state.cleaned_df = cleaned_df
        st.session_state.active_dataset_key = f"{filename}:{stats.dataset_hash}"
        st.session_state.last_index_status = (
            f"Indexed {stats.clean_row_count} records into `{col_name}`"
            if newly_indexed
            else f"Loaded cached index `{col_name}` ({stats.clean_row_count} records)"
        )


def render_source_records(response: RAGResponse) -> None:
    """Render retrieved source records and similarity scores in an expander."""
    records = response.retrieved_records
    if not records:
        return

    label = (
        f"Retrieved Source Records ({len(records)})"
        if not response.used_fallback
        else f"Closest Candidates Below Threshold ({len(records)})"
    )
    with st.expander(label, expanded=False):
        for idx, rec in enumerate(records, start=1):
            meta = rec.metadata
            rec_id = meta.get("record_id", f"REC-{idx}")
            row_num = meta.get("row_number", "?")
            category = meta.get("category", "")
            dept = meta.get("department", "")
            meta_parts = [
                f"#{idx}",
                f"ID: {rec_id}",
                f"Row: {row_num}",
                f"Similarity: {rec.similarity:.3f}",
            ]
            if category:
                meta_parts.append(f"Category: {category}")
            if dept:
                meta_parts.append(f"Dept: {dept}")

            st.markdown(
                f"<div class='source-card'>"
                f"<div class='source-meta'>{' &nbsp;|&nbsp; '.join(meta_parts)}</div>"
                f"<div>{rec.text.replace(chr(10), '<br>')}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )


def render_assistant_message(msg: dict) -> None:
    """Render an assistant chat message with grounding badges and source records."""
    response: RAGResponse | None = msg.get("response")
    if response is None:
        st.markdown(msg["content"])
        return

    if response.error_message:
        st.error(response.error_message)
        render_source_records(response)
        return

    if response.used_fallback:
        st.markdown(
            f"<span class='status-badge badge-fallback'>"
            f"No Grounded Match &bull; Top Similarity: {response.top_similarity:.3f}"
            f"</span>",
            unsafe_allow_html=True,
        )
        st.warning(response.answer)
    else:
        st.markdown(
            f"<span class='status-badge badge-grounded'>"
            f"Grounded in {response.qualified_count} record(s) &bull; "
            f"Top Similarity: {response.top_similarity:.3f} &bull; "
            f"Model: {response.model_used}"
            f"</span>",
            unsafe_allow_html=True,
        )
        st.markdown(response.answer)

    render_source_records(response)


def main() -> None:
    init_session_state()
    pipeline = get_pipeline(DEFAULT_EMBEDDING_MODEL)

    # --- Sidebar ---
    with st.sidebar:
        st.title("⚙️ Configuration")

        st.subheader("1. Dataset Source")
        uploaded_file = st.file_uploader(
            "Upload CSV or JSON dataset",
            type=["csv", "json"],
            help="Upload any FAQ or tabular CSV/JSON file. Each unique dataset is indexed in its own isolated ChromaDB collection.",
        )

        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            reindex_clicked = st.button("🔄 Re-index", use_container_width=True)
        with col_btn2:
            clear_chat_clicked = st.button("🗑️ Clear Chat", use_container_width=True)

        if clear_chat_clicked:
            st.session_state.messages = []
            st.rerun()

        # Load uploaded or default dataset
        try:
            if uploaded_file is not None:
                file_sig = f"upload:{uploaded_file.name}:{uploaded_file.size}"
                if st.session_state.active_dataset_key is None or not st.session_state.active_dataset_key.startswith(uploaded_file.name) or reindex_clicked:
                    load_and_index(
                        pipeline,
                        uploaded_file,
                        filename=uploaded_file.name,
                        force_reindex=reindex_clicked,
                    )
            else:
                if st.session_state.collection_name is None or reindex_clicked:
                    load_and_index(
                        pipeline,
                        DEFAULT_DATASET_PATH,
                        filename=DEFAULT_DATASET_PATH.name,
                        force_reindex=reindex_clicked,
                    )
        except ValueError as exc:
            st.error(f"Dataset Error: {exc}")
        except Exception as exc:
            st.error(f"Indexing Error: {exc}")

        if st.session_state.last_index_status:
            st.success(st.session_state.last_index_status)

        # Dataset Statistics
        stats: DatasetStats | None = st.session_state.dataset_stats
        if stats is not None:
            with st.expander("📊 Dataset Statistics", expanded=True):
                m1, m2 = st.columns(2)
                m1.metric("Indexed Rows", stats.clean_row_count)
                m2.metric("Raw Rows", stats.raw_row_count)
                m3, m4 = st.columns(2)
                m3.metric("Empty Dropped", stats.empty_rows_removed)
                m4.metric("Duplicates Dropped", stats.duplicates_removed)
                st.caption(f"**File:** `{stats.source_name}` ({stats.file_type.upper()})")
                st.caption(f"**Columns:** {', '.join(stats.columns)}")
                if stats.categories:
                    st.caption("**Categories:** " + ", ".join(f"{k} ({v})" for k, v in stats.categories.items()))

            if st.session_state.cleaned_df is not None:
                with st.expander("🔍 Preview Cleaned Data", expanded=False):
                    st.dataframe(
                        st.session_state.cleaned_df.drop(columns=["_orig_row"], errors="ignore").head(10),
                        use_container_width=True,
                    )

        st.divider()
        st.subheader("2. Groq LLM & Retrieval")

        user_api_key = st.text_input(
            "Groq API Key",
            value=GROQ_API_KEY,
            type="password",
            help="Loaded from .env (GROQ_API_KEY) if present. Required to generate answers.",
        )
        pipeline.api_key = user_api_key.strip()

        model_choice = st.selectbox(
            "Groq Model",
            options=SUPPORTED_GROQ_MODELS,
            index=SUPPORTED_GROQ_MODELS.index(DEFAULT_GROQ_MODEL)
            if DEFAULT_GROQ_MODEL in SUPPORTED_GROQ_MODELS
            else 0,
        )

        top_k = st.slider(
            "Top-K Retrieved Records",
            min_value=1,
            max_value=8,
            value=DEFAULT_TOP_K,
            step=1,
        )

        similarity_threshold = st.slider(
            "Similarity Threshold",
            min_value=0.0,
            max_value=0.85,
            value=DEFAULT_SIMILARITY_THRESHOLD,
            step=0.05,
            help="Minimum cosine similarity required to pass records to the LLM. Below this threshold, the exact fallback is returned.",
        )

    # --- Main Chat Interface ---
    st.title("🎓 CampusRAG: Dataset-Grounded Q&A Chatbot")
    st.caption(
        "Answers questions strictly from the loaded CSV/JSON dataset using Sentence Transformers, "
        "ChromaDB semantic search, and Groq open-weight LLMs."
    )
    st.info(
        "**Illustrative Dataset Notice:** The default `data/college_faq.csv` dataset contains "
        "illustrative sample university FAQs for demonstration purposes and does not represent official university policy."
    )

    # Suggested Example Questions
    st.markdown("**Try an example question:**")
    examples = [
        "What is the annual tuition fee for B.Tech CSE and AI & DS?",
        "What merit scholarships are available and how are they renewed?",
        "What are the hostel curfew timings and room fees?",
        "What is the minimum attendance required for exams?",
        "What were the 2025 placement statistics and top recruiters?",
        "Does the university have an Olympic-size swimming pool?",
    ]
    cols = st.columns(3)
    for idx, example in enumerate(examples):
        if cols[idx % 3].button(example, key=f"ex_{idx}", use_container_width=True):
            st.session_state.pending_question = example

    st.divider()

    # Render conversation history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                render_assistant_message(msg)

    # Handle chat input or clicked example button
    user_query = st.chat_input("Ask a question about the dataset...")
    if st.session_state.pending_question:
        user_query = st.session_state.pending_question
        st.session_state.pending_question = None

    if user_query is not None:
        cleaned_query = user_query.strip()
        if not cleaned_query:
            st.warning("Please enter a non-empty question.")
            return

        if not st.session_state.collection_name:
            st.error("No dataset is currently indexed. Please upload or select a valid dataset.")
            return

        # Display user message
        st.session_state.messages.append({"role": "user", "content": cleaned_query})
        with st.chat_message("user"):
            st.markdown(cleaned_query)

        # Generate grounded RAG response
        with st.chat_message("assistant"):
            with st.spinner("Searching dataset and generating grounded answer..."):
                response = pipeline.answer_question(
                    query=cleaned_query,
                    collection_name=st.session_state.collection_name,
                    top_k=top_k,
                    similarity_threshold=similarity_threshold,
                    model_name=model_choice,
                )
            assistant_msg = {
                "role": "assistant",
                "content": response.answer or response.error_message or FALLBACK_RESPONSE,
                "response": response,
            }
            render_assistant_message(assistant_msg)
            st.session_state.messages.append(assistant_msg)


if __name__ == "__main__":
    main()
