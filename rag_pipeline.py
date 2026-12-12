"""RAG Pipeline: Embeddings, ChromaDB Vector Store, Semantic Retrieval, and Grounded Groq LLM.

Enforces strict context-only answering with similarity thresholding and exact
fallback responses when the dataset does not contain sufficient evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import chromadb
import groq
from groq import Groq
from sentence_transformers import SentenceTransformer

from config import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_GROQ_MODEL,
    DEFAULT_SIMILARITY_THRESHOLD,
    DEFAULT_TOP_K,
    FALLBACK_RESPONSE,
    GROQ_API_KEY,
    LLM_MAX_TOKENS,
    LLM_TEMPERATURE,
    VECTORSTORE_DIR,
)
from ingest import DocumentRecord

SYSTEM_PROMPT = f"""You are a strict dataset-grounded Question Answering assistant.
Your ONLY knowledge source is the [Context Records] provided in the user message.

MANDATORY RULES:
1. Answer ONLY using facts explicitly stated in [Context Records]. Do NOT use any outside knowledge, training data, assumptions, or extrapolation.
2. If [Context Records] does not contain sufficient information to answer the question, you MUST respond with this EXACT sentence and nothing else:
{FALLBACK_RESPONSE}
3. If a question asks multiple things and only part of it is supported by [Context Records], answer ONLY the supported part and explicitly state that the unsupported part is not in the provided dataset. If the core question cannot be answered from [Context Records], respond with the exact fallback sentence above.
4. Cite the record ID (e.g., [FAQ-008] or [ROW-5]) for facts you state from the context.
5. Keep answers concise, clear, and factual. Never invent numbers, dates, names, or policies."""


@dataclass
class RetrievedRecord:
    """A single retrieved document with similarity score and preserved metadata."""

    doc_id: str
    text: str
    metadata: dict[str, Any]
    similarity: float
    distance: float


@dataclass
class RAGResponse:
    """Structured output returned by the RAG pipeline."""

    answer: str
    is_grounded: bool
    used_fallback: bool
    retrieved_records: list[RetrievedRecord] = field(default_factory=list)
    qualified_count: int = 0
    top_similarity: float = 0.0
    model_used: str = ""
    error_message: str | None = None


def collection_name_for_hash(dataset_hash: str) -> str:
    """Generate a valid, unique ChromaDB collection name for a dataset hash."""
    return f"rag_{dataset_hash[:12]}"


class RAGPipeline:
    """Manages embeddings, persistent ChromaDB collections, retrieval, and Groq generation."""

    def __init__(
        self,
        embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
        vectorstore_dir: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.embedding_model_name = embedding_model_name
        self.vectorstore_path = str(vectorstore_dir or VECTORSTORE_DIR)
        self.api_key = (api_key if api_key is not None else GROQ_API_KEY).strip()

        self._embedder: SentenceTransformer | None = None
        self._chroma_client = chromadb.PersistentClient(path=self.vectorstore_path)

    @property
    def embedder(self) -> SentenceTransformer:
        """Lazy-load the SentenceTransformer embedding model."""
        if self._embedder is None:
            self._embedder = SentenceTransformer(self.embedding_model_name)
        return self._embedder

    def index_documents(
        self,
        records: list[DocumentRecord],
        dataset_hash: str,
        dataset_name: str,
        force_reindex: bool = False,
    ) -> tuple[str, bool]:
        """Index DocumentRecords into a dataset-isolated ChromaDB collection.

        Args:
            records: Cleaned DocumentRecords from ingest_dataset.
            dataset_hash: Deterministic SHA-256 hash of the cleaned dataset.
            dataset_name: Human-readable dataset filename.
            force_reindex: If True, deletes and rebuilds the collection.

        Returns:
            Tuple of (collection_name, was_newly_indexed).
        """
        if not records:
            raise ValueError("Cannot index an empty list of documents.")

        col_name = collection_name_for_hash(dataset_hash)
        existing_names = [c.name for c in self._chroma_client.list_collections()]

        if col_name in existing_names and not force_reindex:
            existing_col = self._chroma_client.get_collection(name=col_name)
            if existing_col.count() == len(records):
                return col_name, False
            # Count mismatch -> rebuild safely
            self._chroma_client.delete_collection(name=col_name)
        elif col_name in existing_names and force_reindex:
            self._chroma_client.delete_collection(name=col_name)

        collection = self._chroma_client.create_collection(
            name=col_name,
            metadata={
                "hnsw:space": "cosine",
                "dataset_hash": dataset_hash,
                "dataset_name": dataset_name,
                "embedding_model": self.embedding_model_name,
            },
        )

        texts = [rec.text for rec in records]
        embeddings = self.embedder.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

        batch_size = 100
        for start in range(0, len(records), batch_size):
            batch = records[start : start + batch_size]
            collection.add(
                ids=[rec.doc_id for rec in batch],
                documents=[rec.text for rec in batch],
                metadatas=[rec.metadata for rec in batch],
                embeddings=embeddings[start : start + batch_size],
            )

        return col_name, True

    def retrieve(
        self,
        query: str,
        collection_name: str,
        top_k: int = DEFAULT_TOP_K,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    ) -> tuple[list[RetrievedRecord], list[RetrievedRecord]]:
        """Retrieve top-k candidates and filter by calibrated similarity threshold.

        Returns:
            Tuple of (all_top_k_candidates, qualified_records_above_threshold).
        """
        clean_query = query.strip()
        if not clean_query:
            raise ValueError("Query cannot be empty.")

        collection = self._chroma_client.get_collection(name=collection_name)
        total_docs = collection.count()
        if total_docs == 0:
            return [], []

        n_results = max(1, min(top_k, total_docs))
        query_embedding = self.embedder.encode(
            [clean_query],
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

        results = collection.query(
            query_embeddings=query_embedding,
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        ids = results.get("ids", [[]])[0]
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]

        candidates: list[RetrievedRecord] = []
        for doc_id, text, meta, dist in zip(ids, docs, metas, dists):
            # ChromaDB cosine distance = 1 - cosine_similarity
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            candidates.append(
                RetrievedRecord(
                    doc_id=doc_id,
                    text=text,
                    metadata=meta or {},
                    similarity=similarity,
                    distance=float(dist),
                )
            )

        candidates.sort(key=lambda r: r.similarity, reverse=True)
        qualified = [r for r in candidates if r.similarity >= similarity_threshold]
        return candidates, qualified

    def _build_grounded_prompt(
        self,
        query: str,
        records: list[RetrievedRecord],
    ) -> str:
        """Format retrieved records and user question into a strict grounded prompt."""
        context_blocks: list[str] = []
        for idx, rec in enumerate(records, start=1):
            record_id = rec.metadata.get("record_id", f"REC-{idx}")
            row_num = rec.metadata.get("row_number", "?")
            context_blocks.append(
                f"--- Record {idx} [ID: {record_id} | Row: {row_num} | Similarity: {rec.similarity:.3f}] ---\n{rec.text}"
            )

        context_str = "\n\n".join(context_blocks)
        return (
            f"[Context Records]\n{context_str}\n\n"
            f"[User Question]\n{query.strip()}\n\n"
            f"Answer strictly using [Context Records] above. "
            f"If the answer is not in [Context Records], output exactly:\n{FALLBACK_RESPONSE}"
        )

    def _call_groq(
        self,
        user_prompt: str,
        model_name: str,
    ) -> str:
        """Send grounded prompt to Groq LLM with explicit API error handling."""
        if not self.api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not configured. Add it to your .env file or enter it in the sidebar."
            )

        client = Groq(api_key=self.api_key)
        try:
            completion = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=LLM_TEMPERATURE,
                max_tokens=LLM_MAX_TOKENS,
            )
            content = completion.choices[0].message.content or ""
            return content.strip()
        except groq.AuthenticationError as exc:
            raise RuntimeError(
                "Groq authentication failed. Please verify your GROQ_API_KEY."
            ) from exc
        except groq.RateLimitError as exc:
            raise RuntimeError(
                "Groq API rate limit reached. Please wait a moment and try again."
            ) from exc
        except groq.APIConnectionError as exc:
            raise RuntimeError(
                "Unable to connect to Groq API. Check your internet connection."
            ) from exc
        except groq.APIStatusError as exc:
            raise RuntimeError(
                f"Groq API returned status {exc.status_code}: {exc.message}"
            ) from exc

    def answer_question(
        self,
        query: str,
        collection_name: str,
        top_k: int = DEFAULT_TOP_K,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        model_name: str = DEFAULT_GROQ_MODEL,
    ) -> RAGResponse:
        """Run full RAG pipeline: retrieve -> threshold check -> Groq LLM -> grounding check."""
        try:
            candidates, qualified = self.retrieve(
                query=query,
                collection_name=collection_name,
                top_k=top_k,
                similarity_threshold=similarity_threshold,
            )
        except ValueError as exc:
            return RAGResponse(
                answer=FALLBACK_RESPONSE,
                is_grounded=False,
                used_fallback=True,
                error_message=str(exc),
            )

        top_sim = candidates[0].similarity if candidates else 0.0

        # Stage 1 Grounding Gate: If no record passes similarity threshold, skip LLM
        if not qualified:
            return RAGResponse(
                answer=FALLBACK_RESPONSE,
                is_grounded=False,
                used_fallback=True,
                retrieved_records=candidates,
                qualified_count=0,
                top_similarity=top_sim,
                model_used=model_name,
            )

        # Stage 2 Grounding Gate: Send ONLY qualified context + question to Groq LLM
        prompt = self._build_grounded_prompt(query, qualified)
        try:
            raw_answer = self._call_groq(prompt, model_name=model_name)
        except RuntimeError as exc:
            return RAGResponse(
                answer="",
                is_grounded=False,
                used_fallback=False,
                retrieved_records=qualified,
                qualified_count=len(qualified),
                top_similarity=top_sim,
                model_used=model_name,
                error_message=str(exc),
            )

        # Normalize fallback if the LLM returned the fallback phrase
        normalized = raw_answer.strip().strip('"').strip("'")
        if normalized == FALLBACK_RESPONSE or FALLBACK_RESPONSE in normalized and len(normalized) < len(FALLBACK_RESPONSE) + 15:
            return RAGResponse(
                answer=FALLBACK_RESPONSE,
                is_grounded=False,
                used_fallback=True,
                retrieved_records=qualified,
                qualified_count=len(qualified),
                top_similarity=top_sim,
                model_used=model_name,
            )

        return RAGResponse(
            answer=raw_answer,
            is_grounded=True,
            used_fallback=False,
            retrieved_records=qualified,
            qualified_count=len(qualified),
            top_similarity=top_sim,
            model_used=model_name,
        )
