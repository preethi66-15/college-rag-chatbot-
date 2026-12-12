"""Automated test suite for the RAG-Based Dataset Chatbot.

Covers dataset ingestion (CSV/JSON), cleaning, deduplication, error handling,
vector indexing, collection isolation, semantic retrieval, similarity thresholding,
and strict grounding/fallback behavior.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from config import DEFAULT_DATASET_PATH, FALLBACK_RESPONSE
from ingest import ingest_dataset
from rag_pipeline import RAGPipeline, collection_name_for_hash


@pytest.fixture(scope="module")
def temp_vectorstore(tmp_path_factory):
    """Isolated temporary ChromaDB directory for tests."""
    return str(tmp_path_factory.mktemp("vectorstore_test"))


@pytest.fixture(scope="module")
def pipeline(temp_vectorstore):
    """Shared RAGPipeline instance with temporary vectorstore."""
    return RAGPipeline(vectorstore_dir=temp_vectorstore, api_key="test-key-placeholder")


def test_ingest_default_csv():
    """Verify the default college_faq.csv loads cleanly with expected metadata."""
    records, stats, df = ingest_dataset(DEFAULT_DATASET_PATH)
    assert stats.file_type == "csv"
    assert stats.clean_row_count == 32
    assert stats.empty_rows_removed == 0
    assert stats.duplicates_removed == 0
    assert len(records) == 32
    assert records[0].metadata["record_id"] == "FAQ-001"
    assert records[0].metadata["row_number"] == 1
    assert "Question:" in records[0].text
    assert "Answer:" in records[0].text


def test_csv_cleaning_missing_and_duplicates(tmp_path: Path):
    """Verify missing values and duplicate rows are cleaned while preserving row numbers."""
    csv_content = (
        "id,category,question,answer\n"
        "1,Fees,What is the fee?,INR 1000\n"
        "2,Fees,,INR 2000\n"  # Missing question -> should be dropped
        "3,Fees,What is the fee?,INR 1000\n"  # Duplicate Q&A -> should be dropped
        "4,Hostel,   ,   \n"  # Whitespace only -> should be dropped
        "5,Hostel,Are hostels AC?,Yes AC rooms are available.\n"
    )
    csv_file = tmp_path / "messy.csv"
    csv_file.write_text(csv_content, encoding="utf-8")

    records, stats, _ = ingest_dataset(csv_file)
    assert stats.raw_row_count == 5
    assert stats.empty_rows_removed == 2
    assert stats.duplicates_removed == 1
    assert stats.clean_row_count == 2
    assert [r.metadata["row_number"] for r in records] == [1, 5]


def test_json_ingestion_formats(tmp_path: Path):
    """Verify both list-of-dicts and wrapped JSON formats ingest properly."""
    payload = {
        "records": [
            {"id": "J1", "question": "Library hours?", "answer": "8 AM to 10 PM."},
            {"id": "J2", "question": "Library hours?", "answer": "8 AM to 10 PM."},
            {"id": "J3", "question": "Bus routes?", "answer": "22 bus routes."},
        ]
    }
    json_file = tmp_path / "faq.json"
    json_file.write_text(json.dumps(payload), encoding="utf-8")

    records, stats, _ = ingest_dataset(json_file)
    assert stats.file_type == "json"
    assert stats.raw_row_count == 3
    assert stats.duplicates_removed == 1
    assert stats.clean_row_count == 2


def test_ingest_error_handling(tmp_path: Path):
    """Verify malformed, empty, missing, and unsupported files raise ValueError."""
    # Missing file
    with pytest.raises(ValueError, match="not found"):
        ingest_dataset(tmp_path / "missing.csv")

    # Empty file
    empty_file = tmp_path / "empty.csv"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        ingest_dataset(empty_file)

    # Unsupported extension
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported file format"):
        ingest_dataset(txt_file)

    # Malformed JSON
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="Failed to parse JSON"):
        ingest_dataset(bad_json)

    # File-like BytesIO empty
    with pytest.raises(ValueError, match="empty"):
        ingest_dataset(io.BytesIO(b""), filename="empty_upload.csv")


def test_collection_isolation_and_reindexing(pipeline: RAGPipeline, tmp_path: Path):
    """Verify different datasets get distinct collections and force_reindex rebuilds safely."""
    records_a, stats_a, _ = ingest_dataset(DEFAULT_DATASET_PATH)
    col_a, created_a = pipeline.index_documents(records_a, stats_a.dataset_hash, stats_a.source_name)
    assert created_a is True

    # Calling again without force_reindex should reuse cached index
    col_a_again, created_a_again = pipeline.index_documents(records_a, stats_a.dataset_hash, stats_a.source_name)
    assert col_a_again == col_a
    assert created_a_again is False

    # Calling with force_reindex=True should rebuild
    col_a_reindexed, created_re = pipeline.index_documents(
        records_a, stats_a.dataset_hash, stats_a.source_name, force_reindex=True
    )
    assert col_a_reindexed == col_a
    assert created_re is True

    # Different dataset gets a different collection name
    other_csv = tmp_path / "other.csv"
    other_csv.write_text("question,answer\nWhat is X?,X is Y.\n", encoding="utf-8")
    records_b, stats_b, _ = ingest_dataset(other_csv)
    col_b, _ = pipeline.index_documents(records_b, stats_b.dataset_hash, stats_b.source_name)
    assert col_b != col_a
    assert col_b == collection_name_for_hash(stats_b.dataset_hash)


def test_semantic_retrieval_and_threshold(pipeline: RAGPipeline):
    """Verify relevant records rank at the top and out-of-dataset queries fall below threshold."""
    records, stats, _ = ingest_dataset(DEFAULT_DATASET_PATH)
    col_name, _ = pipeline.index_documents(records, stats.dataset_hash, stats.source_name)

    # Direct factual query
    candidates, qualified = pipeline.retrieve(
        "What is the annual tuition fee for B.Tech CSE?",
        collection_name=col_name,
        top_k=4,
        similarity_threshold=0.35,
    )
    assert len(candidates) == 4
    assert len(qualified) >= 1
    assert candidates[0].metadata["record_id"] == "FAQ-008"

    # Paraphrased query
    _, qualified_para = pipeline.retrieve(
        "How much attendance do I need so I am not detained from exams?",
        collection_name=col_name,
        top_k=4,
        similarity_threshold=0.35,
    )
    assert any(r.metadata["record_id"] == "FAQ-029" for r in qualified_para)

    # Out-of-dataset query should have low similarity and no qualified records
    _, qualified_oos = pipeline.retrieve(
        "Who won the 2022 FIFA World Cup final?",
        collection_name=col_name,
        top_k=4,
        similarity_threshold=0.35,
    )
    assert len(qualified_oos) == 0


def test_fallback_on_out_of_dataset_without_llm_call(pipeline: RAGPipeline):
    """Out-of-dataset questions below threshold must return exact fallback without calling Groq."""
    records, stats, _ = ingest_dataset(DEFAULT_DATASET_PATH)
    col_name, _ = pipeline.index_documents(records, stats.dataset_hash, stats.source_name)

    with patch.object(pipeline, "_call_groq") as mock_groq:
        resp = pipeline.answer_question(
            "What is the recipe for chocolate chip cookies?",
            collection_name=col_name,
            similarity_threshold=0.35,
        )
        mock_groq.assert_not_called()
        assert resp.used_fallback is True
        assert resp.is_grounded is False
        assert resp.answer == FALLBACK_RESPONSE


def test_missing_api_key_error_handling(temp_vectorstore: str):
    """Missing GROQ_API_KEY should return a clear error_message for in-dataset queries."""
    no_key_pipeline = RAGPipeline(vectorstore_dir=temp_vectorstore, api_key="")
    records, stats, _ = ingest_dataset(DEFAULT_DATASET_PATH)
    col_name, _ = no_key_pipeline.index_documents(records, stats.dataset_hash, stats.source_name)

    resp = no_key_pipeline.answer_question(
        "What is the tuition fee for B.Tech CSE?",
        collection_name=col_name,
        similarity_threshold=0.35,
    )
    assert resp.error_message is not None
    assert "GROQ_API_KEY" in resp.error_message


def test_empty_query_validation(pipeline: RAGPipeline):
    """Empty or whitespace-only queries should return fallback with validation error."""
    records, stats, _ = ingest_dataset(DEFAULT_DATASET_PATH)
    col_name, _ = pipeline.index_documents(records, stats.dataset_hash, stats.source_name)

    resp = pipeline.answer_question("   ", collection_name=col_name)
    assert resp.used_fallback is True
    assert resp.error_message == "Query cannot be empty."


def test_grounded_response_with_mocked_groq(pipeline: RAGPipeline):
    """Verify full answer_question flow when Groq returns a grounded answer."""
    records, stats, _ = ingest_dataset(DEFAULT_DATASET_PATH)
    col_name, _ = pipeline.index_documents(records, stats.dataset_hash, stats.source_name)

    mock_completion = MagicMock()
    mock_completion.choices = [
        MagicMock(message=MagicMock(content="The annual tuition fee for B.Tech CSE is INR 165000 [FAQ-008]."))
    ]

    with patch("rag_pipeline.Groq") as mock_groq_cls:
        mock_groq_cls.return_value.chat.completions.create.return_value = mock_completion
        resp = pipeline.answer_question(
            "What is the B.Tech CSE tuition fee?",
            collection_name=col_name,
            similarity_threshold=0.35,
        )
        assert resp.is_grounded is True
        assert resp.used_fallback is False
        assert "165000" in resp.answer
        assert resp.qualified_count >= 1
