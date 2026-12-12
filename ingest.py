"""Dataset ingestion, cleaning, and document conversion module.

Supports loading CSV and JSON datasets, cleaning missing values and duplicates,
computing deterministic dataset fingerprints for isolated vector collections,
and converting rows into searchable documents with preserved metadata.
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

import pandas as pd


@dataclass
class DatasetStats:
    """Summary statistics captured during dataset ingestion and cleaning."""

    source_name: str
    file_type: str
    raw_row_count: int
    empty_rows_removed: int
    duplicates_removed: int
    clean_row_count: int
    columns: list[str]
    categories: dict[str, int] = field(default_factory=dict)
    dataset_hash: str = ""


@dataclass
class DocumentRecord:
    """A cleaned dataset row formatted for embedding and vector storage."""

    doc_id: str
    text: str
    metadata: dict[str, str | int | float | bool]


def _normalize_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Replace whitespace-only or sentinel string values with pandas NA."""
    cleaned = df.copy()
    for col in cleaned.columns:
        if cleaned[col].dtype == object or pd.api.types.is_string_dtype(cleaned[col]):
            cleaned[col] = cleaned[col].apply(
                lambda val: pd.NA
                if pd.isna(val)
                or str(val).strip() == ""
                or str(val).strip().lower() in {"nan", "none", "null", "n/a"}
                else str(val).strip()
            )
    return cleaned


def _extract_json_records(payload: Any) -> list[dict[str, Any]]:
    """Extract a list of row dicts from common JSON dataset structures."""
    if isinstance(payload, list):
        if not all(isinstance(item, dict) for item in payload):
            raise ValueError("JSON array must contain objects (key-value records).")
        return payload

    if isinstance(payload, dict):
        for key in ("data", "records", "faqs", "items", "rows"):
            if key in payload and isinstance(payload[key], list):
                if not all(isinstance(item, dict) for item in payload[key]):
                    raise ValueError(f"JSON '{key}' list must contain objects.")
                return payload[key]
        raise ValueError(
            "JSON object must contain a list under 'data', 'records', 'faqs', 'items', or 'rows'."
        )

    raise ValueError("JSON root must be a list of objects or a dict containing a record list.")


def load_raw_dataframe(
    source: str | Path | BinaryIO,
    filename: str | None = None,
) -> tuple[pd.DataFrame, str, str]:
    """Load a CSV or JSON dataset into a raw pandas DataFrame.

    Args:
        source: File path or binary file-like object (e.g., Streamlit UploadedFile).
        filename: Explicit filename when source is a file-like object.

    Returns:
        Tuple of (DataFrame, resolved_filename, file_type).

    Raises:
        ValueError: If file is missing, empty, malformed, or unsupported format.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise ValueError(f"Dataset file not found: {path}")
        if path.stat().st_size == 0:
            raise ValueError(f"Dataset file is empty: {path.name}")
        resolved_name = filename or path.name
        ext = path.suffix.lower()
        raw_bytes = path.read_bytes()
    else:
        resolved_name = filename or getattr(source, "name", "uploaded_dataset")
        ext = Path(resolved_name).suffix.lower()
        if hasattr(source, "seek"):
            source.seek(0)
        raw_bytes = source.read()
        if not raw_bytes:
            raise ValueError(f"Uploaded file '{resolved_name}' is empty.")

    if ext == ".csv":
        try:
            df = pd.read_csv(io.BytesIO(raw_bytes), dtype=str, keep_default_na=True)
        except Exception as exc:
            raise ValueError(f"Failed to parse CSV file '{resolved_name}': {exc}") from exc
        file_type = "csv"
    elif ext == ".json":
        try:
            payload = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"Failed to parse JSON file '{resolved_name}': {exc}") from exc
        records = _extract_json_records(payload)
        try:
            df = pd.DataFrame(records)
        except Exception as exc:
            raise ValueError(f"Failed to build table from JSON '{resolved_name}': {exc}") from exc
        file_type = "json"
    else:
        raise ValueError(
            f"Unsupported file format '{ext}'. Please provide a .csv or .json dataset."
        )

    if df.empty or len(df.columns) == 0:
        raise ValueError(f"Dataset '{resolved_name}' contains no rows or columns.")

    # Clean column headers
    df.columns = [str(col).strip() for col in df.columns]
    return df, resolved_name, file_type


def clean_dataframe(
    df: pd.DataFrame,
    source_name: str,
    file_type: str,
) -> tuple[pd.DataFrame, DatasetStats]:
    """Clean missing values and duplicate records while preserving original row numbers.

    Args:
        df: Raw DataFrame loaded from CSV or JSON.
        source_name: Name of the source file.
        file_type: 'csv' or 'json'.

    Returns:
        Tuple of (cleaned DataFrame with '_orig_row' column, DatasetStats).
    """
    raw_row_count = len(df)
    working = _normalize_missing_values(df)

    # Preserve 1-based original row reference before dropping rows
    working["_orig_row"] = range(1, raw_row_count + 1)

    feature_cols = [c for c in working.columns if c != "_orig_row"]

    # Identify FAQ-style schema (case-insensitive check for question + answer)
    col_map = {c.lower(): c for c in feature_cols}
    has_qa = "question" in col_map and "answer" in col_map

    if has_qa:
        q_col = col_map["question"]
        a_col = col_map["answer"]
        # Drop rows missing either question or answer in an FAQ dataset
        valid_mask = working[q_col].notna() & working[a_col].notna()
    else:
        # Generic tabular dataset: drop rows where all feature columns are missing
        valid_mask = working[feature_cols].notna().any(axis=1)

    after_empty = working[valid_mask].copy()
    empty_rows_removed = raw_row_count - len(after_empty)

    if after_empty.empty:
        raise ValueError(
            f"Dataset '{source_name}' has no usable rows after removing missing values."
        )

    # Deduplicate records
    before_dedup = len(after_empty)
    if has_qa:
        q_col = col_map["question"]
        a_col = col_map["answer"]
        after_empty["_dedup_q"] = after_empty[q_col].astype(str).str.lower().str.strip()
        after_empty["_dedup_a"] = after_empty[a_col].astype(str).str.lower().str.strip()
        cleaned = after_empty.drop_duplicates(subset=["_dedup_q", "_dedup_a"], keep="first").drop(
            columns=["_dedup_q", "_dedup_a"]
        )
    else:
        cleaned = after_empty.drop_duplicates(subset=feature_cols, keep="first")

    duplicates_removed = before_dedup - len(cleaned)
    cleaned = cleaned.reset_index(drop=True)

    # Compute deterministic content hash for isolated collection management
    canonical_csv = cleaned[feature_cols].fillna("").to_csv(index=False)
    dataset_hash = hashlib.sha256(
        f"{source_name}::{canonical_csv}".encode("utf-8")
    ).hexdigest()

    # Category breakdown if category column exists
    categories: dict[str, int] = {}
    if "category" in col_map:
        cat_col = col_map["category"]
        cat_counts = cleaned[cat_col].fillna("Uncategorized").value_counts()
        categories = {str(k): int(v) for k, v in cat_counts.items()}

    stats = DatasetStats(
        source_name=source_name,
        file_type=file_type,
        raw_row_count=raw_row_count,
        empty_rows_removed=empty_rows_removed,
        duplicates_removed=duplicates_removed,
        clean_row_count=len(cleaned),
        columns=feature_cols,
        categories=categories,
        dataset_hash=dataset_hash,
    )
    return cleaned, stats


def build_documents(
    cleaned_df: pd.DataFrame,
    stats: DatasetStats,
) -> list[DocumentRecord]:
    """Convert cleaned DataFrame rows into searchable DocumentRecords with metadata."""
    feature_cols = stats.columns
    col_map = {c.lower(): c for c in feature_cols}
    has_qa = "question" in col_map and "answer" in col_map

    records: list[DocumentRecord] = []
    short_hash = stats.dataset_hash[:12]

    for _, row in cleaned_df.iterrows():
        orig_row = int(row["_orig_row"])
        record_id = (
            str(row[col_map["id"]])
            if "id" in col_map and pd.notna(row[col_map["id"]])
            else f"ROW-{orig_row}"
        )

        if has_qa:
            q_text = str(row[col_map["question"]])
            a_text = str(row[col_map["answer"]])
            parts: list[str] = []
            if "category" in col_map and pd.notna(row[col_map["category"]]):
                parts.append(f"Category: {row[col_map['category']]}")
            if "department" in col_map and pd.notna(row[col_map["department"]]):
                parts.append(f"Department: {row[col_map['department']]}")
            header = " | ".join(parts)
            doc_text = f"{header}\nQuestion: {q_text}\nAnswer: {a_text}" if header else f"Question: {q_text}\nAnswer: {a_text}"
        else:
            lines = [
                f"{col}: {row[col]}"
                for col in feature_cols
                if pd.notna(row[col])
            ]
            doc_text = "\n".join(lines)

        metadata: dict[str, str | int | float | bool] = {
            "row_number": orig_row,
            "record_id": record_id,
            "dataset_name": stats.source_name,
            "dataset_hash": stats.dataset_hash,
        }

        # Preserve useful columns in metadata (flat primitives for ChromaDB)
        for col in feature_cols:
            val = row[col]
            if pd.notna(val):
                meta_key = col.lower().replace(" ", "_")
                metadata[meta_key] = str(val)[:1000]

        records.append(
            DocumentRecord(
                doc_id=f"{short_hash}_row_{orig_row}",
                text=doc_text,
                metadata=metadata,
            )
        )

    return records


def ingest_dataset(
    source: str | Path | BinaryIO,
    filename: str | None = None,
) -> tuple[list[DocumentRecord], DatasetStats, pd.DataFrame]:
    """End-to-end dataset ingestion: load, clean, and convert to DocumentRecords."""
    raw_df, resolved_name, file_type = load_raw_dataframe(source, filename=filename)
    cleaned_df, stats = clean_dataframe(raw_df, resolved_name, file_type)
    records = build_documents(cleaned_df, stats)
    return records, stats, cleaned_df
