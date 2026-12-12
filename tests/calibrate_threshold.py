"""Threshold calibration script for College FAQ dataset.

Runs 12 representative queries (direct, paraphrased, multi-record, ambiguous,
and out-of-dataset) against ChromaDB to empirically inspect cosine similarity
distributions and justify the chosen similarity threshold.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import DEFAULT_DATASET_PATH
from ingest import ingest_dataset
from rag_pipeline import RAGPipeline

CALIBRATION_QUERIES = [
    ("Direct Factual", "What is the annual tuition fee for B.Tech CSE?", "FAQ-008"),
    ("Direct Factual", "What are the hostel curfew timings?", "FAQ-027"),
    ("Direct Factual", "What is the minimum attendance requirement for exams?", "FAQ-029"),
    ("Paraphrased", "How much money do I get back if I cancel my admission?", "FAQ-010"),
    ("Paraphrased", "Can diploma students join B.Tech directly in second year?", "FAQ-004"),
    ("Paraphrased", "What GPUs are in the AI & DS computing lab?", "FAQ-023"),
    ("Multi-Record", "What merit scholarships exist and what CGPA is needed to renew them?", "FAQ-011, FAQ-012"),
    ("Multi-Record", "What are the hostel room fees and visitor rules?", "FAQ-026, FAQ-028"),
    ("Ambiguous", "Tell me about the fees.", "FAQ-008/009/010/025/026"),
    ("Out-of-Dataset (Domain-adjacent)", "Does the university have an Olympic-size swimming pool?", "FALLBACK"),
    ("Out-of-Dataset (Domain-adjacent)", "Who is the current Vice Chancellor of the university?", "FALLBACK"),
    ("Out-of-Dataset (Unrelated)", "Who won the 2022 FIFA World Cup?", "FALLBACK"),
]


def main() -> None:
    records, stats, _ = ingest_dataset(DEFAULT_DATASET_PATH)
    pipeline = RAGPipeline()
    col_name, _ = pipeline.index_documents(records, stats.dataset_hash, stats.source_name)

    print(f"Indexed {stats.clean_row_count} records into {col_name}\n")
    print(f"{'Type':<30} | {'Top Sim':>7} | {'Top ID':<8} | {'Expected':<18} | Query")
    print("-" * 110)

    in_scores = []
    oos_scores = []

    for q_type, query, expected in CALIBRATION_QUERIES:
        candidates, _ = pipeline.retrieve(query, collection_name=col_name, top_k=4, similarity_threshold=0.0)
        top_sim = candidates[0].similarity if candidates else 0.0
        top_id = candidates[0].metadata.get("record_id", "?") if candidates else "?"
        print(f"{q_type:<30} | {top_sim:>7.4f} | {top_id:<8} | {expected:<18} | {query}")

        if q_type.startswith("Out-of-Dataset"):
            oos_scores.append(top_sim)
        else:
            in_scores.append(top_sim)

    print("-" * 110)
    print(f"In-dataset min top similarity : {min(in_scores):.4f}")
    print(f"Out-of-dataset max similarity : {max(oos_scores):.4f}")
    midpoint = (min(in_scores) + max(oos_scores)) / 2
    print(f"Calibrated midpoint           : {midpoint:.4f}")


if __name__ == "__main__":
    main()
