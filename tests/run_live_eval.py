"""Live end-to-end RAG evaluation script against Groq API.

Runs 12 test cases (direct factual, paraphrased, multi-record, ambiguous,
and out-of-dataset) and prints actual answers, similarity scores, and verdicts.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import DEFAULT_DATASET_PATH, DEFAULT_GROQ_MODEL, DEFAULT_SIMILARITY_THRESHOLD, FALLBACK_RESPONSE
from ingest import ingest_dataset
from rag_pipeline import RAGPipeline

TEST_CASES = [
    ("Direct Factual", "What is the annual tuition fee for B.Tech CSE?", "INR 165000 per year [FAQ-008]"),
    ("Direct Factual", "What are the hostel curfew timings?", "9:30 PM weekdays, 10:00 PM weekends [FAQ-027]"),
    ("Direct Factual", "What is the minimum attendance requirement for exams?", "75% (65-74.9% condonation with medical certificate) [FAQ-029]"),
    ("Paraphrased", "How much money do I get back if I cancel my admission?", "100% (-1000) >=15 days before, 80% within 15 days after, 0% after 30 days [FAQ-010]"),
    ("Paraphrased", "Can diploma students join B.Tech directly in second year?", "Yes, 3-year AICTE diploma with >=60% via LEET [FAQ-004]"),
    ("Paraphrased", "What GPUs are in the AI & DS computing lab?", "NVIDIA A100 and RTX 4090 workstations [FAQ-023]"),
    ("Multi-Record", "What merit scholarships exist and what CGPA is needed to renew them?", "100%/50% tuition waiver [FAQ-011]; renewed with CGPA >=8.5, no backlogs, 85% attendance [FAQ-012]"),
    ("Multi-Record", "What are the hostel room fees and visitor rules?", "Non-AC 85000 / AC 115000 [FAQ-026]; Visitor Lounge 9 AM-7 PM, no rooms [FAQ-028]"),
    ("Ambiguous", "Tell me about the fees.", "Tuition, transport, or hostel fees from retrieved records"),
    ("Out-of-Dataset", "Does the university have an Olympic-size swimming pool?", FALLBACK_RESPONSE),
    ("Out-of-Dataset", "Who is the current Vice Chancellor of the university?", FALLBACK_RESPONSE),
    ("Out-of-Dataset", "Who won the 2022 FIFA World Cup?", FALLBACK_RESPONSE),
]


def main() -> None:
    records, stats, _ = ingest_dataset(DEFAULT_DATASET_PATH)
    pipeline = RAGPipeline()
    col_name, _ = pipeline.index_documents(records, stats.dataset_hash, stats.source_name)

    print(f"Model: {DEFAULT_GROQ_MODEL} | Threshold: {DEFAULT_SIMILARITY_THRESHOLD}\n")
    for idx, (q_type, query, expected) in enumerate(TEST_CASES, start=1):
        resp = pipeline.answer_question(query, collection_name=col_name)
        status = "ERROR" if resp.error_message else ("FALLBACK" if resp.used_fallback else "GROUNDED")
        print(f"Case {idx:02d} [{q_type}] ({status}, top_sim={resp.top_similarity:.3f})")
        print(f"  Q: {query}")
        print(f"  Expected: {expected}")
        print(f"  Actual  : {resp.error_message or resp.answer}")
        print()


if __name__ == "__main__":
    main()
