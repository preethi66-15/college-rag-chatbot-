# Test & Calibration Report — CampusRAG

**Project:** RAG-Based Dataset Chatbot (`rag-dataset-chatbot`)  
**Dataset:** `data/college_faq.csv` (32 illustrative College/University FAQ records)  
**Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2` (normalized cosine embeddings)  
**Vector Store:** ChromaDB (`PersistentClient`, `hnsw:space = "cosine"`)  
**Tested Environment:** Python 3.13.5, `pytest 9.2.0`, `chromadb 1.5.9`, `sentence-transformers 6.3.0`, `streamlit 1.68.0`

---

## 1. Automated Unit & Integration Test Suite (`pytest -v`)

All **10 / 10** tests in `tests/test_suite.py` passed (`10 passed in 4.39s`):

| # | Test Name | What Was Verified | Result |
|---|-----------|-------------------|--------|
| 1 | `test_ingest_default_csv` | Loads `data/college_faq.csv` (32 rows), verifies `FAQ-001` metadata & row numbers | **PASSED** |
| 2 | `test_csv_cleaning_missing_and_duplicates` | Drops rows with missing Q/A or whitespace, removes duplicate Q&A, preserves original row numbers `[1, 5]` | **PASSED** |
| 3 | `test_json_ingestion_formats` | Loads wrapped JSON (`{"records": [...]}`), deduplicates, tracks stats | **PASSED** |
| 4 | `test_ingest_error_handling` | Verifies clear `ValueError` for missing file, empty CSV, empty upload, unsupported `.txt`, and malformed JSON | **PASSED** |
| 5 | `test_collection_isolation_and_reindexing` | Verifies distinct datasets get distinct ChromaDB collection names (`rag_<hash[:12]>`) and `force_reindex=True` rebuilds safely | **PASSED** |
| 6 | `test_semantic_retrieval_and_threshold` | Verifies direct, paraphrased, and out-of-dataset retrieval against threshold `0.35` | **PASSED** |
| 7 | `test_fallback_on_out_of_dataset_without_llm_call` | Verifies out-of-dataset query short-circuits before Groq and returns exact fallback string | **PASSED** |
| 8 | `test_missing_api_key_error_handling` | Verifies missing `GROQ_API_KEY` returns a clean configuration error message | **PASSED** |
| 9 | `test_empty_query_validation` | Verifies whitespace-only query returns validation error + fallback | **PASSED** |
| 10 | `test_grounded_response_with_mocked_groq` | Verifies end-to-end `answer_question` flow with mocked Groq completion | **PASSED** |

---

## 2. Empirical Similarity Threshold Calibration (`tests/calibrate_threshold.py`)

Instead of picking an arbitrary threshold, `tests/calibrate_threshold.py` was executed against the 32 indexed FAQ records to measure cosine similarity across 12 queries:

| # | Query Type | Query | Top Retrieved ID | Cosine Similarity | Expected | Verdict |
|---|-----------|-------|-----------------|-------------------|----------|---------|
| 1 | Direct Factual | What is the annual tuition fee for B.Tech CSE? | `FAQ-008` | `0.7639` | `FAQ-008` | **PASS** (Above 0.35) |
| 2 | Direct Factual | What are the hostel curfew timings? | `FAQ-027` | `0.7977` | `FAQ-027` | **PASS** (Above 0.35) |
| 3 | Direct Factual | What is the minimum attendance requirement for exams? | `FAQ-029` | `0.7343` | `FAQ-029` | **PASS** (Above 0.35) |
| 4 | Paraphrased | How much money do I get back if I cancel my admission? | `FAQ-010` | `0.6100` | `FAQ-010` | **PASS** (Above 0.35) |
| 5 | Paraphrased | Can diploma students join B.Tech directly in second year? | `FAQ-004` | `0.6840` | `FAQ-004` | **PASS** (Above 0.35) |
| 6 | Paraphrased | What GPUs are in the AI & DS computing lab? | `FAQ-023` | `0.7135` | `FAQ-023` | **PASS** (Above 0.35) |
| 7 | Multi-Record | What merit scholarships exist and what CGPA is needed to renew them? | `FAQ-012` (top-k includes `FAQ-011`) | `0.7523` | `FAQ-011`, `FAQ-012` | **PASS** (Above 0.35) |
| 8 | Multi-Record | What are the hostel room fees and visitor rules? | `FAQ-026` (top-k includes `FAQ-028`) | `0.6402` | `FAQ-026`, `FAQ-028` | **PASS** (Above 0.35) |
| 9 | Ambiguous | Tell me about the fees. | `FAQ-008` | `0.3741` | `FAQ-008/009/010/025/026` | **PASS** (Above 0.35) |
| 10 | Out-of-Dataset (Domain-adjacent) | Does the university have an Olympic-size swimming pool? | `FAQ-025` | `0.3188` | `FALLBACK` | **PASS** (Blocked < 0.35) |
| 11 | Out-of-Dataset (Domain-adjacent) | Who is the current Vice Chancellor of the university? | `FAQ-025` | `0.2609` | `FALLBACK` | **PASS** (Blocked < 0.35) |
| 12 | Out-of-Dataset (Unrelated) | Who won the 2022 FIFA World Cup? | `FAQ-005` | `0.1344` | `FALLBACK` | **PASS** (Blocked < 0.35) |

### Calibration Summary
- **Lowest In-Dataset Top Similarity:** `0.3741` (broad/ambiguous query)
- **Highest Out-of-Dataset Top Similarity:** `0.3188` (domain-adjacent negative query)
- **Empirical Midpoint:** `0.3465` → **Configured Default Threshold: `0.35`**

---

## 3. Live Groq Generation Note

In this execution environment, `GROQ_API_KEY` was not set, so:
- All retrieval, threshold-gating, out-of-dataset fallback, dataset ingestion/cleaning, and UI rendering behaviors were verified **live**.
- End-to-end Groq LLM completion formatting was verified via **mocked Groq responses** in `test_grounded_response_with_mocked_groq`.
- Once you add your `GROQ_API_KEY` to `.env` (or enter it in the Streamlit sidebar), the live Groq `llama-3.3-70b-versatile` model will generate grounded answers for all queries passing the `0.35` threshold.
