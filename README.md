# CampusRAG — RAG-Based Dataset Chatbot

**Live Demo:** [https://preethiragchatbot.streamlit.app](https://preethiragchatbot.streamlit.app)  
**GitHub Repository:** [https://github.com/preethi66-15/college-rag-chatbot-](https://github.com/preethi66-15/college-rag-chatbot-)

A production-structured, strictly grounded Retrieval-Augmented Generation (RAG) chatbot built with **Python, Pandas, Sentence Transformers, ChromaDB, Groq (open-weight LLMs), and Streamlit**.

Designed as an end-to-end AI/ML Trainee placement project for **SimplyFI Softech India Pvt. Ltd.**, demonstrating semantic retrieval, persistent vector storage, dataset-isolated indexing, and strict anti-hallucination guardrails.

> **Illustrative Dataset Disclaimer:** The included `data/college_faq.csv` dataset (32 records across 9 university categories) contains illustrative sample data created for demonstration purposes and does not represent official university policy.

---

## Architecture

```text
User Question
     │
     ▼
SentenceTransformer (all-MiniLM-L6-v2, normalized embeddings)
     │
     ▼
ChromaDB Persistent Vector Store (cosine similarity, dataset-isolated collection)
     │
     ▼
Top-K Retrieval + Calibrated Similarity Threshold Gate
     ├── Below threshold ──▶ Exact Fallback: "I could not find this information in the provided dataset."
     │
     ▼ (Qualified records >= threshold)
Strict Grounded Prompt (temperature = 0.0, context-only rules)
     │
     ▼
Groq Open-Weight LLM (openai/gpt-oss-120b)
     │
     ▼
Post-Generation Grounding Check ──▶ Answer with Record Citations & Source Expanders (Streamlit UI)
```

---

## Key Features & Engineering Decisions

1. **CSV & JSON Ingestion + Cleaning (`ingest.py`)**:
   - Loads `.csv` and `.json` datasets (supports list-of-objects and wrapped `data`/`records`/`faqs`/`items` JSON schemas).
   - Normalizes whitespace and sentinel strings (`nan`, `null`, `none`, `n/a`), drops unusable missing rows, and removes duplicates while preserving 1-based original row numbers (`_orig_row`) and record IDs (`FAQ-001`, etc.).
2. **Dataset-Isolated Vector Collections (`rag_pipeline.py`)**:
   - Computes a SHA-256 content hash for every cleaned dataset so each dataset maps to its own ChromaDB collection (`rag_<hash[:12]>`). Uploading a new dataset never mixes vectors from a previous dataset.
   - Supports safe re-indexing (`force_reindex=True`) and cached collection reuse.
3. **Two-Stage Anti-Hallucination & Grounding**:
   - **Stage 1 (Retrieval Gate):** Queries with top cosine similarity below the calibrated threshold short-circuit immediately and return the exact fallback sentence without calling the LLM.
   - **Stage 2 (Generation Gate):** Sends *only* the qualified retrieved records and user question to Groq at `temperature=0.0` with a strict system prompt forbidding outside knowledge or extrapolation.
4. **Polished Streamlit UI (`app.py`)**:
   - Sidebar for CSV/JSON upload, safe re-indexing, dataset cleaning statistics, data preview, Groq API key input, model selection, `top_k`, and similarity threshold controls.
   - Main chat interface with suggested example questions, conversation history, grounded/fallback status badges, and expandable source record cards with similarity scores.

---

## Project Structure

```text
rag-dataset-chatbot/
├── app.py                     # Streamlit chat interface & sidebar controls
├── config.py                  # Environment loading, model defaults, constants
├── ingest.py                  # CSV/JSON loading, cleaning, deduplication, document builder
├── rag_pipeline.py            # SentenceTransformer, ChromaDB, retrieval, Groq LLM integration
├── data/
│   └── college_faq.csv        # Illustrative 32-row College/University FAQ dataset
├── vectorstore/               # Persistent ChromaDB storage (gitignored contents)
├── tests/
│   ├── test_suite.py          # Automated pytest unit & integration tests
│   └── calibrate_threshold.py # Empirical similarity threshold calibration script
├── screenshots/               # Application UI screenshots
├── requirements.txt
├── test_report.md             # Documented test cases, calibration results, & verdicts
├── .env.example               # Environment variable template
├── .gitignore
└── README.md
```

---

## Setup & Installation

### 1. Clone & Create Virtual Environment
```bash
git clone https://github.com/preethi66-15/rag-dataset-chatbot.git
cd rag-dataset-chatbot
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables (Groq API Key)
1. Create a free API key at [https://console.groq.com/keys](https://console.groq.com/keys).
2. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
3. Edit `.env` and set your key:
   ```env
   GROQ_API_KEY=gsk_your_actual_key_here
   GROQ_MODEL=openai/gpt-oss-120b
   EMBEDDING_MODEL=all-MiniLM-L6-v2
   TOP_K=4
   SIMILARITY_THRESHOLD=0.35
   ```
   *(You can also enter or override `GROQ_API_KEY` directly in the Streamlit sidebar.)*

---

## Running the Application

```bash
streamlit run app.py
```
Then open `http://localhost:8501` in your browser.

---

## Running Tests & Calibration

```bash
# Run automated pytest suite
pytest -v

# Run empirical similarity threshold calibration
python tests/calibrate_threshold.py
```
See [test_report.md](test_report.md) for full test cases, calibration metrics, and grounding verdicts.

---

## Screenshots

### 1. Initial UI & Dataset Statistics
![Initial UI and Dataset Statistics](screenshots/01_initial_ui.png)

### 2. Grounded Answer with Retrieved Source Records
![Grounded Answer and Source Records](screenshots/02_grounded_answer_sources.png)

### 3. Out-of-Dataset Question (Exact Fallback Guardrail)
![Out-of-Dataset Fallback](screenshots/03_out_of_dataset_fallback.png)
