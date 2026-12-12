"""Configuration module for the RAG-Based Dataset Chatbot.

Centralizes environment variable loading, file paths, model defaults,
retrieval thresholds, and strict grounding constants.
"""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env if present
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# Directory and file paths
DATA_DIR = BASE_DIR / "data"
VECTORSTORE_DIR = BASE_DIR / "vectorstore"
DEFAULT_DATASET_PATH = DATA_DIR / "college_faq.csv"

# Ensure required directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)

# Groq LLM configuration (never hardcode API keys)
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "").strip()
DEFAULT_GROQ_MODEL: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()

SUPPORTED_GROQ_MODELS: list[str] = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
    "allam-2-7b",
]

# Embedding & Retrieval configuration
DEFAULT_EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip()
DEFAULT_TOP_K: int = int(os.getenv("TOP_K", "4"))
DEFAULT_SIMILARITY_THRESHOLD: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.35"))

# LLM generation parameters (temperature=0.0 for deterministic, grounded output)
LLM_TEMPERATURE: float = 0.0
LLM_MAX_TOKENS: int = 768

# Exact fallback sentence mandated by assignment requirements
FALLBACK_RESPONSE: str = "I could not find this information in the provided dataset."
