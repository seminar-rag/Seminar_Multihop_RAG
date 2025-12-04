"""
Configuration for RAG prototype.
All paths and model settings are centralized here.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ============================================================
# CORPUS CONFIGURATION
# ============================================================

# Describe your corpus topic (used in prompts)
CORPUS_TOPIC = "scientific papers on Retrieval-Augmented Generation (RAG) and multi-hop retrieval"  # default

# Examples:
# CORPUS_TOPIC = "scientific papers on Retrieval-Augmented Generation (RAG) and multi-hop retrieval"
# CORPUS_TOPIC = "medical research papers on cancer treatment"
# CORPUS_TOPIC = "legal documents and case law"
# CORPUS_TOPIC = "machine learning research papers"


# ============================================================
# PATHS
# ============================================================

# Project root
PROJECT_ROOT = Path(__file__).parent.resolve()

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"  # PDFs here

# Index directory
INDEX_DIR = PROJECT_ROOT / "index"
FAISS_INDEX_PATH = INDEX_DIR / "faiss_index"

# ============================================================
# EMBEDDING MODEL (local, English-only)
# ============================================================

# all-MiniLM-L6-v2: Fast, English-only
# Runs on CPU
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# ============================================================
# LLM (via Ollama)
# ============================================================

# Instruction-tuned models recommended:
# - "mistral:7b-instruct" (4.1GB) - good reasoning, fast
# - "llama3.1:8b" (4.7GB) - newer, strong instruction following
OLLAMA_MODEL = "mistral:7b-instruct"

# Ollama base URL (default local)
OLLAMA_BASE_URL = "http://localhost:11434"

# ============================================================
# LLM PROVIDER SELECTION
# ============================================================

# Set LLM_PROVIDER in .env file: "gemini" or "ollama"
# Default to "ollama" for local usage
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()

# Gemini model (fast and cheap, has free tier)
# - "gemini-2.0-flash" - fastest, 15 RPM free
GEMINI_MODEL = "gemini-2.0-flash"

# ============================================================
# CHUNKING PARAMETERS
# ============================================================
# Token-based chunking
# all-MiniLM-L6-v2 has a 256 token limit (1 token ≈ 4 characters)
CHUNK_SIZE_TOKENS = 250  # Tokens per chunk
CHUNK_OVERLAP_TOKENS = 40  # Overlap in tokens

# ============================================================
# RETRIEVAL PARAMETERS
# ============================================================

# Number of chunks to retrieve
TOP_K_SINGLE = 10  # For single-hop RAG
TOP_K_ITERATIVE = 10  # Per retrieval round in iterative RAG

# Number of chunks to keep after LLM re-ranking (iterative only)
RERANK_TOP_K = 10
# ============================================================
# LLM PARAMETERS
# ============================================================

TEMPERATURE = 0.1  # Low temperature for factual answers
MAX_TOKENS = 512  # Max output tokens

# ============================================================
# ENSURE DIRECTORIES EXIST
# ============================================================


def ensure_directories():
    """Create necessary directories if they don't exist."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    FAISS_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)


# Create directories on import
ensure_directories()


# ============================================================
# LLM METHODS
# ============================================================


def get_llm():
    """
    Get the LLM based on the configured provider.

    Set LLM_PROVIDER in .env file:
    - "gemini" for Google Gemini (fast, free tier available)
    - "ollama" for local Ollama (offline, requires ollama serve)

    Returns:
        A LangChain chat model instance.
    """
    if LLM_PROVIDER == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError(
                "GOOGLE_API_KEY not found in environment. "
                "Add it to your .env file or set LLM_PROVIDER=ollama"
            )

        return ChatGoogleGenerativeAI(
            model=GEMINI_MODEL,
            google_api_key=api_key,
            temperature=TEMPERATURE,
            max_output_tokens=MAX_TOKENS,
        )

    elif LLM_PROVIDER == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=OLLAMA_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=TEMPERATURE,
            num_predict=MAX_TOKENS,
        )

    else:
        raise ValueError(
            f"Unknown LLM_PROVIDER: {LLM_PROVIDER}. Use 'gemini' or 'ollama'."
        )
