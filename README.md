# RAG Prototype

A research prototype comparing **single-hop** vs **iterative (multi-hop)** Retrieval-Augmented Generation (RAG) for scientific question answering. It is made to be run on CPU only, using local or cloud LLMs.

The project is built to work on **ENGLISH-ONLY** documents and questions.
For other languaes (e.g., German), you have to change out the embedding model for a multilingual one.

**Educational Use Only**: This project was built for a university seminar and research purposes. Not intended for commercial use.

**Note**: Set `CORPUS_TOPIC` in `config.py` to describe your document collection (e.g., `"medical research papers"`, `"legal documents"`). This helps the LLM understand the domain context when generating answers.

## Quick Start

### 1. Prerequisites

- Python 3.10+
- [Ollama](https://ollama.ai/) installed (for free local LLM) or [Gemini API key](https://aistudio.google.com/apikey) (1M Tokens free per day)

### 2. Installation

```bash
# Create virtual environment
python -m venv RAG_Prototype
source RAG_Prototype/bin/activate  # Linux/Mac
# or: RAG_Prototype\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Pull the LLM model (if using Ollama)
ollama pull mistral:7b-instruct
```

### 3. Setup Environment

Create a `.env` file in the project root with the following content:

**For local Ollama (if installed):**

```env
LLM_PROVIDER=ollama
```

**For Gemini API (faster):**

```env
LLM_PROVIDER=gemini
GOOGLE_API_KEY=your_api_key_here
```

Get a free Gemini API key at: <https://aistudio.google.com/apikey> (1M Tokens per day)

### 4. Build the Index

!If you want ask the same questions that are asked in the evaluation, you can **skip** this step and just use the generated faiss index in `index/faiss_index/` in the repo!

Otherwise place your PDF papers in `data/raw/`. The folder is empty by default for copyright reasons.

Then run:

```bash
python build_index.py
```

### 5. Run the Pipelines

**Single-Hop RAG (CLI):**

```bash
python rag_single.py
```

**Iterative RAG (CLI):**

```bash
python rag_iterative.py
```

**Compare Both (Jupyter):**
Open `evaluate.ipynb` to run side-by-side comparisons.

## Project Structure

```
├── data/raw/           # Place PDF papers here
├── index/faiss_index/  # Generated FAISS index
├── build_index.py      # Build vector index from PDFs
├── rag_single.py       # Single-hop RAG pipeline
├── rag_iterative.py    # Iterative RAG pipeline
├── evaluate.ipynb      # Comparison notebook
├── config.py           # Configuration settings
└── .env                # API keys (not in git, but needed for the project to run correctly)
```

## Configuration

Edit `config.py` to change:

| Setting | Default | Description |
|---------|---------|-------------|
| `CORPUS_TOPIC` | `scientific papers` | Topic description used in LLM prompts for context |
| `EMBEDDING_MODEL_NAME` | `all-MiniLM-L6-v2` | Local **ENGLISH ONLY** embedding model |
| `OLLAMA_MODEL` | `mistral:7b-instruct` | Local LLM via Ollama |
| `GEMINI_MODEL` | `gemini-2.0-flash` | Cloud LLM (fast, free tier) |
| `CHUNK_SIZE_TOKENS` | `250` | Tokens per chunk |
| `TOP_K_SINGLE` | `10` | Chunks retrieved (single-hop) |
| `TOP_K_ITERATIVE` | `10` | Chunks per round (iterative) |

## How It Works

### Single-Hop RAG

1. Retrieve top-k chunks for the question
2. Generate answer from retrieved context

### Iterative RAG

1. Retrieve initial chunks
2. **Reflect**: Analyze gaps, generate follow-up question
3. Retrieve additional chunks (if needed)
4. **Re-rank**: LLM selects most relevant chunks
5. Generate final answer
