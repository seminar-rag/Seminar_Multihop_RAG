"""
Build FAISS index from PDF documents.

This script:
1. Loads all PDFs from data/raw/
2. Extracts text and splits into chunks
3. Generates embeddings using sentence-transformers
4. Builds and saves a FAISS index

Run once before using the RAG pipelines.
"""

import sys
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from transformers import AutoTokenizer


import config


def load_pdfs(pdf_dir: Path) -> list:
    """Load all PDFs from a directory."""
    documents = []
    pdf_files = list(pdf_dir.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in {pdf_dir}")
        print("Please add PDF papers to the data/raw/ directory.")
        sys.exit(1)

    print(f"Found {len(pdf_files)} PDF files:")

    for pdf_path in pdf_files:
        print(f"  Loading: {pdf_path.name}")
        try:
            loader = PyPDFLoader(str(pdf_path))
            docs = loader.load()

            # Add source filename to metadata
            for doc in docs:
                doc.metadata["source_file"] = pdf_path.name
                # Extract paper title from filename (remove .pdf)
                doc.metadata["paper_title"] = pdf_path.stem

            documents.extend(docs)
            print(f"    -> Loaded {len(docs)} pages")
        except Exception as e:
            print(f"    -> Error loading: {e}")

    return documents


def chunk_documents(documents: list) -> list:
    """Split documents into smaller chunks."""
    tokenizer = AutoTokenizer.from_pretrained(
        f"sentence-transformers/{config.EMBEDDING_MODEL_NAME}"
    )

    text_splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer,
        chunk_size=config.CHUNK_SIZE_TOKENS,
        chunk_overlap=config.CHUNK_OVERLAP_TOKENS,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = text_splitter.split_documents(documents)
    print(f"\nSplit {len(documents)} pages into {len(chunks)} chunks")
    print(f"  Chunk size: {config.CHUNK_SIZE_TOKENS} tokens")
    print(f"  Overlap: {config.CHUNK_OVERLAP_TOKENS} tokens")

    return chunks


def create_embeddings():
    """Initialize the embedding model."""
    print(f"\nLoading embedding model: {config.EMBEDDING_MODEL_NAME}")
    print("  (This may download the model on first run)")

    embeddings = HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    return embeddings


def build_index(chunks: list, embeddings) -> FAISS:
    """Build FAISS index from document chunks."""
    print(f"\nBuilding FAISS index from {len(chunks)} chunks...")
    print("  (This may take a few minutes)")

    vectorstore = FAISS.from_documents(documents=chunks, embedding=embeddings)

    return vectorstore


def save_index(vectorstore: FAISS, path: Path):
    """Save FAISS index to disk."""
    print(f"\nSaving index to: {path}")
    path.mkdir(parents=True, exist_ok=True)

    print(f"\nSaving index to: {path}")
    path.mkdir(parents=True, exist_ok=True)

    vectorstore.save_local(str(path))
    print("  Index saved successfully!")


def main():
    """Main function to build the index."""
    print("=" * 60)
    print("RAG Prototype - Building FAISS Index")
    print("=" * 60)

    # Ensure directories exist
    config.ensure_directories()

    # Step 1: Load PDFs
    print("\n[1/4] Loading PDF documents...")
    documents = load_pdfs(config.RAW_DATA_DIR)

    # Step 2: Chunk documents
    print("\n[2/4] Chunking documents...")
    chunks = chunk_documents(documents)

    # Step 3: Create embeddings
    print("\n[3/4] Initializing embeddings...")
    embeddings = create_embeddings()

    # Step 4: Build and save index
    print("\n[4/4] Building and saving index...")
    vectorstore = build_index(chunks, embeddings)
    save_index(vectorstore, config.FAISS_INDEX_PATH)

    print("\n" + "=" * 60)
    print("Index building complete!")
    print(f"Total chunks indexed: {len(chunks)}")
    print(f"Index location: {config.FAISS_INDEX_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()
