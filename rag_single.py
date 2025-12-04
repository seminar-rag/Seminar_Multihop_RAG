"""
Single-Hop RAG Pipeline.

This pipeline:
1. Takes a user question
2. Retrieves top-k relevant chunks from FAISS index
3. Sends question + context to LLM
4. Returns answer with source citations

Usage:
    from rag_single import SingleHopRAG

    rag = SingleHopRAG()
    answer = rag.query("What is RAG?")
    print(answer)
"""

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate

import config


# ============================================================
# PROMPTS
# ============================================================

SINGLE_HOP_PROMPT = PromptTemplate.from_template("""
You are a helpful research assistant answering questions about {corpus_topic}.

Answer the question using only the information contained in the context below.

QUESTION:
{question}

CONTEXT FROM PAPERS:
{context}

Based on the context, write a clear and concise answer in 1-3 paragraphs.
Be factual and, where appropriate, mention the relevant source papers (titles or authors) to support your statements.
If important parts of the question cannot be answered from the context, say this explicitly instead of guessing.

ANSWER:
""")


# ============================================================
# SINGLE-HOP RAG CLASS
# ============================================================


class SingleHopRAG:
    """Single-hop RAG pipeline: one retrieval step, then answer."""

    def __init__(self):
        """Initialize the RAG pipeline."""
        self.embeddings = self._load_embeddings()
        self.vectorstore = self._load_vectorstore()
        self.retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": config.TOP_K_SINGLE}
        )
        self.llm = self._load_llm()

    def _load_embeddings(self):
        """Load the embedding model."""
        return HuggingFaceEmbeddings(
            model_name=config.EMBEDDING_MODEL_NAME,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    def _load_vectorstore(self):
        """Load the FAISS index from disk."""
        if not config.FAISS_INDEX_PATH.exists():
            raise FileNotFoundError(
                f"FAISS index not found at {config.FAISS_INDEX_PATH}. "
                "Run build_index.py first."
            )
        return FAISS.load_local(
            str(config.FAISS_INDEX_PATH),
            self.embeddings,
            allow_dangerous_deserialization=True,
        )

    def _load_llm(self):
        """Load the LLM based on config.LLM_PROVIDER."""
        return config.get_llm()

    def _format_context(self, documents: list) -> str:
        """Format retrieved documents into a context string."""
        context_parts = []
        for i, doc in enumerate(documents, 1):
            source = doc.metadata.get("paper_title", "Unknown")
            page = doc.metadata.get("page", "?")
            context_parts.append(
                f"[Source {i}: {source}, Page {page}]\n{doc.page_content}"
            )
        return "\n\n---\n\n".join(context_parts)

    def _extract_sources(self, documents: list) -> list:
        """Extract source information from documents."""
        sources = []
        seen = set()
        for doc in documents:
            source = doc.metadata.get("paper_title", "Unknown")
            page = doc.metadata.get("page", "?")
            key = (source, page)
            if key not in seen:
                seen.add(key)
                sources.append({"paper": source, "page": page})
        return sources

    def query(self, question: str) -> dict:
        """
        Answer a question using single-hop RAG.

        Args:
            question: The user's question

        Returns:
            Dictionary with:
                - answer: The generated answer
                - sources: List of source documents used
                - retrieved_chunks: The raw retrieved chunks
                - num_chunks: Number of chunks retrieved
        """
        # Step 1: Retrieve relevant chunks
        retrieved_docs = self.retriever.invoke(question)

        # Step 2: Format context
        context = self._format_context(retrieved_docs)

        # Step 3: Generate answer
        prompt = SINGLE_HOP_PROMPT.format(
            context=context, question=question, corpus_topic=config.CORPUS_TOPIC
        )
        response = self.llm.invoke(prompt)

        # Step 4: Extract sources
        sources = self._extract_sources(retrieved_docs)

        return {
            "answer": response.content,
            "sources": sources,
            "retrieved_chunks": [doc.page_content for doc in retrieved_docs],
            "num_chunks": len(retrieved_docs),
        }


# ============================================================
# CLI INTERFACE
# ============================================================


def main():
    """Simple CLI for testing the single-hop RAG pipeline."""
    print("=" * 60)
    print("Single-Hop RAG Pipeline")
    print("=" * 60)
    print("\nInitializing...")

    try:
        rag = SingleHopRAG()
        print("Ready! Type 'quit' to exit.\n")

        while True:
            question = input("Question: ").strip()
            if question.lower() in ["quit", "exit", "q"]:
                break
            if not question:
                continue

            print("\nThinking...")
            result = rag.query(question)

            print(f"\n{'=' * 40}")
            print("ANSWER:")
            print(result["answer"])
            print(f"\n{'=' * 40}")
            print("SOURCES:")
            for s in result["sources"]:
                print(f"  - {s['paper']}, Page {s['page']}")
            print()

    except FileNotFoundError as e:
        print(f"\nError: {e}")
        print("Please run 'python build_index.py' first to create the index.")
    except Exception as e:
        print(f"\nError: {e}")
        print("Make sure the LLM server is running.")


if __name__ == "__main__":
    main()
