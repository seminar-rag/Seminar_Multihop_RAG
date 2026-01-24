"""
Iterative RAG Pipeline (Multi-Hop Style).

This pipeline:
1. Initial retrieval with the user question
2. Reflection: summarize knowledge, identify gaps, propose refined subquestion
3. Optional second retrieval with refined subquestion
4. Merge all chunks and re-rank with LLM
5. Generate final answer with sources

Usage:
    from rag_iterative import IterativeRAG

    rag = IterativeRAG()
    answer = rag.query("How does iterative retrieval improve RAG?")
    print(answer)
"""

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate

import config


# ============================================================
# PROMPTS
# ============================================================

REFLECTION_PROMPT = PromptTemplate.from_template("""
You are a helpful research assistant answering questions about {corpus_topic}.

ORIGINAL QUESTION: {question}

RETRIEVED CONTEXT:
{context}

Think step by step.

Your task is to:
- Identify the key aspects of the question (e.g., specific systems, methods, concepts, datasets, or papers).
- Check for each key aspect whether the retrieved context actually contains relevant information.
- If important aspects of the question are missing or only weakly supported in the context, you MUST treat this as a gap
  and propose a follow-up question to retrieve more information.

Based on this context, please:

1. REASONING:
   Write a short chain-of-thought with 2-5 numbered steps that explain how you would approach the question
   using the current evidence.
   Your reasoning MUST include a brief checklist:
   - which key aspects you infer from the question (e.g., named systems, methods, or subtopics),
   - which of these aspects are clearly covered by the context,
   - which aspects appear only partially or not at all.

2. SUMMARY:
   Briefly summarize what you learned from the context (2-3 sentences).

3. GAPS:
   Identify what information is still missing to fully answer the question.
   If the question mentions multiple key aspects (such as different methods, systems, or subtopics),
   explicitly state for each one whether it is:
   - well covered in the context,
   - only partially covered,
   - or missing.

4. PLAN:
   If the question requires multiple hops, list up to 2 subgoals in the following form:
   - STEP 1: <subgoal description>
   - STEP 2: <subgoal description or NONE>
   If some key aspects from the question are missing or only partially covered, your plan should include
   retrieving information about them.

5. SUBQUESTION:
   - If at least one important key aspect of the question is missing or only weakly covered in the context,
     you MUST propose ONE specific follow-up question that should be used for an additional retrieval step and
     that explicitly asks for the missing aspect(s).
   - Only if (a) all important aspects of the question are clearly covered by the context AND
     (b) there are no substantial gaps for answering the question,
     you may write exactly "NO_SUBQUESTION".

Format your response exactly as:

REASONING:
<your numbered reasoning steps>

SUMMARY: <your summary>

GAPS: <missing information>

PLAN:
- STEP 1: <subgoal>
- STEP 2: <subgoal or NONE>

SUBQUESTION: <follow-up question or NO_SUBQUESTION>
""")


RERANK_PROMPT = PromptTemplate.from_template("""
You are a research assistant selecting the most relevant passages to answer a question.

QUESTION: {question}

Below are {num_chunks} text chunks from scientific papers. Select the {top_k} most relevant chunks for answering the question.

CHUNKS:
{chunks}

Return ONLY the chunk numbers (1 to {num_chunks}) of the {top_k} most relevant chunks, separated by commas.
Example: 2, 5, 1, 4

SELECTED CHUNKS:""")

FINAL_ANSWER_PROMPT = PromptTemplate.from_template("""
You are a helpful research assistant answering questions about {corpus_topic}.

ORIGINAL QUESTION: {question}

REFLECTION SUMMARY (what was found in the initial search):
{reflection_summary}

PLANNED SUBGOALS (what the system decided to address):
{reflection_plan}

CONTEXT FROM PAPERS:
{context}

Based on the context, provide a comprehensive answer to the question.
Be factual and cite sources (paper title or authors) when making claims.
If some aspects of the question cannot be fully answered from the context, acknowledge this.

ANSWER:
""")

# ============================================================
# ITERATIVE RAG CLASS
# ============================================================


class IterativeRAG:
    """Iterative RAG pipeline with reflection and optional second retrieval."""

    def __init__(self):
        """Initialize the RAG pipeline."""
        self.embeddings = self._load_embeddings()
        self.vectorstore = self._load_vectorstore()
        self.retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": config.TOP_K_ITERATIVE}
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

    def _format_chunks_for_rerank(self, documents: list) -> str:
        """Format chunks for the re-ranking prompt."""
        parts = []
        for i, doc in enumerate(documents, 1):
            source = doc.metadata.get("paper_title", "Unknown")
            parts.append(f"CHUNK {i} (from {source}):\n{doc.page_content[:500]}...")
        return "\n\n".join(parts)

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

    def _parse_reflection(self, response: str) -> dict:
        """Parse the reflection response into structured data."""
        result = {
            "reasoning": "",
            "summary": "",
            "gaps": "",
            "plan": "",
            "subquestion": None,
        }

        lines = response.strip().split("\n")
        current_field = None

        for line in lines:
            line = line.strip()

            if line.startswith("REASONING:"):
                current_field = "reasoning"
                # everything after the colon on the same line
                result["reasoning"] = line[len("REASONING:") :].strip()
            elif line.startswith("SUMMARY:"):
                current_field = "summary"
                result["summary"] = line[len("SUMMARY:") :].strip()
            elif line.startswith("GAPS:"):
                current_field = "gaps"
                result["gaps"] = line[len("GAPS:") :].strip()
            elif line.startswith("PLAN:"):
                current_field = "plan"
                # PLAN: line itself usually empty, content in following lines
                continue
            elif line.startswith("SUBQUESTION:"):
                current_field = "subquestion"
                subq = line[len("SUBQUESTION:") :].strip()
                if subq and subq.upper() != "NO_SUBQUESTION":
                    result["subquestion"] = subq
            elif current_field and line:
                # continuation of previous field (multi-line content)
                if current_field == "subquestion":
                    # if the model wrapped the question onto the next line
                    if result["subquestion"] is None:
                        result["subquestion"] = line
                    else:
                        result["subquestion"] += " " + line
                else:
                    if result[current_field]:
                        result[current_field] += " " + line
                    else:
                        result[current_field] = line

        return result

    def _parse_rerank_response(self, response: str, num_docs: int) -> list:
        """Parse the re-ranking response to get selected chunk indices."""
        # Extract numbers from the response
        import re

        numbers = re.findall(r"\d+", response)
        indices = []

        for num in numbers:
            idx = int(num) - 1  # Convert to 0-indexed
            if 0 <= idx < num_docs and idx not in indices:
                indices.append(idx)
            if len(indices) >= config.RERANK_TOP_K:
                break

        # If parsing failed, return first k indices
        if not indices:
            indices = list(range(min(config.RERANK_TOP_K, num_docs)))

        return indices

    def _rerank_documents(self, question: str, documents: list) -> list:
        """Use LLM to re-rank and select most relevant documents."""
        if len(documents) <= config.RERANK_TOP_K:
            return documents

        chunks_text = self._format_chunks_for_rerank(documents)

        prompt = RERANK_PROMPT.format(
            question=question,
            num_chunks=len(documents),
            top_k=config.RERANK_TOP_K,
            chunks=chunks_text,
        )

        response = self.llm.invoke(prompt)
        selected_indices = self._parse_rerank_response(response.content, len(documents))  # type: ignore

        return [documents[i] for i in selected_indices]

    def query(self, question: str) -> dict:
        """
        Answer a question using iterative RAG with reflection.

        Args:
            question: The user's question

        Returns:
            Dictionary with detailed results including:
                - answer: The final generated answer
                - sources: List of source documents used
                - reflection: The reflection analysis
                - used_second_retrieval: Whether a second retrieval was performed
                - subquestion: The subquestion used for second retrieval (if any)
                - num_total_chunks: Total number of chunks retrieved
                - num_final_chunks: Number of chunks used after re-ranking
                - trace: Detailed trace of the retrieval and reasoning steps

        """
        trace = {
            "round1_chunks": [],
            "round2_chunks": [],
            "reflection": None,
            "subquestion": None,
            "reranked_chunks": [],
            "used_second_retrieval": False,
        }

        # ====================================================
        # Round 1: Initial retrieval
        # ====================================================
        round1_docs = self.retriever.invoke(question)
        trace["round1_chunks"] = [doc.page_content for doc in round1_docs]
        all_docs = list(round1_docs)

        # ====================================================
        # Reflection: Analyze what we have, identify gaps
        # ====================================================
        context1 = self._format_context(round1_docs)
        reflection_prompt = REFLECTION_PROMPT.format(
            question=question, context=context1, corpus_topic=config.CORPUS_TOPIC
        )
        reflection_response = self.llm.invoke(reflection_prompt)
        reflection = self._parse_reflection(reflection_response.content)  # type: ignore
        trace["reflection"] = reflection

        # ====================================================
        # Round 2: Optional second retrieval
        # ====================================================
        if reflection["subquestion"]:
            trace["subquestion"] = reflection["subquestion"]
            trace["used_second_retrieval"] = True

            round2_docs = self.retriever.invoke(reflection["subquestion"])
            trace["round2_chunks"] = [doc.page_content for doc in round2_docs]

            # Merge documents (avoid exact duplicates)
            seen_content = {doc.page_content for doc in all_docs}
            for doc in round2_docs:
                if doc.page_content not in seen_content:
                    all_docs.append(doc)
                    seen_content.add(doc.page_content)

        # ====================================================
        # Re-rank: LLM selects most relevant chunks
        # ====================================================
        reranked_docs = self._rerank_documents(question, all_docs)
        trace["reranked_chunks"] = [doc.page_content for doc in reranked_docs]

        # # Print document titles
        # print("All retrieved documents:")
        # seen_titles = set()
        # for doc in all_docs:
        #     title = doc.metadata.get("paper_title", "Unknown")
        #     if title not in seen_titles:
        #         seen_titles.add(title)
        #         print(f"  - {title}")

        # ====================================================
        # Final answer generation
        # ====================================================
        final_context = self._format_context(reranked_docs)

        final_prompt = FINAL_ANSWER_PROMPT.format(
            question=question,
            reflection_summary=reflection["summary"],
            reflection_plan=reflection.get("plan", ""),
            context=final_context,
            corpus_topic=config.CORPUS_TOPIC,
        )
        final_response = self.llm.invoke(final_prompt)

        # Extract sources
        sources = self._extract_sources(reranked_docs)

        return {
            "answer": final_response.content,
            "sources": sources,
            "reflection": reflection,
            "used_second_retrieval": trace["used_second_retrieval"],
            "subquestion": trace["subquestion"],
            "num_total_chunks": len(all_docs),
            "num_final_chunks": len(reranked_docs),
            "trace": trace,
        }


# ============================================================
# CLI INTERFACE
# ============================================================


def main():
    """Simple CLI for testing the iterative RAG pipeline."""
    print("=" * 60)
    print("Iterative RAG Pipeline (Multi-Hop)")
    print("=" * 60)
    print("\nInitializing...")

    try:
        rag = IterativeRAG()
        print("Ready! Type 'quit' to exit.\n")

        while True:
            question = input("Question: ").strip()
            if question.lower() in ["quit", "exit", "q"]:
                break
            if not question:
                continue

            print("\nThinking (this may take a moment with iterative retrieval)...")
            result = rag.query(question)

            print(f"\n{'=' * 50}")
            print("REFLECTION (REASONING):")
            print(result["reflection"]["reasoning"])

            print("\nREFLECTION SUMMARY:")
            print(result["reflection"]["summary"])

            print("\nREFLECTION PLAN:")
            print(result["reflection"]["plan"])

            if result["used_second_retrieval"]:
                print("\nSUBQUESTION FOR SECOND RETRIEVAL:")
                print(result["subquestion"])

            print(f"\n{'=' * 50}")
            print("ANSWER:")
            print(result["answer"])

            print(f"\n{'=' * 50}")
            print(
                f"STATS: Retrieved {result['num_total_chunks']} chunks, "
                f"used top {result['num_final_chunks']} after re-ranking"
            )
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
