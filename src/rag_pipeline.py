import os
from langfuse import Langfuse
from anthropic import Anthropic
from src.embeddings import InMemoryVectorStore
from src.metrics import context_relevance_score, answer_faithfulness_score

MODEL = "claude-sonnet-4-6"


class RagPipeline:
    def __init__(self):
        self.langfuse = Langfuse(
            public_key=os.environ.get("LANGFUSE_PUBLIC_KEY", ""),
            secret_key=os.environ.get("LANGFUSE_SECRET_KEY", ""),
            host=os.environ.get("LANGFUSE_HOST", "https://cloud.langfuse.com"),
        )
        self.anthropic = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
        self.vector_store = InMemoryVectorStore()

    def ingest(self, documents: list[dict]) -> None:
        """Chunk and index documents. Each doc: {'text': str, 'metadata': dict}."""
        span = self.langfuse.span(name="ingestion")
        chunks = []
        for doc in documents:
            text = doc["text"]
            chunk_size = 500
            overlap = 50
            for i in range(0, len(text), chunk_size - overlap):
                chunk = text[i : i + chunk_size]
                if chunk.strip():
                    chunks.append({"text": chunk, "metadata": doc.get("metadata", {})})

        self.vector_store.add_documents(chunks)
        span.update(output={"chunks_indexed": len(chunks)})
        span.end()
        print(f"Ingested {len(chunks)} chunks from {len(documents)} documents.")

    def query(self, question: str) -> dict:
        """Run RAG query with full Langfuse tracing."""
        trace = self.langfuse.trace(name="rag-query", input={"question": question})

        # --- Retrieval ---
        retrieval_span = trace.span(name="retrieval", input={"query": question})
        retrieved_docs = self.vector_store.similarity_search(question, k=3)
        retrieval_span.update(
            output={
                "num_docs": len(retrieved_docs),
                "top_score": retrieved_docs[0]["score"] if retrieved_docs else 0,
            }
        )
        retrieval_span.end()

        # --- Generation ---
        context = "\n\n".join(
            f"[Source {i+1}] {doc['text']}" for i, doc in enumerate(retrieved_docs)
        )
        system_prompt = (
            "You are a helpful assistant. Answer the question using only the provided context. "
            "If the context doesn't contain enough information, say so. Be concise and accurate."
        )
        user_message = f"Context:\n{context}\n\nQuestion: {question}"

        generation_span = trace.generation(
            name="claude-generation",
            model=MODEL,
            input=[{"role": "user", "content": user_message}],
        )

        response = self.anthropic.messages.create(
            model=MODEL,
            max_tokens=1024,
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}],
        )
        answer = response.content[0].text

        generation_span.update(
            output=answer,
            usage={
                "input": response.usage.input_tokens,
                "output": response.usage.output_tokens,
            },
        )
        generation_span.end()

        # --- Quality Metrics ---
        ctx_relevance = context_relevance_score(question, retrieved_docs)
        faithfulness = answer_faithfulness_score(answer, retrieved_docs)

        trace.score(name="context_relevance", value=ctx_relevance)
        trace.score(name="answer_faithfulness", value=faithfulness)

        trace.update(output={"answer": answer, "sources": len(retrieved_docs)})
        self.langfuse.flush()

        trace_url = f"{os.environ.get('LANGFUSE_HOST', 'https://cloud.langfuse.com')}/trace/{trace.id}"

        return {
            "answer": answer,
            "sources": retrieved_docs,
            "metrics": {
                "context_relevance": ctx_relevance,
                "answer_faithfulness": faithfulness,
            },
            "trace_url": trace_url,
        }
