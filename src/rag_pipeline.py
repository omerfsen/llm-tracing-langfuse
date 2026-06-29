import os
from langfuse import observe, get_client
from anthropic import Anthropic
from src.embeddings import InMemoryVectorStore
from src.metrics import context_relevance_score, answer_faithfulness_score

MODEL = "claude-sonnet-4-6"


class RagPipeline:
    def __init__(self):
        self.langfuse = get_client()
        self.anthropic = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
        self.vector_store = InMemoryVectorStore()

    @observe(name="ingestion", as_type="span")
    def ingest(self, documents: list[dict]) -> None:
        """Chunk and index documents. Each doc: {'text': str, 'metadata': dict}."""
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
        self.langfuse.update_current_span(
            output={"chunks_indexed": len(chunks), "docs": len(documents)}
        )
        print(f"Ingested {len(chunks)} chunks from {len(documents)} documents.")

    @observe(name="retrieval", as_type="retriever")
    def _retrieve(self, question: str) -> list[dict]:
        docs = self.vector_store.similarity_search(question, k=3)
        self.langfuse.update_current_span(
            output={"num_docs": len(docs), "top_score": docs[0]["score"] if docs else 0}
        )
        return docs

    @observe(name="claude-generation", as_type="generation")
    def _generate(self, question: str, retrieved_docs: list[dict]) -> str:
        context = "\n\n".join(
            f"[Source {i+1}] {doc['text']}" for i, doc in enumerate(retrieved_docs)
        )
        system_prompt = (
            "You are a helpful assistant. Answer the question using only the provided context. "
            "If the context doesn't contain enough information, say so. Be concise and accurate."
        )
        user_message = f"Context:\n{context}\n\nQuestion: {question}"

        response = self.anthropic.messages.create(
            model=MODEL,
            max_tokens=1024,
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}],
        )
        answer = response.content[0].text

        self.langfuse.update_current_generation(
            model=MODEL,
            input=[{"role": "user", "content": user_message}],
            output=answer,
            usage_details={"input": response.usage.input_tokens, "output": response.usage.output_tokens},
        )
        return answer

    @observe(name="rag-query")
    def query(self, question: str) -> dict:
        """Run RAG query with full Langfuse tracing."""
        self.langfuse.set_current_trace_io(input={"question": question})

        retrieved_docs = self._retrieve(question)
        answer = self._generate(question, retrieved_docs)

        ctx_relevance = context_relevance_score(question, retrieved_docs)
        faithfulness = answer_faithfulness_score(answer, retrieved_docs)

        self.langfuse.score_current_trace(name="context_relevance", value=ctx_relevance)
        self.langfuse.score_current_trace(name="answer_faithfulness", value=faithfulness)
        self.langfuse.set_current_trace_io(output={"answer": answer, "sources": len(retrieved_docs)})

        host = os.environ.get("LANGFUSE_HOST", "https://cloud.langfuse.com")
        trace_id = self.langfuse.get_current_trace_id()
        trace_url = self.langfuse.get_trace_url() or f"{host}/trace/{trace_id}"

        return {
            "answer": answer,
            "sources": retrieved_docs,
            "metrics": {
                "context_relevance": ctx_relevance,
                "answer_faithfulness": faithfulness,
            },
            "trace_url": trace_url,
        }

    def flush(self):
        self.langfuse.flush()
