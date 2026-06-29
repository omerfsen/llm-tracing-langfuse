import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dotenv import load_dotenv

load_dotenv()

from src.rag_pipeline import RagPipeline

SAMPLE_DOCUMENTS = [
    {
        "text": """
MLOps (Machine Learning Operations) is a set of practices that aims to deploy and maintain
machine learning models in production reliably and efficiently. It combines ML, DevOps, and
data engineering to standardise and streamline the ML lifecycle.

Key components of MLOps include: data versioning with tools like DVC, model training pipelines,
model registry (MLflow, Weights & Biases), CI/CD for ML, model serving infrastructure
(KServe, Seldon, BentoML), monitoring for data drift and model degradation, and A/B testing
frameworks for gradual rollout.

MLOps maturity levels range from no automation (level 0), to ML pipeline automation (level 1),
to CI/CD pipeline automation (level 2). Most organisations sit at level 0 or 1.
        """.strip(),
        "metadata": {"source": "mlops-guide", "topic": "MLOps"},
    },
    {
        "text": """
LLMOps extends MLOps principles to large language models and introduces new challenges.
Unlike classical ML, LLMs require prompt versioning, context window management, token cost
optimisation, and specialised evaluation frameworks.

Key LLMOps practices include: prompt management and versioning, RAG pipeline observability,
LLM evaluation with frameworks like RAGAS and DeepEval, fine-tuning pipelines (LoRA, QLoRA,
RLHF), token cost tracking, latency optimisation, and safety guardrails.

Tools in the LLMOps ecosystem: Langfuse and LangSmith for observability, Weights & Biases
for experiment tracking, vLLM and TGI for high-throughput inference, Guardrails AI for
safety, and Helicone for cost monitoring.
        """.strip(),
        "metadata": {"source": "llmops-guide", "topic": "LLMOps"},
    },
    {
        "text": """
Retrieval-Augmented Generation (RAG) is an architecture that grounds LLM responses in
external knowledge. Instead of relying solely on model weights, RAG retrieves relevant
documents at query time and injects them into the prompt as context.

A RAG pipeline consists of: document ingestion (chunking with overlap, embedding generation),
a vector store (Pinecone, Weaviate, pgvector, Azure AI Search), retrieval (semantic search,
hybrid search with BM25, semantic reranking), and generation (LLM with retrieved context).

Key metrics for RAG evaluation: context relevance (are retrieved docs relevant to the query?),
answer faithfulness (is the answer grounded in the context?), answer relevance (does the
answer address the question?). Tools like RAGAS automate these evaluations.
        """.strip(),
        "metadata": {"source": "rag-guide", "topic": "RAG"},
    },
    {
        "text": """
KServe is a Kubernetes-native model serving platform that provides a standardised inference
protocol, autoscaling, canary rollouts, and multi-framework support (TensorFlow, PyTorch,
ONNX, Hugging Face Transformers, vLLM).

For GPU-accelerated inference, KServe integrates with NVIDIA's device plugin and supports
multi-GPU serving. vLLM is commonly used as the runtime for LLM inference on KServe,
providing continuous batching, PagedAttention, and high throughput.

Deploying vLLM on KServe involves creating an InferenceService manifest with the vLLM
serving runtime, specifying GPU resource requests, configuring model storage (S3, GCS,
Azure Blob), and setting up horizontal pod autoscaling based on GPU utilisation or
request latency.
        """.strip(),
        "metadata": {"source": "kserve-guide", "topic": "Inference Infrastructure"},
    },
]

DEMO_QUESTIONS = [
    "What is the difference between MLOps and LLMOps?",
    "How does RAG pipeline evaluation work?",
    "How do you deploy vLLM on KServe?",
]


if __name__ == "__main__":
    print("=" * 60)
    print("  RAG Pipeline with Langfuse Observability")
    print("=" * 60)

    pipeline = RagPipeline()

    print("\n[1/2] Ingesting documents...")
    pipeline.ingest(SAMPLE_DOCUMENTS)

    print("\n[2/2] Running demo queries...\n")
    for i, question in enumerate(DEMO_QUESTIONS, 1):
        print(f"{'─' * 60}")
        print(f"Q{i}: {question}")
        print("─" * 60)

        result = pipeline.query(question)

        print(f"Answer:\n{result['answer']}\n")
        print(f"Sources retrieved: {len(result['sources'])}")
        print(f"Context relevance:  {result['metrics']['context_relevance']:.3f}")
        print(f"Answer faithfulness: {result['metrics']['answer_faithfulness']:.3f}")
        print(f"Langfuse trace:     {result['trace_url']}")
        print()

    pipeline.flush()
    print("=" * 60)
    print("Done. Check your Langfuse dashboard for full traces.")
    print("=" * 60)
