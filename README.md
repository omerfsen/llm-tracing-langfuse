# LLM Tracing with Langfuse — RAG Pipeline Observability

[![Docker Hub](https://img.shields.io/docker/pulls/omerfsen/llm-tracing-langfuse?logo=docker&label=Docker%20Hub)](https://hub.docker.com/r/omerfsen/llm-tracing-langfuse)
[![Docker Image](https://img.shields.io/badge/image-omerfsen%2Fllm--tracing--langfuse-blue?logo=docker)](https://hub.docker.com/r/omerfsen/llm-tracing-langfuse)
[![Python](https://img.shields.io/badge/python-3.14-blue)](https://www.python.org/)

A production-pattern RAG (Retrieval-Augmented Generation) pipeline with full LLM observability via [Langfuse](https://langfuse.com). Every retrieval step, LLM call, and quality metric is traced — giving you the visibility needed to debug, optimise, and evaluate your AI system in production.

Built as a portfolio project demonstrating LLMOps observability practices with Claude as the LLM backbone.

> **Docker Hub:** [hub.docker.com/r/omerfsen/llm-tracing-langfuse](https://hub.docker.com/r/omerfsen/llm-tracing-langfuse)

## Architecture

```
Documents
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│  Ingestion Pipeline                                         │
│  chunk (500 tokens, 50 overlap) → TF-IDF embed → index      │
└───────────────────────────┬─────────────────────────────────┘
                            │
                     InMemoryVectorStore
                            │
    Query ──────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│  RAG Query (fully traced in Langfuse)                       │
│                                                             │
│  ┌──────────────┐   ┌──────────────┐   ┌───────────────┐    │
│  │  retrieval   │──▶│  generation  │──▶│    metrics    │    │
│  │   (span)     │   │  (generation)│   │   (scores)    │    │
│  └──────────────┘   └──────────────┘   └───────────────┘    │
│                                                             │
│  Langfuse trace: latency · token costs · quality scores     │
└─────────────────────────────────────────────────────────────┘
```

## What Langfuse Captures

| Signal | What It Tells You |
|--------|------------------|
| **Retrieval span** | Latency, number of docs returned, top similarity score |
| **Generation span** | Model, prompt, completion, input/output token counts |
| **Context relevance score** | Are retrieved docs relevant to the question? |
| **Answer faithfulness score** | Is the answer grounded in the retrieved context? |
| **End-to-end trace** | Full pipeline latency, cost per query |

## Quick Start

```bash
git clone https://github.com/omerfsen/llm-tracing-langfuse
cd llm-tracing-langfuse

cp .env.example .env
# Fill in ANTHROPIC_API_KEY and Langfuse keys (free tier at cloud.langfuse.com)

pip install -r requirements.txt

python examples/run_example.py
```

## Langfuse Setup (Free Tier)

1. Sign up at [cloud.langfuse.com](https://cloud.langfuse.com)
2. Create a project → copy Public Key and Secret Key
3. Add both to your `.env` file

## Docker

```bash
docker pull omerfsen/llm-tracing-langfuse:latest

docker run --rm \
  -e ANTHROPIC_API_KEY=your_key \
  -e LANGFUSE_PUBLIC_KEY=pk-lf-... \
  -e LANGFUSE_SECRET_KEY=sk-lf-... \
  -e LANGFUSE_HOST=https://cloud.langfuse.com \
  omerfsen/llm-tracing-langfuse:latest
```

## Sample Output

```
============================================================
  RAG Pipeline with Langfuse Observability
============================================================

[1/2] Ingesting documents...
Ingested 12 chunks from 4 documents.

[2/2] Running demo queries...

────────────────────────────────────────────────────────────
Q1: What is the difference between MLOps and LLMOps?
────────────────────────────────────────────────────────────
Answer:
MLOps focuses on deploying and maintaining traditional ML models...
LLMOps extends these practices to large language models and adds...

Sources retrieved:        3
Context relevance:        0.812
Answer faithfulness:      0.743
Langfuse trace:           https://cloud.langfuse.com/trace/abc123
```

## Key Concepts Demonstrated

- **Langfuse tracing** — `@observe` decorator, `update_current_generation()`, `score_current_trace()` (v4 SDK)
- **RAG chunking** — fixed-size chunks with overlap, TF-IDF embeddings for portability
- **Quality metrics** — context relevance and answer faithfulness without external eval API
- **Token cost tracking** — input/output token counts logged per generation
- **Production pattern** — class-based pipeline, environment-based config, flush on completion

## Tech Stack

- **[Langfuse](https://langfuse.com)** — LLM observability and evaluation platform
- **[Anthropic Claude](https://www.anthropic.com)** (claude-sonnet-4-6) — generation
- **scikit-learn** — TF-IDF embeddings and cosine similarity retrieval
- **Python 3.14**
- **Docker** — [omerfsen/llm-tracing-langfuse](https://hub.docker.com/r/omerfsen/llm-tracing-langfuse)

## Related Articles

- [Build a RAG Pipeline Using Azure AI Search and Azure OpenAI with Terraform](https://www.linkedin.com/pulse/build-rag-pipeline-using-azure-ai-search-openai-terraform-3amqe)
- [MLOps vs LLMOps: Why Large Language Models Force Us to Rethink Production AI](https://www.linkedin.com/pulse/mlops-vs-llmops-why-large-language-models-force-us-rethink-omer-sen-xudge/)

## Author

[Omer Sen](https://www.linkedin.com/in/omerfsen/) — Principal Consultant | DevOps · DevSecOps · MLOps · LLMOps
