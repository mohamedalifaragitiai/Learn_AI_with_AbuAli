# Learn AI with AbuAli

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

> **From Zero to Production AI Systems** — A structured, hands-on learning path covering Machine Learning, Deep Learning, LLMs, RAG Systems, Agentic AI, and MLOps.

**Arabic Version / النسخة العربية:** [Learn_AI_with_AbuAli-Arabic](https://github.com/mohamedalifaragitiai/Learn_AI_with_AbuAli-Arabic)

---

## Why This Repository?

Most AI learning resources are either too theoretical or too shallow. This repository bridges that gap with:

- **Industry-aligned curriculum** — every level maps to real job expectations
- **Production-quality code** — not toy examples, but patterns you'll use at work
- **Progressive complexity** — each level builds on the previous one
- **Real projects** — not exercises, but systems you can deploy

---

## Learning Path Overview

| Level | Title | Focus | Duration |
|-------|-------|-------|----------|
| [01](en/01_Beginner/) | **Beginner** | Python for ML, Statistics, First Models | 6-8 weeks |
| [02](en/02_Graduate/) | **Graduate** | End-to-End ML Pipelines, Feature Engineering | 6-8 weeks |
| [03](en/03_Junior/) | **Junior** | APIs, Deployment, Model Serving | 6-8 weeks |
| [04](en/04_Mid_Senior/) | **Mid-Senior** | RAG Systems, Vector DBs, LLM Integration | 8-10 weeks |
| [05](en/05_Senior/) | **Senior** | Scalable LLM Systems, Fine-tuning, Evaluation | 8-10 weeks |
| [06](en/06_Senior_Expert/) | **Senior Expert** | Agentic Workflows, Multi-Agent Systems | 8-10 weeks |
| [07](en/07_Consultant/) | **Consultant** | System Design, Client Solutions, Strategy | 6-8 weeks |
| [08](en/08_Architect/) | **Architect** | Platform Design, Scale, Observability | 8-10 weeks |
| [09](en/09_Expert/) | **Expert** | Research-Level Agentic RAG, Novel Architectures | Ongoing |

**Total estimated path: 12-18 months** (depending on prior experience)

---

## Architecture

```mermaid
graph TD
    A[01 Beginner] --> B[02 Graduate]
    B --> C[03 Junior]
    C --> D[04 Mid-Senior]
    D --> E[05 Senior]
    E --> F[06 Senior Expert]
    F --> G[07 Consultant]
    F --> H[08 Architect]
    G --> I[09 Expert]
    H --> I

    style A fill:#e1f5fe
    style D fill:#fff3e0
    style F fill:#fce4ec
    style I fill:#e8f5e9
```

---

## Technology Stack

| Category | Tools |
|----------|-------|
| **Core** | Python 3.10+, NumPy, Pandas, Scikit-learn |
| **Deep Learning** | PyTorch, TensorFlow/Keras |
| **LLMs** | HuggingFace Transformers, OpenAI API, Anthropic API |
| **RAG** | LangChain, LlamaIndex, FAISS, ChromaDB, Pinecone |
| **Agents** | LangGraph, CrewAI, AutoGen |
| **MLOps** | MLflow, DVC, Docker, GitHub Actions |
| **Serving** | FastAPI, Ray Serve, vLLM, TGI |
| **Monitoring** | Prometheus, Grafana, LangSmith |

---

## Quick Start

```bash
# Clone the repository
git clone https://github.com/mohamedalifaragitiai/Learn_AI_with_AbuAli.git
cd Learn_AI_with_AbuAli

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows

# Install dependencies for your level
pip install -r requirements.txt                    # Base dependencies
pip install -r en/01_Beginner/requirements.txt     # Level-specific
```

---

## How to Use This Repository

### 1. Assess Your Level

| If you... | Start at |
|-----------|----------|
| Are new to programming/ML | **01_Beginner** |
| Know Python + basic ML | **02_Graduate** |
| Can build ML models but haven't deployed | **03_Junior** |
| Have deployed models, want LLM/RAG skills | **04_Mid_Senior** |
| Build LLM apps, want to scale | **05_Senior** |
| Want agentic/multi-agent systems | **06_Senior_Expert** |

### 2. For Each Level

1. Read the level's `README.md` for roadmap and prerequisites
2. Study `Concepts/` for theory
3. Work through `Code/` examples
4. Build the `Projects/`
5. Test yourself with `Exercises/`
6. Check `Solutions/` only after attempting

### 3. Progression Rules

- Complete **all projects** before moving to the next level
- You should be able to answer the **interview questions** confidently
- Review the **"Common Mistakes"** section to avoid pitfalls

---

## Repository Structure

```
Learn_AI_with_AbuAli/
├── README.md
├── en/
│   ├── 01_Beginner/          ← Full: Concepts, Code, Projects, Exercises, Solutions
│   ├── 02_Graduate/
│   ├── 03_Junior/
│   ├── 04_Mid_Senior/        ← Full: RAG Systems focus
│   ├── 05_Senior/
│   ├── 06_Senior_Expert/
│   ├── 07_Consultant/
│   ├── 08_Architect/
│   └── 09_Expert/
├── .github/workflows/        ← CI/CD
├── pyproject.toml
├── requirements.txt
├── Dockerfile
├── LICENSE
└── CONTRIBUTING.md
```

---

## Docker

```bash
docker build -t learn-ai .
docker run -p 8888:8888 learn-ai
```

---

## Contributing

We welcome contributions! See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">

**Built by AbuAli — Making AI education accessible to everyone.**

</div>
