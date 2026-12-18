# Enterprise IT Support Agentic RAG Copilot

An Agentic RAG workflow built with **LangGraph** that answers IT-support questions from a **private knowledge base first**, falls back to **web search** only when internal evidence is weak, and **rewrites and retries** weak queries before giving up.

![Python](https://img.shields.io/badge/python-3.12+-blue)
![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-1c3c3c)
![LLM](https://img.shields.io/badge/LLM-Groq-f55036)
![Vector DB](https://img.shields.io/badge/vector%20DB-pgvector-336791)
![Search](https://img.shields.io/badge/web%20search-Tavily-7c3aed)

> **Status:** the agent workflow is implemented and runs end to end in [`main_workflow.ipynb`](main_workflow.ipynb). The FastAPI backend and web UI are scaffolded but not built yet. See the [Roadmap](#roadmap).

---

## Table of contents

1. [Business problem](#1-business-problem)
2. [How the agent works](#2-how-the-agent-works)
3. [Tech stack](#3-tech-stack)
4. [Quick start](#4-quick-start)
5. [Demo scenarios](#5-demo-scenarios)
6. [Repository layout](#6-repository-layout)
7. [Roadmap](#roadmap)
8. [Security notes](#security-notes)

---

## 1. Business problem

**Customer:** NovaRetail, a fictional 3,000-employee retail company.

The IT team maintains many documents: VPN instructions, password and MFA policy, software installation rules, laptop troubleshooting guides and service-desk runbooks. Employees still raise repetitive tickets because:

- they don't know which document has the answer,
- keyword search returns too many results,
- a plain chatbot may hallucinate,
- internal documents can be incomplete or outdated,
- some questions need current vendor information from the public web.

**Goal:** a secure IT Support Copilot that

1. searches trusted private knowledge first,
2. checks whether the retrieved evidence is good enough,
3. uses web search only when private knowledge is insufficient,
4. rewrites weak queries and retries once,
5. generates grounded answers and says which source was used.

| Employee asks | Expected behaviour |
|---|---|
| "How do I connect to the company VPN from home?" | Answer from the private KB. No public web call. |
| "What is the latest Microsoft Teams outage guidance?" | KB evidence is weak, so use web search, grade it and answer with the source stated. |
| "Hello!" | Skip retrieval entirely and reply directly. |

---

## 2. How the agent works

![Agentic RAG architecture](architecture.png)

The same flow as an editable diagram:

```mermaid
flowchart TD
    U([👤 User question]) --> R{{"1 · Route question<br/>(LLM)"}}

    R -- "greeting / small talk" --> D["9 · Direct answer"]
    R -- "IT / RAG question" --> K["2 · Retrieve from<br/>private KB (pgvector)"]

    K --> GK{{"3 · Grade KB evidence<br/>(LLM)"}}
    GK -- "good" --> AK["7 · Generate from KB"]
    GK -- "weak" --> W["4 · Web search<br/>(Tavily)"]

    W --> GW{{"5 · Grade web evidence<br/>(LLM)"}}
    GW -- "good" --> AW["8 · Generate from web"]
    GW -- "weak, retries left" --> RW["6 · Rewrite query"]
    GW -- "weak, no retries left" --> I["10 · Insufficient-evidence answer"]
    RW --> K

    D --> E([✅ Final answer + source used])
    AK --> E
    AW --> E
    I --> E

    classDef llm fill:#fff4d6,stroke:#d9a400,color:#000
    classDef tool fill:#e3f0ff,stroke:#2d7ff9,color:#000
    classDef out fill:#e6f7ea,stroke:#2e9e4f,color:#000
    class R,GK,GW,RW llm
    class K,W tool
    class AK,AW,D,I,E out
```

<sub>🟨 LLM decision &nbsp;·&nbsp; 🟦 external tool / database &nbsp;·&nbsp; 🟩 answer generation</sub>

### Why "agentic"?

A normal RAG pipeline is a straight line: `Question → Retrieve → Generate`.

This workflow **decides what to do next** based on its current state: route, retrieve, grade the evidence, choose KB or web, rewrite and retry (once, to avoid loops), then generate. Every run also reports which source produced the answer (`private_kb`, `web_search`, `direct` or `insufficient_evidence`).

### Graph state

| Field | Purpose |
|---|---|
| `question` / `current_query` | Original question and the (possibly rewritten) query used for retrieval |
| `kb_docs` | Chunks retrieved from the private KB |
| `web_results` | Formatted Tavily answer and results |
| `kb_grade` / `web_grade` | `good` or `weak`, produced by the grader LLMs |
| `answer` / `source_used` | Final answer and where it came from |
| `retry_count` | Guards the rewrite loop (`MAX_RETRIES = 1`) |

---

## 3. Tech stack

| Layer | Technology | Purpose |
|---|---|---|
| Orchestration | [LangGraph](https://langchain-ai.github.io/langgraph/) | Stateful routing and conditional edges |
| LLM | [Groq](https://groq.com/) (`openai/gpt-oss-20b`) | Routing, grading, query rewriting, answer generation |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` | Free, local, 384-dimensional |
| Vector store | PostgreSQL + [pgvector](https://github.com/pgvector/pgvector) via `langchain-postgres` | Private knowledge base |
| Web search | [Tavily](https://tavily.com/) | Fallback when the KB is insufficient |
| Structured output | Pydantic (`RouteDecision`, `EvidenceGrade`) | Reliable JSON from the LLM |
| Packaging | `uv` + Docker Compose | Reproducible environment and database |

---

## 4. Quick start

### Prerequisites

- Python 3.12+
- [`uv`](https://docs.astral.sh/uv/) (or `pip`)
- Docker (for the pgvector database)
- API keys for [Groq](https://console.groq.com/) and [Tavily](https://app.tavily.com/)

### Steps

```bash
# 1. Clone and install
git clone https://github.com/pramodmystore24/Agentic-RAG.git
cd Agentic-RAG
uv sync                      # or: pip install -r requirements.txt

# 2. Start Postgres with pgvector (localhost:5432)
docker compose up -d

# 3. Configure environment variables
cp .env.example .env         # if you don't have one, create .env as shown below
```

Create a `.env` file in the project root:

```env
GROQ_API_KEY=gsk_...
TAVILY_API_KEY=tvly-...
OPENAI_API_KEY=sk-...        # currently checked by the notebook's first cell
```

| Variable | Required | Used for |
|---|---|---|
| `GROQ_API_KEY` | ✅ | LLM calls (router, graders, rewriter, generators) |
| `TAVILY_API_KEY` | ✅ | Web-search fallback |
| `OPENAI_API_KEY` | ⚠️ | Only validated in the notebook's setup cell; no OpenAI calls are made |

```bash
# 4. Open the notebook and run all cells top to bottom
uv run jupyter lab main_workflow.ipynb
```

The notebook:

1. loads environment variables,
2. loads the LangGraph "Agentic RAG" docs page as a sample knowledge base,
3. chunks it (1000 characters, 200 overlap),
4. embeds the chunks locally and stores them in pgvector,
5. defines the nodes, builds and compiles the graph,
6. runs `ask_agent("...")` to try it.

Connection string used (matches `docker-compose.yaml`): `postgresql+psycopg://postgres:postgres@localhost:5432/postgres`

---

## 5. Demo scenarios

Run these with `ask_agent("...")` in the last notebook cell.

| # | Question | Expected path | Teaching point |
|---|---|---|---|
| A | *How do I connect to the company VPN from home?* | Router → KB → grade **good** → KB answer | Trusted internal knowledge is preferred; no web call |
| B | *Can IT support ask me to share my MFA code?* | Router → KB → grade **good** → KB answer | The model answers from company policy it was never trained on |
| C | *What is the latest Microsoft Teams outage guidance?* | KB **weak** → Tavily → web grade **good** → web answer | The agent picks another source instead of answering from irrelevant vectors |
| D | *My work communication app is acting strange after the update.* | KB weak → web weak → rewrite → retry KB | A retrieval miss isn't a failure: improve the query and retry, with a retry guard |
| E | *Hello!* | Router → direct answer | Not every message needs vector or web search |

> Demos A, B and D need an IT-handbook knowledge base loaded. The notebook currently indexes the LangGraph docs page, so try questions like *"In Agentic RAG, what happens when retrieved documents are not relevant?"* until the sample IT documents are added.

---

## 6. Repository layout

```text
.
├── main_workflow.ipynb      # Working Agentic RAG implementation (start here)
├── architecture.png         # Architecture diagram for stakeholders
├── docker-compose.yaml      # Postgres + pgvector
├── pyproject.toml           # Dependencies (uv)
├── requirements.txt         # Dependencies (pip)
├── main.py                  # Placeholder entry point
├── create_project.py        # Scaffolds the planned folder structure
├── app/                     # Planned FastAPI backend (scaffold only)
├── docs/
│   ├── generate_architecture.py  # Regenerates architecture.png (needs matplotlib)
│   └── architecture-sketch.png   # Original design sketch (shows a Pinecone variant)
└── FDE_Agentic_RAG_Problem_Statement.pdf
```

---

## Roadmap

- [ ] Move graph nodes from the notebook into `app/rag/` (`state.py`, `vectorstore.py`, `workflow.py`)
- [ ] FastAPI backend: `GET /api/health`, `POST /api/chat` (answer, source, decision trace), `POST /api/ingest` (admin-key protected)
- [ ] Web UI (HTML, CSS, JavaScript) with a visible decision path
- [ ] Document ingestion for `.pdf`, `.txt`, `.md`, `.docx`
- [ ] Sample IT knowledge base (`company_it_handbook.md`, `service_desk_runbook.md`) and `ingest_sample_kb.py`
- [ ] SQLite audit log of decision paths
- [ ] Tests and a Dockerfile for the application
- [ ] Optional Pinecone backend (`langchain-pinecone` is already a dependency)

---

## Security notes

- **Never commit `.env`.** It is listed in `.gitignore`.
- The notebook prints the first 5 characters of each API key; clear that output before sharing a notebook.
- Restrict each API key to the service that needs it, and rotate any key that has been exposed.

---

## License

See [LICENSE](LICENSE).
