# 🔬 ResearchFlow-AI

> **An Autonomous Multi-Agent AI System for In-Depth Academic Research & Literature Synthesis.**

[![Python Version](https://img.shields.io/badge/python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Multi--Agent-FF6F00?style=for-the-badge)](https://www.langchain.com/)
[![React](https://img.shields.io/badge/React-19-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://react.dev/)
[![Render Live](https://img.shields.io/badge/Backend-Render-46E3B7?style=for-the-badge&logo=render&logoColor=black)](https://researchflow-ai-7l4q.onrender.com/)
[![Vercel Live](https://img.shields.io/badge/Frontend-Vercel-000000?style=for-the-badge&logo=vercel&logoColor=white)](https://vercel.com/)

---

## 🌐 Live Deployments & Endpoints

- 🟢 **Live Backend API (Render)**: [https://researchflow-ai-7l4q.onrender.com/](https://researchflow-ai-7l4q.onrender.com/)
- 🩺 **Health Check Endpoint**: [https://researchflow-ai-7l4q.onrender.com/health](https://researchflow-ai-7l4q.onrender.com/health)
- 📖 **Interactive OpenAPI Docs**: [https://researchflow-ai-7l4q.onrender.com/docs](https://researchflow-ai-7l4q.onrender.com/docs)
- ⚡ **Frontend Application (Vercel)**: React + Vite SPA (`frontend/`)

---

## 🌟 Multi-Agent Graph Architecture

**ResearchFlow-AI** orchestrates 7 specialized agents inside a stateful **LangGraph** workflow to automate topic decomposition, paper retrieval, task-isolated vector RAG, parallel sub-question synthesis, cross-question contradiction detection, and citation-integrity auditing.

```mermaid
flowchart TD
    Start([User Topic Input]) --> Planner[🧠 1. Planner Agent]
    Planner -->|Decomposes into 3-5 Sub-Questions| Research[📚 2. Research Agent]

    subgraph Retrieval Layer
        Research -->|Fetch ArXiv / S2 Papers| Parser[📄 PDF Parser & Token Chunking]
        Parser -->|ONNX FastEmbed + Task-Isolated Upsert| VectorDB[(⚡ ChromaDB Vector Store)]
    end

    Research --> Router[🔀 3. Deterministic Router]

    Router -->|Targeted Retry for Failing SubQs| Research
    Router -->|Coverage Met / Budget Cap| Analysis[⚡ 4. Parallel Analyst Agents]

    Analysis --> Merge[🤝 5. Merge Agent]

    Merge -->|Retry Sub-Question| Router
    Merge -->|Consensus Reached| Report[📝 6. Report Synthesis Agent]

    Report --> Critic[🛡️ 7. Critic Audit Agent]

    Critic -->|Requested Revision max 1| Report
    Critic -->|Approved / Ship with Flags| End([🏆 Final Grounded Research Report])
```

---

## 🤖 The 7 Autonomous Agents

| Agent | Responsibility | Implementation File |
| :--- | :--- | :--- |
| **1. Planner Agent** | Decomposes topic into 3–5 targeted sub-questions with search queries. Enforces code-level verbatim topic rejection and retry-once validation. | [`backend/app/nodes/planner.py`](backend/app/nodes/planner.py) |
| **2. Research Agent** | Executes zero-LLM dual-source retrieval (ArXiv with Semantic Scholar fallback), targeted retries for `failing_subqs`, PDF parsing, and task-scoped ChromaDB indexing. | [`backend/app/nodes/research.py`](backend/app/nodes/research.py) |
| **3. Router Agent** | Deterministically evaluates sub-question coverage, retry caps, and call budget (`0` LLM calls) to route between broadening, alt-source retrieval, or analysis. | [`backend/app/nodes/router.py`](backend/app/nodes/router.py) |
| **4. Analysis Agent** | Runs concurrent sub-question synthesis (`ThreadPoolExecutor(max_workers=5)`) over task-isolated vector chunks (or `BM25Okapi` fallback) with citation membership guardrails. | [`backend/app/nodes/analysis.py`](backend/app/nodes/analysis.py) |
| **5. Merge Agent** | Cross-examines sub-question answers to surface cross-question contradictions and trade-offs without silently dropping conflicts. | [`backend/app/nodes/merge.py`](backend/app/nodes/merge.py) |
| **6. Report Agent** | Synthesizes structured publication-grade reports and quarantines unverified paper IDs via set-comparison guardrails. | [`backend/app/nodes/report.py`](backend/app/nodes/report.py) |
| **7. Critic Agent** | Audits draft prose for confidence inflation against underlying `low_confidence` / `insufficient_evidence` flags before shipping (max 1 revision). | [`backend/app/nodes/critic.py`](backend/app/nodes/critic.py) |

---

## 🧠 Engineering Highlights & Trade-offs

- **Bounded Retry Loops & Budget-Aware Stopping**: Every cycle in the graph is strictly bounded—sub-question retrieval retries are capped at 2 per sub-question, critic-driven report revisions are capped at 1, and global LLM execution respects `max_call_budget`. This guarantees termination and predictable latency/cost during live runs.
- **Deterministic Zero-LLM Routing**: `router_node` diagnoses retrieval gaps (`query_too_narrow`, `wrong_topical_angle`, `zero_chunks_found`) and enforces caps purely in Python with zero LLM calls (`0` tokens), avoiding wasted budget on meta-orchestration.
- **Task-Isolated ChromaDB RAG**: Chunk IDs (`{task_id}::{paper_id}::chunk_{i}`) and metadata (`task_id`) isolate vector queries (`where={"task_id": task_id}`) per session so consecutive or concurrent research topics never pollute each other.
- **ONNX Low-RAM Embedding Optimization (512 MB Cloud Tier)**: Replaced PyTorch + `sentence-transformers` with ONNX-based `fastembed` (`BAAI/bge-small-en-v1.5`, `< 150 MB` RAM), paired with a clean `BM25Okapi` lexical scoring fallback over `state["papers"]` if dense embeddings are unavailable.
- **Single-Pass Streaming Telemetry**: The FastAPI background runner executes `research_graph.stream(...)` once, accumulating per-node token/call metrics (`node_metrics`) into SQLite (`node_metrics_json`) and surfacing live `Live API` vs `Mock Mode` status in the UI.

---

## 🛠️ Project Directory Structure

```text
ResearchFlow-AI/
├── render.yaml                       # Render Web Service Blueprint
├── requirements.txt                  # Python backend dependencies
├── pytest.ini                        # Pytest suite configuration
├── backend/
│   ├── app/
│   │   ├── main.py                   # FastAPI entrypoint, lifespan, CORS, /health
│   │   ├── graph.py                  # LangGraph state graph & conditional edges
│   │   ├── state.py                  # ResearchState TypedDict & node_metrics helper
│   │   ├── nodes/                    # 7 agent nodes (planner, research, router, analysis, merge, report, critic)
│   │   ├── routes/                   # REST API endpoints (/api/research)
│   │   ├── schemas/                  # Pydantic schemas & validation contracts
│   │   ├── services/                 # Groq client, FastEmbed/BM25, ChromaDB, ArXiv, S2, PDF parser
│   │   └── db/                       # SQLite session & metrics persistence
│   └── tests/                        # Automated unit & integration test suite
└── frontend/
    ├── vercel.json                   # Vercel SPA rewrite configuration
    ├── .env.example                  # Frontend environment template
    ├── package.json                  # React + Vite dependencies
    ├── vite.config.ts                # Vite SPA build config
    └── src/
        ├── App.tsx                   # Main orchestrator, polling & cold-start handling
        ├── components/               # Header, TopicForm, PipelineProgress, ReportView, HistoryPanel
        └── services/api.ts           # Typed REST client & mock fallback engine
```

---

## ☁️ Architecture & Cloud Deployment

ResearchFlow-AI splits cleanly into a **Vercel static SPA** (`frontend/`) and a **Render Python Web Service** (`backend/`):

### Backend (Render)
- **Blueprint**: [`render.yaml`](render.yaml)
- **Root Directory**: `.` (repository root)
- **Build Command**: `pip install --upgrade pip && pip install -r requirements.txt`
- **Start Command**: `PYTHONPATH=. uvicorn backend.app.main:app --host 0.0.0.0 --port $PORT`
- **Health Check Path**: `/health`
- **Environment Variables**:
  - `PYTHON_VERSION` = `3.11.0`
  - `PYTHONPATH` = `.`
  - `GROQ_MODEL` = `llama-3.3-70b-versatile`
  - `CORS_ORIGINS` = `*` (or your comma-separated Vercel production/preview URLs)
  - `GROQ_API_KEY` = `<your-groq-api-key>` (set manually in Render Dashboard)

### Frontend (Vercel)
- **Root Directory**: `frontend`
- **Framework Preset**: `Vite`
- **Build Command**: `npm run build`
- **Output Directory**: `dist`
- **SPA Fallback**: Handled by [`frontend/vercel.json`](frontend/vercel.json)
- **Environment Variable**:
  - `VITE_API_BASE_URL` = `https://researchflow-ai-7l4q.onrender.com`

---

## ⚙️ Local Development Setup

### 1. Backend (FastAPI)

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS:        source .venv/bin/activate

pip install -r requirements.txt
cp backend/.env.example backend/.env
# Add GROQ_API_KEY in backend/.env

PYTHONPATH=. uvicorn backend.app.main:app --reload --port 8000
```

API docs: `http://localhost:8000/docs` · Health check: `http://localhost:8000/health`

### 2. Frontend (React + Vite)

```bash
cd frontend
npm install
cp .env.example .env.local
# Set VITE_API_BASE_URL=http://localhost:8000 in .env.local
npm run dev
```

---

## 🧪 Automated Test Suite (44 Tests)

```bash
python -m pytest backend/tests/ -v
```

- [`test_planner.py`](backend/tests/test_planner.py): Verbatim topic rejection, sub-question count bounds, retry-once hard fail, and `/api/research/plan`.
- [`test_research.py`](backend/tests/test_research.py): Zero-result tolerance, deduplication, zero-LLM guarantee, PDF errors, and targeted `failing_subqs` retries.
- [`test_router.py`](backend/tests/test_router.py) & [`test_week4_loop.py`](backend/tests/test_week4_loop.py): Deterministic routing, cause-driven strategy selection, max-2 retry cap, and budget-aware stopping.
- [`test_analysis.py`](backend/tests/test_analysis.py): Parallel fan-out, task-isolated ChromaDB filtering, citation membership guardrail, and BM25 fallback.
- [`test_embeddings.py`](backend/tests/test_embeddings.py): FastEmbed unavailability handling without hash fallback, `BM25Okapi` ranking, and ChromaDB `task_id` isolation.
- [`test_groq_client.py`](backend/tests/test_groq_client.py): Shared Groq retry client, markdown fence stripping, token extraction, and per-node `node_metrics`.
- [`test_merge.py`](backend/tests/test_merge.py), [`test_report.py`](backend/tests/test_report.py), [`test_critic.py`](backend/tests/test_critic.py): Cross-subquestion conflict attribution, report citation quarantine, and critic revision limits.
- [`test_routes_research.py`](backend/tests/test_routes_research.py): Single-stream background execution, SQLite `node_metrics` persistence, `/health`, and `render.yaml` validation.
- [`test_semantic_scholar_client.py`](backend/tests/test_semantic_scholar_client.py): Semantic Scholar retry/backoff and payload parsing.

---

## 📜 License

Distributed under the MIT License. See `LICENSE` for more information.
