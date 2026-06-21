# Blossom Banking Helper 🌸

A warm, retrieval-augmented **banking helper** that answers **Login & Security**
questions for Blossom Banking members and support staff. Answers are grounded in
a knowledge base built from PDFs, cite the exact source page, and call one public
API (US Federal Holidays) when timing around a holiday matters.

This is a monorepo with a Python **LangGraph** backend and a **Next.js** chat UI.

https://github.com/user-attachments/assets/883b3a74-6161-4f1e-8ef3-d0c035477a1c

https://github.com/user-attachments/assets/64b1cb04-62fb-45c0-a352-20274b128bf3



```
┌──────────────┐     HTTP      ┌─────────────────────────┐     SQL      ┌────────────────────┐
│  web (Next)  │ ────────────▶ │  api (LangGraph server) │ ───────────▶ │ Postgres + pgvector │
│ agent-chat-ui│  :3000        │  Bloom security agent   │  :2024       │ vectors + sessions  │
└──────────────┘               └─────────────────────────┘              └────────────────────┘
                                          │
                                          ├─ tool: search_knowledge_base (RAG over data/*.pdf)
                                          └─ tool: get_us_federal_holidays (Nager.Date public API)
```

- **`api/`** — the agent (LangChain `create_agent`), the RAG module (LangChain +
  Chonkie + OpenAI embeddings + pgvector), tools, middleware, the knowledge-base
  PDFs and the evaluation script. See [api/README.md](api/README.md) for internals.
- **`web/`** — a streaming chat front end (Next.js) that talks to the LangGraph
  API. Based on LangChain's **agent-chat-ui**
  ([github.com/langchain-ai/agent-chat-ui](https://github.com/langchain-ai/agent-chat-ui),
  MIT © 2025 Brace Sproul).

> **API design note** — the backend is exposed as the **native LangGraph server
> API** rather than a custom `POST /chat`. This is deliberate: it gives us
> LangGraph's native token streaming (SSE), thread management and Postgres-backed
> persistence out of the box, and lets the chat UI talk to it through the official
> LangGraph SDK.

---

## Run it

### One-liner (full stack)

```bash
cp .env.example .env          # set OPENAI_API_KEY (LangSmith keys optional)
docker compose up --build
```

Then open the chat UI at **http://localhost:3000** (API at http://localhost:2024).
The API container ingests the knowledge base on first start, then serves the
agent. Postgres data persists in a named volume, so restarts keep the index and
session memory.

### Local dev (run pieces directly)

```bash
# 1. Database
docker compose up -d postgres

# 2. Backend (LangGraph agent) — from api/
cd api
cp .env.example .env          # set OPENAI_API_KEY
uv sync
uv run python scripts/ingest_if_empty.py   # index the PDFs into pgvector
uv run langgraph dev                         # http://localhost:2024 (+ Studio UI)

# 3. Frontend (chat UI) — from web/
cd ../web
cp .env.example .env          # NEXT_PUBLIC_API_URL=http://localhost:2024
                              # NEXT_PUBLIC_ASSISTANT_ID=bloom_security_agent
pnpm install
pnpm dev                      # http://localhost:3000
```

---

## Knowledge base (the test documents)

The PDFs the RAG ingests live in **[`api/data/`](api/data/)**:

| File | Topic |
| --- | --- |
| `Login_Security_Items.pdf` | password rules, username recovery, lockout, reset |
| `Personal_Banking_Training.pdf` | sign-in UX, MFA codes, remember-me, phone change |
| `Sign_Up_Set_Up_Online_Access.pdf` | account creation, verification, stuck setup |
| `Magic_Training_Back_Office.pdf` | staff admin: unlock / suspend / reset |
| `Magic_Training_Member_Admin.pdf` | member security settings, self-unlock, safe reset |
| `Magic_Phone_Banking_Training.pdf` | phone-banking PIN: create / lock / unlock / reset |

**To swap the test documents:** drop your own PDFs into `api/data/` (replace or
add), then re-index. Ingestion preserves the **page number** for citations, so
text-based (selectable) PDFs work best.

```bash
cd api
# Force a clean re-index after changing the PDFs:
uv run python scripts/eval.py --reingest --no-agent
# (or, programmatically: RAGPipeline().reset() then .ingest_directory("data"))
```

---

## Evaluation dataset

`api/scripts/eval.py` runs the **10 sample Login & Security prompts** from the
brief end-to-end and prints, per prompt, the retrieval **top-k hits** (doc +
page + distance) and the **answer latency**, then a scorecard:

```bash
cd api
uv run python scripts/eval.py             # full run (ingests if empty)
uv run python scripts/eval.py --reingest  # clean re-index first
uv run python scripts/eval.py --no-agent  # retrieval-only (no LLM cost)
```

It scores: **grounding** (expected document surfaced), **citations present**,
**answer-keyword grounding**, the **holidays tool** usage on prompt 10 (info),
and the **answer latency** against the 5s SLA (≈3s typical). The prompts and their expected
grounding are defined in [`api/agents/sample_prompts.py`](api/agents/sample_prompts.py)
and reused by the test suite.

Automated tests (retriever + tool call + prompt/agent):

```bash
cd api
uv run pytest          # unit tests run with no services
uv run pytest --cov    # with coverage (integration tests need Postgres + OpenAI)
```

---

## How it meets the test requirements

| # | Requirement | Status | Where |
| --- | --- | --- | --- |
| 1.1 | RAG over local KB from PDFs | ✅ | `api/rag/*`, `api/data/*.pdf` |
| 1.2 | Exactly one public API (US Federal Holidays) | ✅ | `agents/tools.py::get_us_federal_holidays` (Nager.Date) |
| 1.3 | Cite source page(s), avoid hallucinations | ✅ | page in chunk metadata → cited in answers; prompt grounds on KB only |
| 1.4 | p95 ≤ 5s on the answer | ✅ | ≈3s typical answer latency (see `scripts/eval.py`) |
| 2A | RAG + one tool + Login/Security scope + safety rails | ✅ | composed prompt `agents/prompts.py`, `agents/tools.py` |
| 2B | API: chat with citations + tool_calls | ✅ | native **LangGraph server API** (runs/threads/streaming) — intentional, to use LangGraph's native features; messages carry tool calls & cited sources |
| 2B | SSE streaming (bonus) | ✅ | LangGraph server streams tokens; UI renders progressively |
| 2B | Minimal web/chat UI | ✅ | `web/` (agent-chat-ui) |
| 2B | Per-message citations (doc + page) | ✅ | answers cite `(Doc, p.N)` |
| 2B | Warm, encouraging copy | ✅ | `agents/prompts.py` (`tone`, `examples`) |
| 3 | Determinism knobs (temperature/top-p) | ✅ | env-configurable via `Settings` (`TEMPERATURE`/`TOP_P`) + `build_agent(temperature=, top_p=)`; per-request params land with the `/chat` endpoint |
| 3 | Observability: log tool calls + retrieval hits; latency | ✅ | `ObservabilityMiddleware`, tool logs (doc+page), per-call latency + LangSmith |
| 3 | Tests for retriever + ≥1 tool call | ✅ | `tests/test_retriever.py`, `tests/test_tools.py` |
| 4 | LangGraph/LangChain orchestration | ✅ | `create_agent` |
| 4 | Local vector DB | ✅ | Postgres + pgvector |
| 4 | Dockerized one-liner | ✅ | `docker compose up --build` (Postgres + api + web) |
| 5 | Ingest the listed login/security PDFs | ✅ | all 6 in `api/data/` |
| 5 | Preserve page numbers; evaluate script | ✅ | per-page ingest; `scripts/eval.py` |
| 5 | Store section_heading + topic tags | ✅ | `rag/metadata.py` adds `section_heading` + tags (password, lockout, mfa, remember_me, username) to chunk metadata |
| 6 | scripts/eval.py runs 10 prompts (latency + top-k) | ✅ | `api/scripts/eval.py` |
| 8 | README + architecture diagram | ✅ | READMEs + [docs/architecture.svg](docs/architecture.svg) |
| Bonus | State persistence beyond process | ✅ | Postgres checkpointer (`agents/checkpointer.py`) |
| Bonus | Testing framework (pytest/fixtures/httpx/coverage) | ✅ | `tests/`, `pytest-cov` |
| Bonus | Config discipline (.env.example, env secrets) | ✅ | `.env.example`, `rag/config.py` |
| Bonus | MCP server exposing holidays tool | ❌ | not implemented |
| Bonus | Public deployment + healthcheck | ❌ | not implemented |
| Bonus | Quality gates (ruff/isort/mypy/bandit/pre-commit) | ✅ | ruff (lint+format), mypy, bandit, pre-commit configured & applied across `api/` |

Legend: ✅ done · ⚠️ partial / caveat · ❌ not done (bonus).

---

## Not implemented (optional bonus)

- **MCP server** exposing the holidays tool.
- **Public deployment** with a healthcheck.
