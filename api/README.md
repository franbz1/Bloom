# Bloom

A small, reusable **Retrieval-Augmented Generation (RAG)** module built on
LangChain, [Chonkie](https://github.com/chonkie-inc/chonkie) (chunking), OpenAI
embeddings and a PostgreSQL/pgvector vector store, with optional observability
via LangSmith.

```python
from rag import RAGPipeline

rag = RAGPipeline()
rag.ingest_directory("data")  # login & security knowledge-base PDFs

result = rag.query("Can I unlock my account myself after a lockout?")
print(result.answer)
for s in result.sources:
    print(s.source, s.page, s.score)
```

## Architecture

The package exposes a single facade, `RAGPipeline`, that composes five
injectable subsystems:

| Module             | Responsibility                                             |
| ------------------ | ---------------------------------------------------------- |
| `rag.chunking`     | Split documents into chunks (Chonkie), preserving sourcing |
| `rag.embeddings`   | Build the embedding model (OpenAI)                         |
| `rag.vectorstore`  | Index and similarity-search over Postgres/pgvector         |
| `rag.generation`   | Generate cited answers from retrieved chunks               |
| `rag.observability`| Wire up LangSmith tracing                                  |

Each subsystem is injectable, so tests can pass doubles without touching the
facade.

## Configuration

Configuration is split in two:

- **`rag.constants`** — design-time values baked into the module: model names,
  chunking parameters and the collection name. Edit the source to change them.
- **`Settings`** (`rag.config`, powered by
  [pydantic-settings](https://docs.pydantic.dev/latest/concepts/pydantic_settings/))
  — only secrets and deployment-specific values, read from the environment or a
  `.env` file:

  | Variable             | Required | Default                                                  |
  | -------------------- | -------- | -------------------------------------------------------- |
  | `OPENAI_API_KEY`     | yes      | —                                                        |
  | `DATABASE_URL`       | no       | `postgresql+psycopg://bloom:bloom@localhost:5432/bloom`  |
  | `LANGSMITH_TRACING`  | no       | `false`                                                  |
  | `LANGSMITH_API_KEY`  | no       | `""`                                                     |
  | `LANGSMITH_PROJECT`  | no       | `bloom-rag`                                              |
  | `LANGSMITH_ENDPOINT` | no       | `https://api.smith.langchain.com`                        |

  Field names map to environment variables case-insensitively, so no aliases
  are needed.

## Quickstart

```bash
docker compose up -d                      # Postgres + pgvector
cp .env.example .env                       # set OPENAI_API_KEY
uv sync
uv run python scripts/ingest_if_empty.py   # index the knowledge-base PDFs
uv run langgraph dev                        # serve the agent (Studio UI)
```

Or run the benchmark over the 10 sample prompts:

```bash
uv run python scripts/eval.py              # latency + top-k hits + scores
```

## Agent (LangGraph server)

The `agents/` package holds the **Bloom security agent**, a login & security
banking helper built with LangChain's `create_agent` abstraction (not a
hand-rolled graph):

| File                              | Responsibility                                              |
| --------------------------------- | ----------------------------------------------------------- |
| `agents/bloom_security_agent.py`  | Assembles the agent (`build_agent` / `make_graph`)          |
| `agents/prompts.py`               | Warm, login/security-scoped system prompt                   |
| `agents/tools.py`                 | `search_knowledge_base` (RAG) + `get_us_federal_holidays`   |
| `agents/middleware.py`            | `ObservabilityMiddleware` — logs model turns and tool calls |
| `agents/config.py`                | Constants: model, determinism knobs, retrieval, holidays API|

Run the LangGraph dev server (needs the DB up and `.env` set):

```bash
docker compose up -d
uv run langgraph dev        # serves the "bloom_security_agent" graph + Studio UI
```

`langgraph.json` points the server at `agents/bloom_security_agent.py:make_graph`.

Use it programmatically (session memory persisted, keyed by `thread_id`):

```python
from agents import build_agent

agent = build_agent()  # checkpointer defaults to Postgres (DATABASE_URL)
config = {"configurable": {"thread_id": "session-123"}}
out = agent.invoke(
    {"messages": [{"role": "user", "content": "I got locked out — can I unlock myself?"}]},
    config=config,
)
print(out["messages"][-1].content)
```

### Session memory (checkpointer)

`build_agent()` persists conversation state in the **same Postgres** as the
vector store (`DATABASE_URL`), via `agents/checkpointer.py` (a `PostgresSaver`
on a connection pool). Tables are created automatically on first use, so memory
survives process restarts. Pass `build_agent(checkpointer=None)` to disable it.

When served by the LangGraph platform, persistence is managed by the platform —
point it at this same database with `POSTGRES_URI_CUSTOM` (see `.env.example`).

## Observability (LangSmith)

Tracing is automatic once these are set in `.env` (see `.env.example`):

```bash
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=lsv2_...
LANGSMITH_PROJECT=bloom-rag
```

`setup_tracing()` (called by both `RAGPipeline` and the agent) reads them and
LangChain/LangGraph emit traces for every model call, tool call and retrieval
hit. The `ObservabilityMiddleware` additionally logs the same events as plain
structured logs for local runs.

## Tests

```bash
uv run pytest        # chunking + PDF loading need neither the DB nor OpenAI
```
