"""Benchmark the Bloom security agent against the 10 sample prompts.

Runs each prompt, printing per-prompt latency and top-k retrieval hits, then a
summary that scores the result against the test's requirements:

  - Grounding:  expected document surfaced in the top-k hits.
  - Citations:  the answer cites a page.
  - Tool use:   the holidays prompt actually calls the holidays API.
  - Latency:    p95 of the end-to-end answer <= 5s SLA.

Usage (from the `api/` directory, with Postgres up and `.env` set):

    uv run python scripts/eval.py            # ingest-if-empty, full agent run
    uv run python scripts/eval.py --reingest # force a clean re-ingest first
    uv run python scripts/eval.py --no-agent # retrieval-only (no LLM calls)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Allow `python scripts/eval.py` without installing the project.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.sample_prompts import SAMPLE_PROMPTS  # noqa: E402
from rag import RAGPipeline  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SLA_MS = 5000.0
TOP_K = 4


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile (pct in 0..100)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, -(-len(ordered) * pct // 100))  # ceil
    return ordered[int(rank) - 1]


def collect_tool_calls(messages) -> list[str]:
    names: list[str] = []
    for msg in messages:
        for tc in getattr(msg, "tool_calls", None) or []:
            name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", None)
            if name:
                names.append(name)
    return names


def ensure_ingested(rag: RAGPipeline, reingest: bool) -> None:
    if reingest:
        print("Re-ingesting knowledge base...")
        rag.reset()
        rag.ingest_directory(str(DATA_DIR))
    elif not rag.retrieve("password", k=1):
        print("Knowledge base empty — ingesting...")
        rag.ingest_directory(str(DATA_DIR))


def main() -> int:
    parser = argparse.ArgumentParser(description="Eval the 10 sample prompts.")
    parser.add_argument("--reingest", action="store_true", help="clean re-ingest first")
    parser.add_argument("--no-agent", action="store_true", help="retrieval only (no LLM)")
    parser.add_argument("-k", type=int, default=TOP_K, help="top-k for retrieval")
    args = parser.parse_args()

    rag = RAGPipeline()
    ensure_ingested(rag, args.reingest)

    agent = None
    if not args.no_agent:
        from agents.bloom_security_agent import build_agent

        agent = build_agent()

    latencies: list[float] = []
    grounded_count = 0
    cited_count = 0
    keyword_count = 0
    holidays_ok = True

    print("\n" + "=" * 78)
    for sp in SAMPLE_PROMPTS:
        t0 = time.perf_counter()
        hits = rag.retrieve(sp.question, k=args.k)
        retrieval_ms = (time.perf_counter() - t0) * 1000

        retrieved_docs = [Path(h.source).name for h in hits]
        grounded = any(any(doc in name for name in retrieved_docs) for doc in sp.expected_docs)
        grounded_count += grounded

        print(f"\n[{sp.id:>2}] {sp.question}")
        print(f"     retrieval: {retrieval_ms:6.0f} ms   top-{args.k} hits:")
        for h in hits:
            page = f"p.{h.page}" if h.page is not None else "p.?"
            score = f"{h.score:.3f}" if h.score is not None else "n/a"
            print(f"         - {Path(h.source).name:<34} {page:<6} dist={score}")
        print(f"     grounded:  {'YES' if grounded else 'NO '}  (expected {sp.expected_docs})")

        if agent is not None:
            t1 = time.perf_counter()
            result = agent.invoke(
                {"messages": [{"role": "user", "content": sp.question}]},
                config={"configurable": {"thread_id": f"eval-{sp.id}"}},
            )
            total_ms = (time.perf_counter() - t1) * 1000
            latencies.append(total_ms)

            messages = result["messages"]
            answer = messages[-1].content if messages else ""
            answer_l = answer.lower()
            tool_names = collect_tool_calls(messages)

            cited = ("p." in answer_l) or ("page" in answer_l)
            cited_count += cited
            kw_hit = (
                all(k.lower() in answer_l for k in sp.answer_keywords)
                if sp.answer_keywords
                else True
            )
            keyword_count += kw_hit
            if sp.uses_holidays and "get_us_federal_holidays" not in tool_names:
                holidays_ok = False

            sla = "OK" if total_ms <= SLA_MS else "SLOW"
            print(f"     answer:    {total_ms:6.0f} ms [{sla}]  tools={tool_names or '[]'}")
            print(
                f"     checks:    cited={'Y' if cited else 'N'}  keywords={'Y' if kw_hit else 'N'}"
            )
            print(f"     > {answer.strip()[:300]}")

    n = len(SAMPLE_PROMPTS)
    print("\n" + "=" * 78)
    print("SUMMARY")
    print(f"  Grounding (retrieval hit):  {grounded_count}/{n}")

    if agent is not None:
        p50 = percentile(latencies, 50)
        p95 = percentile(latencies, 95)
        sla_pass = p95 <= SLA_MS
        print(
            f"  Answer latency:             p50={p50:.0f} ms  p95={p95:.0f} ms  "
            f"(max={max(latencies):.0f})"
        )
        print(f"  Latency SLA (p95 <= {SLA_MS:.0f}ms):  {'PASS' if sla_pass else 'FAIL'}")
        print(f"  Citations present:          {cited_count}/{n}")
        print(f"  Answer-keyword grounding:   {keyword_count}/{n}")
        # Informational: the agent decides whether to call the holidays API
        # (we nudge it via the prompt rather than forcing the tool).
        print(f"  Holidays tool on prompt 10: {'used' if holidays_ok else 'not used'} (info)")

    print("=" * 78)

    # Hard requirements gating the exit code: grounding + the p95 latency SLA.
    failed = grounded_count < n
    if agent is not None:
        failed = failed or percentile(latencies, 95) > SLA_MS
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
