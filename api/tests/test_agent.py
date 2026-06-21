"""Structural tests for the agent wiring.

Needs an OpenAI key to construct the chat model (no network call, no DB —
`make_graph` leaves persistence to the platform). Skips without a key.
"""

import pytest

from tests.conftest import openai_available

pytestmark = pytest.mark.skipif(not openai_available(), reason="OPENAI_API_KEY not configured")


def test_agent_compiles_with_model_and_tools():
    from agents.bloom_security_agent import make_graph

    graph = make_graph()
    nodes = list(graph.get_graph().nodes)
    assert "model" in nodes
    assert "tools" in nodes


def test_agent_exposes_the_two_expected_tools():
    from agents.tools import get_us_federal_holidays, search_knowledge_base

    assert search_knowledge_base.name == "search_knowledge_base"
    assert get_us_federal_holidays.name == "get_us_federal_holidays"
