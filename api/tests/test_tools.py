"""Unit tests for the agent tools — covers the holidays tool call (mocked HTTP).

Satisfies the brief's "at least one tool call" test without hitting the network.
"""

import httpx

from agents.checkpointer import to_libpq_uri
from agents.tools import get_us_federal_holidays


class _FakeResponse:
    def __init__(self, data):
        self._data = data

    def raise_for_status(self):
        return None

    def json(self):
        return self._data


def test_holidays_tool_formats_results(monkeypatch):
    sample = [
        {"date": "2026-07-03", "name": "Independence Day"},
        {"date": "2026-12-25", "name": "Christmas Day"},
    ]
    monkeypatch.setattr("agents.tools.httpx.get", lambda *a, **k: _FakeResponse(sample))

    out = get_us_federal_holidays.invoke({"year": 2026})

    assert "US federal holidays for 2026" in out
    assert "2026-07-03: Independence Day" in out
    assert "Christmas Day" in out


def test_holidays_tool_handles_api_error(monkeypatch):
    def boom(*args, **kwargs):
        raise httpx.ConnectTimeout("timed out")

    monkeypatch.setattr("agents.tools.httpx.get", boom)

    out = get_us_federal_holidays.invoke({"year": 2026})

    assert out.startswith("HOLIDAYS_API_UNAVAILABLE")


def test_holidays_tool_requests_us_endpoint(monkeypatch):
    captured = {}

    def fake_get(url, *args, **kwargs):
        captured["url"] = url
        return _FakeResponse([])

    monkeypatch.setattr("agents.tools.httpx.get", fake_get)
    get_us_federal_holidays.invoke({"year": 2026})

    assert captured["url"].endswith("/PublicHolidays/2026/US")


def test_to_libpq_uri_strips_sqlalchemy_driver():
    assert (
        to_libpq_uri("postgresql+psycopg://bloom:bloom@localhost:5432/bloom")
        == "postgresql://bloom:bloom@localhost:5432/bloom"
    )
