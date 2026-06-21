"""Unit tests for the composed system prompt (no external services)."""

from agents.prompts import (
    DEFAULT_SECTIONS,
    SYSTEM_PROMPT,
    compose,
    examples,
    role,
    rules,
    scope,
    tone,
)


def test_default_prompt_includes_every_section():
    for section in DEFAULT_SECTIONS:
        assert section().strip() in SYSTEM_PROMPT


def test_default_prompt_has_key_cues():
    assert "Blossom" in SYSTEM_PROMPT
    assert "search_knowledge_base" in SYSTEM_PROMPT
    assert "get_us_federal_holidays" in SYSTEM_PROMPT


def test_compose_with_no_args_equals_default():
    assert compose() == SYSTEM_PROMPT


def test_compose_preserves_section_order():
    out = compose(role, rules)
    assert out.index(role().strip()) < out.index(rules().strip())


def test_compose_subset_excludes_other_sections():
    out = compose(role, scope)
    assert tone().strip() not in out
    assert examples().strip() not in out
