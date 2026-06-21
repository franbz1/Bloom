"""Unit tests for chunk metadata enrichment (no external services)."""

from rag.metadata import detect_headings, section_heading_for, topic_tags

_PAGE = (
    "1. Password Rules\n"
    "Your password must be at least 12 characters.\n"
    "2. Account Lockout Policy\n"
    "After 5 incorrect attempts the account is locked for 30 minutes.\n"
    "1. On the sign-in page choose Forgot password and follow the emailed link.\n"
)


def test_detect_headings_finds_section_titles_not_list_items():
    titles = [h for _, h in detect_headings(_PAGE)]
    assert "1. Password Rules" in titles
    assert "2. Account Lockout Policy" in titles
    # The numbered *list item* (a long sentence) must not be treated as a heading.
    assert not any("sign-in page" in t for t in titles)


def test_section_heading_for_uses_nearest_preceding_heading():
    headings = detect_headings(_PAGE)
    pwd_offset = _PAGE.index("Your password")
    lockout_offset = _PAGE.index("After 5")
    assert section_heading_for(headings, pwd_offset) == "1. Password Rules"
    assert section_heading_for(headings, lockout_offset) == "2. Account Lockout Policy"


def test_section_heading_for_handles_missing():
    assert section_heading_for([], 5) is None
    assert section_heading_for(detect_headings(_PAGE), None) is None


def test_topic_tags_match_expected_topics():
    assert "password" in topic_tags("Your password keeps your money safe.")
    assert "lockout" in topic_tags("The account is locked; you can unlock it.")
    assert "mfa" in topic_tags("We send a 6-digit verification code.")
    assert "remember_me" in topic_tags("Tick remember this device to stay trusted.")
    assert "username" in topic_tags("Recover your username from the sign-in page.")
    assert topic_tags("hello world") == []
