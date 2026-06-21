"""The 10 sample Login & Security prompts from the test brief.

Single source of truth shared by the test suite and `scripts/eval.py`. Each
entry records the question plus the grounding we expect, so we can score
retrieval (did we surface the right document?) and answers (did we mention the
key facts?) automatically.

`expected_docs` are filename stems; a retrieval is considered grounded if *any*
of them appears in the top-k hits. `answer_keywords` are lowercased substrings
we expect to see in a correct, grounded answer.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class SamplePrompt:
    id: int
    question: str
    expected_docs: tuple[str, ...]
    answer_keywords: tuple[str, ...] = ()
    uses_holidays: bool = False
    tags: tuple[str, ...] = field(default_factory=tuple)


SAMPLE_PROMPTS: tuple[SamplePrompt, ...] = (
    SamplePrompt(
        1,
        "I got locked out after entering the wrong password. Can I unlock myself?",
        expected_docs=("Login_Security_Items", "Magic_Training_Member_Admin"),
        answer_keywords=("30 minutes", "reset"),
        tags=("lockout",),
    ),
    SamplePrompt(
        2,
        "What are the password rules? Can you list them quickly?",
        expected_docs=("Login_Security_Items",),
        answer_keywords=("12", "character"),
        tags=("password",),
    ),
    SamplePrompt(
        3,
        "Why do I keep getting verification codes when I log in?",
        expected_docs=("Personal_Banking_Training",),
        answer_keywords=("device", "code"),
        tags=("mfa",),
    ),
    SamplePrompt(
        4,
        'How often does "remember this device" expire?',
        expected_docs=("Personal_Banking_Training",),
        answer_keywords=("30 days",),
        tags=("remember_me",),
    ),
    SamplePrompt(
        5,
        "I forgot my username — how do I recover it?",
        expected_docs=("Login_Security_Items",),
        answer_keywords=("username", "email"),
        tags=("username",),
    ),
    SamplePrompt(
        6,
        "I changed phones and now my codes don't work. What should I do?",
        expected_docs=("Personal_Banking_Training",),
        answer_keywords=("authenticator",),
        tags=("mfa",),
    ),
    SamplePrompt(
        7,
        "Please help me reset my password safely.",
        expected_docs=("Magic_Training_Member_Admin", "Login_Security_Items"),
        answer_keywords=("reset", "link"),
        tags=("password",),
    ),
    SamplePrompt(
        8,
        "Can I unlock a phone-banking user without calling support?",
        expected_docs=("Magic_Phone_Banking_Training",),
        answer_keywords=("30 minutes", "pin"),
        tags=("lockout",),
    ),
    SamplePrompt(
        9,
        "I signed up, but I'm stuck — where do I finish my setup?",
        expected_docs=("Sign_Up_Set_Up_Online_Access",),
        answer_keywords=("verif",),
        tags=("signup",),
    ),
    SamplePrompt(
        10,
        "If I start a password reset on a federal holiday, when should I expect the next step?",
        expected_docs=("Login_Security_Items",),
        answer_keywords=("holiday", "business day"),
        uses_holidays=True,
        tags=("password", "holidays"),
    ),
)
