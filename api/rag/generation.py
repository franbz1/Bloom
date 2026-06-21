"""Answer generation with source citation.

Takes the retrieved chunks, formats them as a numbered context block and asks
the LLM to answer **citing** the sources with `[n]` markers. This way the
sourcing not only travels in the metadata but is also reflected in the answer.
"""

from __future__ import annotations

from typing import cast

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from .config import Settings, get_settings
from .constants import CHAT_MODEL
from .models import SourceChunk

_SYSTEM_PROMPT = (
    "You are an assistant that answers questions using EXCLUSIVELY the provided "
    "context. Cite the relevant sources with markers like [1], [2] right after "
    "the statement that uses them. If the context does not contain the answer, "
    "say so clearly instead of making things up."
)


class Generator:
    """Wraps a chat model to produce cited answers."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._llm = ChatOpenAI(
            model=CHAT_MODEL,
            api_key=SecretStr(self.settings.openai_api_key),
            temperature=0,
        )

    @staticmethod
    def _format_context(sources: list[SourceChunk]) -> str:
        blocks = []
        for i, src in enumerate(sources, start=1):
            blocks.append(f"[{i}] (source: {src.source})\n{src.content}")
        return "\n\n".join(blocks)

    def generate(self, question: str, sources: list[SourceChunk]) -> str:
        """Generate an answer to `question` grounded in `sources`."""
        if not sources:
            return "I couldn't find relevant context to answer this question."

        context = self._format_context(sources)
        user_prompt = (
            f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer citing the sources with [n]."
        )

        response = self._llm.invoke(
            [SystemMessage(content=_SYSTEM_PROMPT), HumanMessage(content=user_prompt)]
        )
        return cast(str, response.content)
