"""Embedding model loading and selection.

Today we support OpenAI, but the factory is designed to grow: adding a new
provider is just registering another branch in `build_embeddings`. The rest of
the package depends only on langchain-core's `Embeddings` interface, never on a
concrete provider.
"""

from __future__ import annotations

from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from pydantic import SecretStr

from .config import Settings, get_settings
from .constants import EMBEDDING_MODEL


def build_embeddings(settings: Settings | None = None) -> Embeddings:
    """Build the embedding model (`rag.constants.EMBEDDING_MODEL`).

    To add another provider, branch here on the model name or on a new field in
    `Settings`.
    """
    settings = settings or get_settings()

    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=SecretStr(settings.openai_api_key),
    )
