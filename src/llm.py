from __future__ import annotations
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.language_models.chat_models import BaseChatModel

from src.config import CFG


def get_llm(provider_key: str | None = None) -> BaseChatModel:
    key = provider_key or CFG["llm"]["default_provider"]
    if key not in CFG["providers"]:
        raise ValueError(f"unknown provider: {key}")
    spec = CFG["providers"][key]
    common = dict(
        temperature=CFG["llm"]["temperature"],
        max_tokens=CFG["llm"]["max_tokens"],
    )
    if spec["type"] == "anthropic":
        return ChatAnthropic(model=spec["model"], **common)
    if spec["type"] == "google":
        return ChatGoogleGenerativeAI(model=spec["model"], **common)
    raise ValueError(f"unknown provider type: {spec['type']}")


def list_providers() -> list[str]:
    return list(CFG["providers"].keys())
