"""Provider selection for one tool-calling agent. Only model calls are retried."""

import logging
import os
from time import monotonic

import groq
import httpx
import openai
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

log = logging.getLogger(__name__)


def providers():
    options = {"temperature": 0, "timeout": 7, "max_retries": 0, "streaming": True}
    groq_key = os.getenv("GROQ_API_KEY_1") or os.getenv("GROQ_API_KEY")
    if groq_key:
        yield (
            "groq",
            ChatGroq(
                model="openai/gpt-oss-120b",
                api_key=groq_key,
                reasoning_effort="low",
                **options,
            ),
        )
    if os.getenv("OPENROUTER_API_KEY1"):
        yield (
            "openrouter",
            ChatOpenAI(
                model="openai/gpt-oss-120b",
                base_url="https://openrouter.ai/api/v1",
                api_key=os.environ["OPENROUTER_API_KEY1"],
                **options,
            ),
        )
    if os.getenv("OLLAMA_MODEL"):
        yield (
            "ollama",
            ChatOpenAI(
                model=os.environ["OLLAMA_MODEL"],
                base_url="http://127.0.0.1:11434/v1",
                api_key="ollama",
                **options,
            ),
        )


class Gateway:
    def __init__(self, tools):
        self.models = [(name, model.bind_tools(tools)) for name, model in providers()]
        self.retry_at = {}

    def invoke(self, messages):
        for name, model in self.models:
            if monotonic() < self.retry_at.get(name, 0):
                continue
            try:
                answer = model.invoke(messages, config={"run_name": f"chat-{name}"})
                if not answer.invalid_tool_calls and (
                    answer.tool_calls or answer.text.strip()
                ):
                    return answer
            except (
                groq.APIError,
                openai.APIError,
                httpx.HTTPError,
                TimeoutError,
                ValueError,
            ) as exc:
                log.warning("Chat provider %s failed (%s)", name, type(exc).__name__)
                self.retry_at[name] = monotonic() + 30
        return None
