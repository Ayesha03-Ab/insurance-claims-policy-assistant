"""
LLM access. The LLM only WRITES answers from facts the tools and retrieval found;
it never supplies facts itself. If no LLM is configured, `get_llm()` returns None
and the graph falls back to deterministic, template-based answers, so the whole
project still runs (and can be tested) without any key or credits.

Providers (set LLM_PROVIDER, or leave "auto"):
  openrouter  Llama (or any model) through OpenRouter's OpenAI-compatible API
  anthropic   Claude
  none        template answers only

To add another provider, change only this file: return any object with
`.invoke(messages)` that gives back something with a `.content` string.
"""
import logging
import os
from functools import lru_cache
from . import config

log = logging.getLogger(__name__)


class FallbackChat:
    """Tries each model in order; the first one that answers wins.
    Useful on OpenRouter, where free models get rate-limited or rotate away."""

    def __init__(self, models: list[str], make_client):
        self.model_names = models
        self.clients = [make_client(m) for m in models]
        self.last_used: str | None = None

    def invoke(self, messages):
        errors = []
        for name, client in zip(self.model_names, self.clients):
            try:
                reply = client.invoke(messages)
                self.last_used = name
                return reply
            except Exception as exc:                       # rate limit, 404, timeout, ...
                log.warning("OpenRouter model %s failed: %s", name, str(exc)[:150])
                errors.append(f"{name}: {type(exc).__name__}")
        raise RuntimeError("all OpenRouter models failed: " + "; ".join(errors))


def _openrouter():
    from langchain_openai import ChatOpenAI
    key = os.environ["OPENROUTER_API_KEY"]
    headers = {"X-Title": config.OPENROUTER_APP_NAME}

    def make(model: str):
        return ChatOpenAI(model=model, api_key=key, base_url=config.OPENROUTER_BASE_URL,
                          temperature=config.LLM_TEMPERATURE, max_tokens=900,
                          timeout=60, max_retries=1, default_headers=headers)

    models = [config.OPENROUTER_MODEL] + [m for m in config.OPENROUTER_FALLBACK_MODELS
                                          if m != config.OPENROUTER_MODEL]
    return FallbackChat(models, make)


def _anthropic():
    from langchain_anthropic import ChatAnthropic
    return ChatAnthropic(model=config.ANTHROPIC_MODEL, temperature=config.LLM_TEMPERATURE, max_tokens=900)


@lru_cache(maxsize=1)
def get_llm():
    provider = config.LLM_PROVIDER
    if provider == "none":
        return None
    order = ["openrouter", "anthropic"] if provider == "auto" else [provider]
    for name in order:
        key_var = "OPENROUTER_API_KEY" if name == "openrouter" else "ANTHROPIC_API_KEY"
        if not os.getenv(key_var):
            if provider != "auto":
                log.warning("LLM_PROVIDER=%s but %s is not set. Running without an LLM.", provider, key_var)
            continue
        try:
            return _openrouter() if name == "openrouter" else _anthropic()
        except Exception as exc:
            log.warning("Could not start %s (%s). Trying the next option.", name, exc)
    return None


def llm_name() -> str:
    llm = get_llm()
    if llm is None:
        return "none (template answers)"
    if isinstance(llm, FallbackChat):
        return f"openrouter:{llm.model_names[0]}"
    return f"anthropic:{config.ANTHROPIC_MODEL}"


def call_llm(llm, system: str, user: str) -> str:
    from langchain_core.messages import HumanMessage, SystemMessage
    reply = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
    content = reply.content
    if isinstance(content, list):          # content blocks -> plain text
        content = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return content.strip()
