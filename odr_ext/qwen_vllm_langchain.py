# odr_ext/qwen_vllm_langchain.py
import os
from langchain_openai import ChatOpenAI


def make_qwen_vllm_llm(
    temperature: float | None = None,
    max_tokens: int | None = None,
    model: str | None = None,
):
    """Return a LangChain ChatOpenAI wired to a vLLM OpenAI‑compatible endpoint."""
    base_url = os.getenv("VLLM_BASE_URL")
    api_key = os.getenv("VLLM_API_KEY", "EMPTY")
    model = model or os.getenv("VLLM_MODEL", "Qwen2.5-32B-Instruct")

    if not base_url:
        raise ValueError("VLLM_BASE_URL environment variable must be set")

    # Defaults / overrides
    temperature = temperature if temperature is not None else float(os.getenv("ODR_TEMPERATURE", 0.2))
    max_tokens = max_tokens if max_tokens is not None else int(os.getenv("ODR_MAX_TOKENS", 2048))

    llm = ChatOpenAI(
        model=model,
        openai_api_key=api_key,
        openai_api_base=base_url,
        temperature=temperature,
        max_tokens=max_tokens,
        streaming=False,
    )
    return llm


def get_vllm_api_key(model: str) -> str:
    """Get API key for vLLM models. Returns VLLM_API_KEY or 'EMPTY' as fallback."""
    return os.getenv("VLLM_API_KEY", "EMPTY")