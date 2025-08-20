# Goal

Wire **Open Deep Research (ODR)** to run on queries from **Deep Research Bench (DRB)**, using a **vLLM‑hosted Qwen3** model via *OpenAI‑compatible* API, and evaluate with DRB’s **LLM Judge** also through an OpenAI‑compatible endpoint (replacing Gemini).

**Repos**

* ODR: [https://github.com/langchain-ai/open\_deep\_research](https://github.com/langchain-ai/open_deep_research)
* DRB: [https://github.com/Ayanami0730/deep\_research\_bench](https://github.com/Ayanami0730/deep_research_bench)

## High‑Level Deliverables

1. **ODR ↔ vLLM (Qwen3) integration** using OpenAI‑compatible API (base URL provided externally).
2. **Runner script** that:

   * Loads input queries from DRB (jsonl/csv/tsv supported)
   * Executes ODR once per query
   * Saves raw artifacts + a consolidated `predictions.jsonl` in DRB‑compatible schema
3. **Judge adapter** in DRB to use **OpenAI‑compatible** API instead of Gemini.
4. **Config & docs** to run end‑to‑end (one command per stage), plus a small acceptance test.

---

# Assumptions

* vLLM exposes **OpenAI‑compatible** `/v1/chat/completions` at `${VLLM_BASE_URL}`.
* Qwen3 (or Qwen2.5) Instruct model name is provided via `${VLLM_MODEL}` (e.g., `Qwen2.5-32B-Instruct` or `qwen2.5-32b-instruct` depending on your server).
* API keys may be optional for local vLLM; if required, they’re provided via env var.
* ODR can be invoked either as a Python API or via a CLI; we provide both paths with a safe fallback to subprocess.

---

# Environment Variables

Create a `.env` or export in your shell before running.

```bash
# --- Research model (vLLM) ---
export VLLM_BASE_URL="http://<host>:<port>/v1"
export VLLM_API_KEY="EMPTY"            # or real key if your gateway enforces it
export VLLM_MODEL="Qwen2.5-32B-Instruct"  # change to your served model

# --- Judge model (OpenAI‑compatible as well) ---
export JUDGE_BASE_URL="http://<judge-host>:<port>/v1"
export JUDGE_API_KEY="EMPTY"            # or real key
export JUDGE_MODEL="Qwen2.5-14B-Instruct" # or any judge model you serve

# Optional tuning
export ODR_TEMPERATURE=0.2
export ODR_MAX_TOKENS=2048
export ODR_TOP_P=1.0
```

> If you prefer .env: commit an example file as `.env.example` and load with `python-dotenv` in scripts below.

---

# Repo Layout (proposed local workspace)

```
workspace/
  open_deep_research/            # ODR (git clone)
  deep_research_bench/           # DRB (git clone)
  scripts/
    run_odr_with_bench_queries.py
  odr_ext/
    qwen_vllm_langchain.py       # Option A: LangChain wrapper (preferred)
    qwen_vllm_openai.py          # Option B: direct OpenAI client
  drb_ext/
    judge_openai_compatible.py   # DRB judge adapter (OpenAI‑compatible)
  configs/
    odr_qwen_vllm.yaml           # ODR model+runtime config
    drb_judge_openai.yaml        # DRB judge config
```

---

# 1) ODR ⇄ vLLM (Qwen) Integration

ODR already uses LangChain in several components; the simplest path is to plug a **`ChatOpenAI`** with custom `openai_api_base` and `openai_api_key` that point to your vLLM gateway.

## Option A (recommended): LangChain `ChatOpenAI`

Create `odr_ext/qwen_vllm_langchain.py`:

```python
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

    # Defaults / overrides
    temperature = temperature if temperature is not None else float(os.getenv("ODR_TEMPERATURE", 0.2))
    max_tokens = max_tokens if max_tokens is not None else int(os.getenv("ODR_MAX_TOKENS", 2048))

    llm = ChatOpenAI(
        model=model,
        openai_api_key=api_key,
        openai_api_base=base_url,
        temperature=temperature,
        max_tokens=max_tokens,
        streaming=False,  # set True if ODR supports streaming tokens cleanly
    )
    return llm
```

**Wire‑in to ODR:**

* Identify the ODR factory where the main research LLM is created (e.g., `models.py`, `llm_factory.py`, or a config loader under `open_deep_research/`)
* Add a new provider key, e.g., `provider: qwen_vllm`, that calls `make_qwen_vllm_llm()`
* Expose it in a YAML config `configs/odr_qwen_vllm.yaml`:
