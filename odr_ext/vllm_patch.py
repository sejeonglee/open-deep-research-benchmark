# odr_ext/vllm_patch.py
"""
Patch for ODR to support vLLM models via OpenAI-compatible API.
This should be imported before using ODR with vLLM models.
"""
import os
import sys
from langchain.chat_models import init_chat_model as original_init_chat_model
from langchain_openai import ChatOpenAI


def vllm_aware_init_chat_model(*args, **kwargs):
    """Wrapper around init_chat_model that handles vLLM models."""
    
    # If model is provided in kwargs, check if it's a vLLM model
    model = kwargs.get('model')
    if model and isinstance(model, str) and model.lower().startswith('vllm:'):
        # Extract actual model name (remove vllm: prefix)
        actual_model = model[5:]
        
        base_url = os.getenv("VLLM_BASE_URL")
        if not base_url:
            raise ValueError("VLLM_BASE_URL environment variable must be set for vLLM models")
        
        api_key = kwargs.get('api_key') or os.getenv("VLLM_API_KEY", "EMPTY")
        max_tokens = kwargs.get('max_tokens', 2048)
        
        return ChatOpenAI(
            model=actual_model,
            openai_api_key=api_key,
            openai_api_base=base_url,
            max_tokens=max_tokens,
            temperature=float(os.getenv("ODR_TEMPERATURE", 0.2)),
            streaming=False,
        )
    
    # For non-vLLM models, use original function
    return original_init_chat_model(*args, **kwargs)


def apply_vllm_patch():
    """Apply the vLLM patch to LangChain's init_chat_model function."""
    import langchain.chat_models
    langchain.chat_models.init_chat_model = vllm_aware_init_chat_model
    
    # Also patch any modules that might have imported it
    for module_name, module in sys.modules.items():
        if hasattr(module, 'init_chat_model'):
            setattr(module, 'init_chat_model', vllm_aware_init_chat_model)