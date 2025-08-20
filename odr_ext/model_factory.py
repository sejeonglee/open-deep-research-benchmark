# odr_ext/model_factory.py
import os
from langchain.chat_models import init_chat_model
from langchain_openai import ChatOpenAI
from langchain.schema.runnable import RunnableConfig


def init_vllm_aware_chat_model(
    configurable_fields=("model", "max_tokens", "api_key"),
):
    """Enhanced version of init_chat_model that supports vLLM models."""
    
    def _init_model(model: str, max_tokens: int = 2048, api_key: str = None, **kwargs):
        """Initialize model based on provider prefix."""
        model_lower = model.lower()
        
        if model_lower.startswith("vllm:"):
            # Extract model name after vllm: prefix
            model_name = model[5:]  # Remove "vllm:" prefix
            
            base_url = os.getenv("VLLM_BASE_URL")
            if not base_url:
                raise ValueError("VLLM_BASE_URL environment variable must be set for vLLM models")
            
            api_key = api_key or os.getenv("VLLM_API_KEY", "EMPTY")
            
            return ChatOpenAI(
                model=model_name,
                openai_api_key=api_key,
                openai_api_base=base_url,
                max_tokens=max_tokens,
                temperature=float(os.getenv("ODR_TEMPERATURE", 0.2)),
                streaming=False,
                **kwargs
            )
        else:
            # Use standard init_chat_model for other providers
            return init_chat_model(
                model=model,
                max_tokens=max_tokens,
                api_key=api_key,
                **kwargs
            )
    
    # Return a configurable runnable that can be parameterized
    from langchain_core.runnables import RunnableLambda
    from langchain_core.runnables.utils import create_model
    
    # Create a configurable model that delegates to our custom factory
    configurable_model = create_model(
        fields=configurable_fields,
        model=_init_model
    )
    
    return configurable_model