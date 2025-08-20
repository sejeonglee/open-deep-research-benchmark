# drb_ext/judge_openai_compatible.py
"""
OpenAI-compatible API adapter for Deep Research Bench judge evaluation.
Replaces Gemini API with vLLM-hosted models via OpenAI-compatible endpoint.
"""

import os
from typing import Optional, Dict, Any
import requests
import logging
from openai import OpenAI

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

class OpenAICompatibleClient:
    """OpenAI-compatible client for DRB judge evaluation."""
    
    def __init__(self, api_key: str = None, model: str = None, base_url: str = None):
        self.api_key = api_key or os.getenv("JUDGE_API_KEY", "EMPTY")
        self.model = model or os.getenv("JUDGE_MODEL", "Qwen2.5-14B-Instruct")
        self.base_url = base_url or os.getenv("JUDGE_BASE_URL")
        
        if not self.base_url:
            raise ValueError("JUDGE_BASE_URL environment variable must be set")
        
        # Initialize OpenAI client with custom base URL
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=600.0,  # 10 minutes timeout
        )
        
    def generate(self, user_prompt: str, system_prompt: str = "", model: Optional[str] = None) -> str:
        """
        Generate text response using OpenAI-compatible API.
        Maintains compatibility with existing DRB AIClient interface.
        """
        model_to_use = model or self.model
        
        # Build messages array
        messages = []
        
        # Add system prompt if provided
        if system_prompt:
            messages.append({
                "role": "system",
                "content": system_prompt
            })
        
        # Add user prompt
        messages.append({
            "role": "user",
            "content": user_prompt
        })
        
        try:
            response = self.client.chat.completions.create(
                model=model_to_use,
                messages=messages,
                temperature=0.1,  # Low temperature for consistent judging
                max_tokens=4096,
                timeout=600.0,
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            logger.error(f"Failed to generate content with {model_to_use}: {str(e)}")
            raise Exception(f"Failed to generate content: {str(e)}")


class WebScrapingJinaTool:
    """Keep existing Jina web scraping functionality."""
    
    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.environ.get("JINA_API_KEY")
        if not self.api_key:
            raise ValueError("Jina API key not provided! Please set JINA_API_KEY environment variable.")

    def __call__(self, url: str) -> Dict[str, Any]:
        try:
            jina_url = f'https://r.jina.ai/{url}'
            headers = {
                "Accept": "application/json",
                'Authorization': self.api_key,
                'X-Timeout': "60000",
                "X-With-Generated-Alt": "true",
            }
            response = requests.get(jina_url, headers=headers)

            if response.status_code != 200:
                raise Exception(f"Jina AI Reader Failed for {url}: {response.status_code}")

            response_dict = response.json()

            return {
                'url': response_dict['data']['url'],
                'title': response_dict['data']['title'],
                'description': response_dict['data']['description'],
                'content': response_dict['data']['content'],
                'publish_time': response_dict['data'].get('publishedTime', 'unknown')
            }

        except Exception as e:
            logger.error(str(e))
            return {
                'url': url,
                'content': '',
                'error': str(e)
            }


# Global instances for compatibility
jina_tool = WebScrapingJinaTool()


def scrape_url(url: str) -> Dict[str, Any]:
    """Scrape URL using Jina tool."""
    return jina_tool(url)


def call_model(user_prompt: str, system_prompt: str = "") -> str:
    """Call judge model with OpenAI-compatible API."""
    client = OpenAICompatibleClient()
    return client.generate(user_prompt, system_prompt)


# Legacy compatibility - alias for AIClient
AIClient = OpenAICompatibleClient


if __name__ == "__main__":
    # Test the OpenAI-compatible client
    try:
        client = OpenAICompatibleClient()
        response = client.generate("Hello, test the connection", "You are a helpful assistant.")
        print(f"Test successful: {response[:100]}...")
    except Exception as e:
        print(f"Test failed: {e}")