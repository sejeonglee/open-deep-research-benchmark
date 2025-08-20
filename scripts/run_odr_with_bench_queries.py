#!/usr/bin/env python3
"""
Runner script for Open Deep Research (ODR) with Deep Research Bench (DRB) queries.

This script:
1. Loads input queries from DRB
2. Executes ODR once per query using vLLM-hosted Qwen3 model
3. Saves raw artifacts + consolidated predictions.jsonl in DRB-compatible schema
"""

import os
import sys
import json
import asyncio
import argparse
from pathlib import Path
from typing import List, Dict, Any
from datetime import datetime

# Load environment variables
try:
    from dotenv import load_dotenv
    workspace_root = Path(__file__).parent.parent
    load_dotenv(workspace_root / ".env")
except ImportError:
    # Fallback: set environment variables manually
    workspace_root = Path(__file__).parent.parent
    os.environ.setdefault("VLLM_BASE_URL", "http://localhost:8000/v1")
    os.environ.setdefault("VLLM_API_KEY", "EMPTY")
    # Default to test model, but can be overridden for production
    os.environ.setdefault("VLLM_MODEL", "Qwen/Qwen3-4B-Instruct-2507-FP8")  # Test model: 32K context
    # Production model: "Qwen2.5-32B-Instruct" with 256K context
    os.environ.setdefault("ODR_TEMPERATURE", "0.2")
    os.environ.setdefault("ODR_MAX_TOKENS", "4096")
    os.environ.setdefault("ODR_MODEL_TYPE", "benchmark_32k")  # test_32k, prod_256k, benchmark_32k, auto
    os.environ.setdefault("OPENAI_API_KEY", "EMPTY")
    os.environ.setdefault("OPENAI_API_BASE", "http://localhost:8000/v1")
    # Set a dummy Tavily API key - the search may fail but research will continue
    os.environ.setdefault("TAVILY_API_KEY", "dummy_key_for_testing")

# Add project roots to path
sys.path.insert(0, str(workspace_root / "open_deep_research" / "src"))
sys.path.insert(0, str(workspace_root / "odr_ext"))

# When running from ODR directory, use absolute paths
if Path.cwd().name == "open_deep_research":
    sys.path.insert(0, str(Path.cwd() / "src"))
    sys.path.insert(0, str(Path.cwd().parent / "odr_ext"))

# Import ODR modules and apply direct patch
from open_deep_research.configuration import Configuration
from open_deep_research.state import AgentState
from open_deep_research.utils import get_model_token_limit

# Direct patch for vLLM support
import os
from langchain_openai import ChatOpenAI

def create_vllm_model(model_string: str, **kwargs):
    """Create vLLM model directly with appropriate token limits."""
    if model_string.startswith('vllm:'):
        actual_model = model_string[5:]  # Remove 'vllm:' prefix
        
        base_url = os.getenv("VLLM_BASE_URL")
        if not base_url:
            raise ValueError("VLLM_BASE_URL environment variable must be set")
        
        # Get appropriate max_tokens based on model
        model_token_limit = get_model_token_limit(model_string)
        if model_token_limit:
            # Use conservative default (about 25% of context)
            default_max_tokens = min(model_token_limit // 4, 8192)
        else:
            default_max_tokens = 2048
        
        return ChatOpenAI(
            model=actual_model,
            openai_api_key=os.getenv("VLLM_API_KEY", "EMPTY"),
            openai_api_base=base_url,
            max_tokens=kwargs.get('max_tokens', default_max_tokens),
            temperature=float(os.getenv("ODR_TEMPERATURE", 0.2)),
            streaming=False,
            # tool_choice removed since vLLM now supports tool calling
        )
    else:
        # Fallback to standard model
        from langchain.chat_models import init_chat_model
        return init_chat_model(model_string, **kwargs)

# Import deep_researcher after patch
from open_deep_research.deep_researcher import deep_researcher


def load_jsonl(file_path: str) -> List[Dict[str, Any]]:
    """Load JSONL file."""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def save_jsonl(data: List[Dict[str, Any]], file_path: str):
    """Save data to JSONL file."""
    with open(file_path, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')


async def run_odr_research(query: str, query_id: int, model: str) -> Dict[str, Any]:
    """Run ODR research for a single query."""
    print(f"[{datetime.now()}] Starting research for query {query_id}: {query[:100]}...")
    
    # Handle vLLM model - use actual model name from .env
    if model.startswith('vllm:'):
        actual_model_name = os.getenv('VLLM_MODEL', 'Qwen/Qwen3-4B-Instruct-2507-FP8')
        actual_model = f"openai:{actual_model_name}"  # Use the actual model name from vLLM
    else:
        actual_model = model
    
    # Get token limit for the current model
    model_token_limit = get_model_token_limit(actual_model)
    
    # Check for explicit model type override (for testing vs production)
    model_type = os.getenv("ODR_MODEL_TYPE", "auto")  # auto, test_32k, prod_256k, benchmark_32k
    
    if model_type == "test_32k":
        # Temporary settings for 32K test model (optimized for longer responses)
        research_max_tokens = 3072  # Increased for longer research responses
        summarization_max_tokens = 512  # Keep summarization conservative
        compression_max_tokens = 1024
        final_report_max_tokens = 4096  # Much larger for benchmark reports
        max_content_length = 12000  # Moderate increase
        print(f"[CONFIG] Using TEST_32K profile - optimized for benchmark reports")
    elif model_type == "benchmark_32k":
        # Benchmark-optimized settings for 32K model (no search, focus on long generation)
        research_max_tokens = 4096  # Large for comprehensive reports
        summarization_max_tokens = 256  # Minimal summarization
        compression_max_tokens = 512  # Minimal compression
        final_report_max_tokens = 6144  # Very large for benchmark reports
        max_content_length = 5000  # Small content to avoid timeouts
        print(f"[CONFIG] Using BENCHMARK_32K profile - no search, long generation")
    elif model_type == "prod_256k":
        # Production settings for 256K model (generous)
        research_max_tokens = 8192
        summarization_max_tokens = 4096
        compression_max_tokens = 4096
        final_report_max_tokens = 8192
        max_content_length = 150000
        print(f"[CONFIG] Using PROD_256K profile - generous limits")
    elif model_token_limit:
        # Auto-detect based on model token limit
        if model_token_limit >= 200000:
            # Large context model (200K+) - use generous limits
            research_max_tokens = 8192
            summarization_max_tokens = 4096
            compression_max_tokens = 4096
            final_report_max_tokens = 8192
            max_content_length = 100000
        elif model_token_limit >= 32000:
            # Medium context model (32K+) - use moderate limits
            research_max_tokens = 2048
            summarization_max_tokens = 1024
            compression_max_tokens = 1024
            final_report_max_tokens = 2048
            max_content_length = 15000
        else:
            # Small context model - use conservative limits
            research_max_tokens = 1024
            summarization_max_tokens = 512
            compression_max_tokens = 512
            final_report_max_tokens = 1024
            max_content_length = 8000
        print(f"[CONFIG] Auto-detected limits for {model_token_limit} token model")
    else:
        # Default conservative settings if model not found
        research_max_tokens = 1024
        summarization_max_tokens = 512
        compression_max_tokens = 512
        final_report_max_tokens = 1024
        max_content_length = 8000
        print(f"[CONFIG] Using default conservative limits")

    # Create configuration with search API disabled for now due to missing Tavily key
    config = Configuration(
        research_model=actual_model,
        summarization_model=actual_model,
        compression_model=actual_model,
        final_report_model=actual_model,
        research_model_max_tokens=research_max_tokens,
        summarization_model_max_tokens=summarization_max_tokens,
        compression_model_max_tokens=compression_max_tokens,
        final_report_model_max_tokens=final_report_max_tokens,
        max_content_length=max_content_length,
        max_structured_output_retries=3,
        allow_clarification=False,  # Don't ask clarifying questions for benchmarks
        search_api="none",  # Disable search for benchmark - use model knowledge only
        max_researcher_iterations=1,  # Single iteration for benchmark speed
        max_react_tool_calls=1,  # Minimal tool calls
        max_concurrent_research_units=1,  # Single threaded for stability
    )
    
    # Create initial state
    state = AgentState(
        messages=[
            {"role": "user", "content": query}
        ]
    )
    
    try:
        print(f"Using model: {actual_model}")
        print(f"Model token limit: {model_token_limit}")
        print(f"Research max tokens: {research_max_tokens}")
        print(f"Max content length: {max_content_length}")
        print(f"OpenAI API Base: {os.getenv('OPENAI_API_BASE')}")
        print(f"OpenAI API Key: {os.getenv('OPENAI_API_KEY')}")
        
        # Run the deep researcher graph
        result = await deep_researcher.ainvoke(
            state,
            config={"configurable": config.model_dump()}
        )
        
        # Extract the final report from messages
        final_report = ""
        if result.get("messages"):
            for msg in reversed(result["messages"]):
                # Handle both dict and LangChain message objects
                if hasattr(msg, 'type') and hasattr(msg, 'content'):
                    # LangChain message object
                    if msg.type == "ai" and len(str(msg.content)) > 500:
                        final_report = str(msg.content)
                        break
                elif isinstance(msg, dict):
                    # Dictionary message
                    if msg.get("role") == "assistant" and "content" in msg:
                        content = msg["content"]
                        if isinstance(content, str) and len(content) > 500:
                            final_report = content
                            break
        
        if not final_report:
            # Fallback: concatenate all assistant messages
            assistant_messages = []
            for msg in result.get("messages", []):
                if hasattr(msg, 'type') and hasattr(msg, 'content'):
                    # LangChain message object
                    if msg.type == "ai":
                        assistant_messages.append(str(msg.content))
                elif isinstance(msg, dict):
                    # Dictionary message
                    if msg.get("role") == "assistant" and isinstance(msg.get("content"), str):
                        assistant_messages.append(msg["content"])
            final_report = "\n\n".join(assistant_messages)
        
        print(f"[{datetime.now()}] Completed research for query {query_id}")
        
        return {
            "id": query_id,
            "query": query,
            "response": final_report,
            "status": "success",
            "metadata": {
                "model": actual_model,  # Use actual model name, not input argument
                "timestamp": datetime.now().isoformat(),
                "message_count": len(result.get("messages", [])),
            }
        }
        
    except Exception as e:
        print(f"[{datetime.now()}] Error processing query {query_id}: {str(e)}")
        return {
            "id": query_id,
            "query": query,
            "response": f"Error: {str(e)}",
            "status": "error",
            "metadata": {
                "model": actual_model,  # Use actual model name, not input argument
                "timestamp": datetime.now().isoformat(),
                "error": str(e),
            }
        }


async def main():
    parser = argparse.ArgumentParser(description="Run ODR with DRB queries")
    parser.add_argument("--queries", 
                       default="../deep_research_bench/data/prompt_data/query.jsonl",
                       help="Path to DRB queries JSONL file")
    parser.add_argument("--output-dir", 
                       default="../results/odr_outputs",
                       help="Output directory for results")
    parser.add_argument("--model", 
                       default="vllm:Qwen2.5-32B-Instruct",
                       help="Model string for ODR (use vllm: prefix)")
    parser.add_argument("--language", 
                       choices=["en", "zh", "all"],
                       default="all",
                       help="Language filter for queries")
    parser.add_argument("--limit", 
                       type=int,
                       help="Limit number of queries to process")
    parser.add_argument("--start-id", 
                       type=int,
                       default=1,
                       help="Start from this query ID")
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load queries
    print(f"Loading queries from {args.queries}")
    queries = load_jsonl(args.queries)
    
    # Filter by language if specified
    if args.language != "all":
        queries = [q for q in queries if q.get("language") == args.language]
    
    # Filter by start ID
    queries = [q for q in queries if q.get("id", 0) >= args.start_id]
    
    # Limit number of queries
    if args.limit:
        queries = queries[:args.limit]
    
    print(f"Processing {len(queries)} queries with model {args.model}")
    
    # Process queries
    results = []
    for query_data in queries:
        query_id = query_data.get("id")
        query_text = query_data.get("prompt", "")
        
        result = await run_odr_research(query_text, query_id, args.model)
        results.append(result)
        
        # Save intermediate results
        save_jsonl(results, output_dir / "raw_results.jsonl")
    
    # Create DRB-compatible predictions format
    predictions = []
    for result in results:
        if result["status"] == "success":
            predictions.append({
                "id": result["id"],
                "prompt": result["query"],
                "response": result["response"],
            })
    
    # Save final outputs
    save_jsonl(predictions, output_dir / "predictions.jsonl")
    save_jsonl(results, output_dir / "detailed_results.jsonl")
    
    # Save summary
    summary = {
        "total_queries": len(queries),
        "successful": len([r for r in results if r["status"] == "success"]),
        "failed": len([r for r in results if r["status"] == "error"]),
        "model": args.model,
        "timestamp": datetime.now().isoformat(),
        "output_files": {
            "predictions": "predictions.jsonl",
            "detailed_results": "detailed_results.jsonl",
            "raw_results": "raw_results.jsonl",
        }
    }
    
    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nCompleted processing {len(queries)} queries")
    print(f"Results saved to: {output_dir}")
    print(f"Success rate: {summary['successful']}/{summary['total_queries']}")


if __name__ == "__main__":
    asyncio.run(main())