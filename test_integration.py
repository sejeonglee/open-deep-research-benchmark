#!/usr/bin/env python3
"""
Simple acceptance test for ODR-DRB integration.
Tests basic connectivity and functionality without running full benchmarks.
"""

import os
import sys
import json
import asyncio
from pathlib import Path
from typing import Dict, Any

# Add project paths
workspace_root = Path(__file__).parent
sys.path.insert(0, str(workspace_root / "odr_ext"))
sys.path.insert(0, str(workspace_root / "drb_ext"))

def test_environment_setup():
    """Test that required environment variables are set."""
    print("🔍 Testing environment setup...")
    
    required_vars = [
        "VLLM_BASE_URL",
        "JUDGE_BASE_URL", 
        "VLLM_MODEL",
        "JUDGE_MODEL"
    ]
    
    missing = []
    for var in required_vars:
        if not os.getenv(var):
            missing.append(var)
    
    if missing:
        print(f"❌ Missing environment variables: {missing}")
        return False
    
    print("✅ Environment variables configured")
    return True


def test_vllm_patch():
    """Test that vLLM patch can be imported and applied."""
    print("🔧 Testing vLLM patch...")
    
    try:
        from vllm_patch import apply_vllm_patch
        apply_vllm_patch()
        print("✅ vLLM patch applied successfully")
        return True
    except Exception as e:
        print(f"❌ vLLM patch failed: {e}")
        return False


def test_openai_compatible_client():
    """Test OpenAI-compatible client for judge."""
    print("🔬 Testing OpenAI-compatible judge client...")
    
    try:
        from judge_openai_compatible import OpenAICompatibleClient
        
        # Try to initialize client (won't call API)
        client = OpenAICompatibleClient()
        print("✅ OpenAI-compatible client initialized")
        return True
    except Exception as e:
        print(f"❌ Judge client failed: {e}")
        return False


async def test_odr_integration():
    """Test ODR integration (minimal test without full research)."""
    print("🧪 Testing ODR integration...")
    
    try:
        # Import ODR modules after patch
        sys.path.insert(0, str(workspace_root / "open_deep_research" / "src"))
        from open_deep_research.configuration import Configuration
        from open_deep_research.state import AgentState
        
        # Test configuration creation
        config = Configuration(
            research_model=f"vllm:{os.getenv('VLLM_MODEL', 'Qwen2.5-32B-Instruct')}",
            disable_clarification=True
        )
        
        print("✅ ODR configuration created successfully")
        return True
        
    except Exception as e:
        print(f"❌ ODR integration failed: {e}")
        return False


def test_drb_data_loading():
    """Test that DRB data can be loaded."""
    print("📊 Testing DRB data loading...")
    
    try:
        query_path = workspace_root / "deep_research_bench" / "data" / "prompt_data" / "query.jsonl"
        
        if not query_path.exists():
            print(f"❌ DRB query file not found: {query_path}")
            return False
        
        # Load first few queries
        queries = []
        with open(query_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if i >= 3:  # Just test first 3
                    break
                queries.append(json.loads(line.strip()))
        
        if len(queries) > 0:
            print(f"✅ Loaded {len(queries)} test queries from DRB")
            return True
        else:
            print("❌ No queries loaded from DRB")
            return False
            
    except Exception as e:
        print(f"❌ DRB data loading failed: {e}")
        return False


async def main():
    """Run all acceptance tests."""
    print("🧪 ODR-DRB Integration Acceptance Test")
    print("=" * 40)
    
    tests = [
        ("Environment Setup", test_environment_setup),
        ("vLLM Patch", test_vllm_patch),
        ("Judge Client", test_openai_compatible_client),
        ("ODR Integration", test_odr_integration),
        ("DRB Data Loading", test_drb_data_loading),
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        try:
            if asyncio.iscoroutinefunction(test_func):
                result = await test_func()
            else:
                result = test_func()
            results[test_name] = result
        except Exception as e:
            print(f"❌ {test_name} crashed: {e}")
            results[test_name] = False
        
        print()  # Add spacing between tests
    
    # Summary
    print("📋 Test Summary:")
    print("-" * 20)
    
    passed = 0
    total = len(tests)
    
    for test_name, result in results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} {test_name}")
        if result:
            passed += 1
    
    print(f"\nResult: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! Integration is ready.")
        print("\n🚀 Next steps:")
        print("1. Start your vLLM server with Qwen model")
        print("2. Start your judge model server") 
        print("3. Configure .env with correct URLs")
        print("4. Run: python scripts/run_odr_with_bench_queries.py --limit 1")
        return True
    else:
        print(f"\n❌ {total - passed} tests failed. Please fix issues before proceeding.")
        return False


if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)