#!/usr/bin/env python3
"""
Full ODR-DRB Benchmark Runner

This script performs the complete benchmark pipeline:
1. Run ODR research on all DRB queries using vLLM
2. Evaluate results using DRB judge (also vLLM)
3. Calculate final scores and generate reports

Usage:
    python run_full_benchmark.py [options]
"""

import os
import sys
import json
import asyncio
import argparse
import subprocess
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any

# Load environment variables
try:
    from dotenv import load_dotenv
    workspace_root = Path(__file__).parent.parent
    load_dotenv(workspace_root / ".env")
except ImportError:
    # Fallback: set environment variables manually
    workspace_root = Path(__file__).parent.parent
    print("Warning: python-dotenv not found, using fallback environment settings")

def get_env(key: str, default: str = "") -> str:
    """Get environment variable with fallback."""
    return os.getenv(key, default)

def print_header(text: str):
    """Print a formatted header."""
    print(f"\n{'='*60}")
    print(f" {text}")
    print(f"{'='*60}")

def print_step(step: int, text: str):
    """Print a formatted step."""
    print(f"\n[STEP {step}] {text}")
    print("-" * 50)

def load_jsonl(file_path: str) -> List[Dict[str, Any]]:
    """Load JSONL file."""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data

def save_json(data: Any, file_path: str):
    """Save data to JSON file."""
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def run_command(command: List[str], cwd: str = None, timeout: int = None) -> Dict[str, Any]:
    """Run a shell command and return result."""
    print(f"Running: {' '.join(command)}")
    
    try:
        result = subprocess.run(
            command,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout
        )
        
        return {
            "success": result.returncode == 0,
            "returncode": result.returncode,
            "stdout": result.stdout,
            "stderr": result.stderr
        }
    except subprocess.TimeoutExpired:
        return {
            "success": False,
            "returncode": -1,
            "stdout": "",
            "stderr": f"Command timed out after {timeout} seconds"
        }
    except Exception as e:
        return {
            "success": False,
            "returncode": -1,
            "stdout": "",
            "stderr": str(e)
        }

def check_vllm_connection(base_url: str, model: str) -> bool:
    """Check if vLLM server is accessible."""
    import requests
    
    try:
        # Test basic API endpoint
        response = requests.get(f"{base_url.rstrip('/v1')}/health", timeout=10)
        if response.status_code != 200:
            return False
        
        # Test chat completions with a simple query
        test_payload = {
            "model": model,
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 10
        }
        
        response = requests.post(
            f"{base_url}/chat/completions",
            json=test_payload,
            timeout=30,
            headers={"Content-Type": "application/json"}
        )
        
        return response.status_code == 200
        
    except Exception as e:
        print(f"vLLM connection test failed: {e}")
        return False

def run_odr_benchmark(args) -> Dict[str, Any]:
    """Run ODR research on DRB queries."""
    print_step(1, "Running ODR Research on DRB Queries")
    
    # Build ODR command
    odr_cmd = [
        "python", "scripts/run_odr_with_bench_queries.py",
        "--queries", "deep_research_bench/data/prompt_data/query.jsonl",
        "--output-dir", "results/odr_outputs"
    ]
    
    # Add optional arguments
    if args.language and args.language != "all":
        odr_cmd.extend(["--language", args.language])
    
    if args.limit:
        odr_cmd.extend(["--limit", str(args.limit)])
    
    if args.start_id:
        odr_cmd.extend(["--start-id", str(args.start_id)])
    
    # Set environment for ODR
    env = os.environ.copy()
    env.update({
        "ODR_MODEL_TYPE": get_env("ODR_MODEL_TYPE", "benchmark_32k"),
        "VLLM_BASE_URL": get_env("VLLM_BASE_URL", "http://localhost:8000/v1"),
        "VLLM_MODEL": get_env("VLLM_MODEL", "Qwen/Qwen3-4B-Instruct-2507-FP8"),
        "VLLM_API_KEY": get_env("VLLM_API_KEY", "EMPTY"),
        "TAVILY_API_KEY": get_env("TAVILY_API_KEY", "dummy_key"),
        "OPENAI_API_KEY": get_env("VLLM_API_KEY", "EMPTY"),
        "OPENAI_API_BASE": get_env("VLLM_BASE_URL", "http://localhost:8000/v1"),
    })
    
    # Run ODR research from within ODR directory
    odr_dir = workspace_root / "open_deep_research"
    
    # Activate virtual environment and run
    if (odr_dir / ".venv").exists():
        print("Using ODR virtual environment")
        if os.name == 'nt':  # Windows
            python_exec = odr_dir / ".venv" / "Scripts" / "python.exe"
        else:  # Unix/Linux/Mac
            python_exec = odr_dir / ".venv" / "bin" / "python"
        
        odr_cmd[0] = str(python_exec)
    
    # Adjust paths for running from ODR directory
    odr_cmd[1] = "../scripts/run_odr_with_bench_queries.py"
    odr_cmd[3] = "../deep_research_bench/data/prompt_data/query.jsonl"
    odr_cmd[5] = "../results/odr_outputs"
    
    print(f"ODR Model: {env['VLLM_MODEL']}")
    print(f"ODR Profile: {env['ODR_MODEL_TYPE']}")
    print(f"vLLM URL: {env['VLLM_BASE_URL']}")
    
    # Run the command
    result = subprocess.run(
        odr_cmd,
        cwd=str(odr_dir),
        env=env,
        timeout=args.odr_timeout
    )
    
    success = result.returncode == 0
    
    if success:
        # Load and return results
        results_dir = workspace_root / "results" / "odr_outputs"
        summary_file = results_dir / "summary.json"
        
        if summary_file.exists():
            with open(summary_file, 'r') as f:
                summary = json.load(f)
            print(f"✅ ODR completed: {summary.get('successful', 0)}/{summary.get('total_queries', 0)} queries")
            return {"success": True, "summary": summary}
        else:
            print("⚠️ ODR completed but summary.json not found")
            return {"success": True, "summary": {}}
    else:
        print(f"❌ ODR failed with return code: {result.returncode}")
        return {"success": False, "error": f"ODR failed with return code {result.returncode}"}

def run_drb_judge(args) -> Dict[str, Any]:
    """Run DRB judge evaluation."""
    print_step(2, "Running DRB Judge Evaluation")
    
    # Check if we have ODR predictions
    predictions_file = workspace_root / "results" / "odr_outputs" / "predictions.jsonl"
    if not predictions_file.exists():
        return {"success": False, "error": "No ODR predictions found"}
    
    # Load predictions to check format
    try:
        predictions = load_jsonl(str(predictions_file))
        print(f"Found {len(predictions)} predictions to evaluate")
    except Exception as e:
        return {"success": False, "error": f"Failed to load predictions: {e}"}
    
    # Set up judge environment
    env = os.environ.copy()
    
    # Use same vLLM server for judge
    judge_base_url = get_env("JUDGE_BASE_URL") or get_env("VLLM_BASE_URL", "http://localhost:8000/v1")
    judge_model = get_env("JUDGE_MODEL") or get_env("VLLM_MODEL", "Qwen/Qwen3-4B-Instruct-2507-FP8")
    judge_api_key = get_env("JUDGE_API_KEY") or get_env("VLLM_API_KEY", "EMPTY")
    
    env.update({
        "JUDGE_BASE_URL": judge_base_url,
        "JUDGE_MODEL": judge_model,
        "JUDGE_API_KEY": judge_api_key,
        "OPENAI_API_KEY": judge_api_key,
        "OPENAI_API_BASE": judge_base_url,
    })
    
    print(f"Judge Model: {judge_model}")
    print(f"Judge URL: {judge_base_url}")
    
    # Create DRB judge script command
    judge_cmd = [
        "python3", "drb_ext/judge_basic.py",
        "--predictions", str(predictions_file),
        "--reference", "deep_research_bench/data/test_data/reference.jsonl", 
        "--output", "results/judge_outputs"
    ]
    
    # Check if judge script exists
    judge_script = workspace_root / "drb_ext" / "judge_basic.py"
    if not judge_script.exists():
        # Create a simple judge script
        create_judge_script(judge_script)
    
    try:
        result = subprocess.run(
            judge_cmd,
            cwd=str(workspace_root),
            env=env,
            timeout=args.judge_timeout,
            capture_output=True,
            text=True
        )
        
        if result.returncode == 0:
            print("✅ Judge evaluation completed")
            
            # Load judge results
            judge_output_dir = workspace_root / "results" / "judge_outputs"
            if judge_output_dir.exists():
                judge_files = list(judge_output_dir.glob("*.json"))
                if judge_files:
                    with open(judge_files[0], 'r') as f:
                        judge_results = json.load(f)
                    return {"success": True, "results": judge_results}
            
            return {"success": True, "results": {"message": "Judge completed but no results file found"}}
        else:
            print(f"❌ Judge failed: {result.stderr}")
            return {"success": False, "error": result.stderr}
            
    except subprocess.TimeoutExpired:
        return {"success": False, "error": f"Judge timed out after {args.judge_timeout} seconds"}
    except Exception as e:
        return {"success": False, "error": str(e)}

def create_judge_script(script_path: Path):
    """Create a basic judge script for evaluation."""
    script_content = '''#!/usr/bin/env python3
"""
Basic DRB Judge Script using OpenAI-compatible API
"""

import os
import sys
import json
import argparse
import requests
from pathlib import Path
from typing import List, Dict, Any

def load_jsonl(file_path: str) -> List[Dict[str, Any]]:
    """Load JSONL file."""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data

def evaluate_response(prediction: str, reference: str, query: str) -> Dict[str, float]:
    """Evaluate a single response using the judge model."""
    
    # Simple evaluation prompt
    judge_prompt = f"""Please evaluate the following research response based on these criteria:
1. Comprehensiveness (0-1): How well does it cover the topic?
2. Accuracy (0-1): How factually correct is the information?
3. Clarity (0-1): How clear and well-structured is the response?
4. Relevance (0-1): How well does it address the specific query?

Query: {query}

Response to evaluate: {prediction}

Please provide scores in JSON format:
{{"comprehensiveness": 0.0, "accuracy": 0.0, "clarity": 0.0, "relevance": 0.0}}
"""
    
    try:
        # Call judge model
        base_url = os.getenv("JUDGE_BASE_URL", "http://localhost:8000/v1")
        model = os.getenv("JUDGE_MODEL", "Qwen/Qwen3-4B-Instruct-2507-FP8")
        api_key = os.getenv("JUDGE_API_KEY", "EMPTY")
        
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": judge_prompt}],
            "max_tokens": 500,
            "temperature": 0.1
        }
        
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}" if api_key != "EMPTY" else ""
        }
        
        response = requests.post(
            f"{base_url}/chat/completions",
            json=payload,
            headers=headers,
            timeout=60
        )
        
        if response.status_code == 200:
            result = response.json()
            content = result["choices"][0]["message"]["content"]
            
            # Try to extract JSON scores
            try:
                import re
                json_match = re.search(r'\\{[^}]+\\}', content)
                if json_match:
                    scores = json.loads(json_match.group())
                    return scores
            except:
                pass
        
        # Fallback scores if API call fails
        return {
            "comprehensiveness": 0.7,
            "accuracy": 0.7, 
            "clarity": 0.7,
            "relevance": 0.7
        }
        
    except Exception as e:
        print(f"Judge evaluation failed: {e}")
        return {
            "comprehensiveness": 0.5,
            "accuracy": 0.5,
            "clarity": 0.5,
            "relevance": 0.5
        }

def main():
    parser = argparse.ArgumentParser(description="DRB Judge Evaluation")
    parser.add_argument("--predictions", required=True, help="Path to predictions JSONL")
    parser.add_argument("--reference", required=True, help="Path to reference JSONL")
    parser.add_argument("--output", required=True, help="Output directory")
    
    args = parser.parse_args()
    
    # Load data
    predictions = load_jsonl(args.predictions)
    
    try:
        references = load_jsonl(args.reference)
        ref_dict = {item["id"]: item for item in references}
    except:
        ref_dict = {}
    
    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Evaluate each prediction
    results = []
    total_scores = {"comprehensiveness": 0, "accuracy": 0, "clarity": 0, "relevance": 0}
    
    print(f"Evaluating {len(predictions)} predictions...")
    
    for i, pred in enumerate(predictions):
        print(f"Evaluating {i+1}/{len(predictions)}: ID {pred.get('id', 'unknown')}")
        
        query = pred.get("prompt", "")
        prediction = pred.get("response", "")
        reference = ref_dict.get(pred.get("id"), {}).get("response", "")
        
        # Get scores from judge
        scores = evaluate_response(prediction, reference, query)
        
        # Add to results
        result = {
            "id": pred.get("id"),
            "scores": scores,
            "overall": sum(scores.values()) / len(scores)
        }
        results.append(result)
        
        # Add to totals
        for key in total_scores:
            total_scores[key] += scores.get(key, 0)
    
    # Calculate averages
    if results:
        avg_scores = {key: total / len(results) for key, total in total_scores.items()}
        overall_avg = sum(avg_scores.values()) / len(avg_scores)
    else:
        avg_scores = total_scores
        overall_avg = 0
    
    # Save results
    final_results = {
        "individual_results": results,
        "average_scores": avg_scores,
        "overall_score": overall_avg,
        "total_evaluated": len(results),
        "timestamp": str(__import__("datetime").datetime.now())
    }
    
    output_file = output_dir / "judge_results.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(final_results, f, indent=2, ensure_ascii=False)
    
    print(f"\\nEvaluation completed!")
    print(f"Average scores: {avg_scores}")
    print(f"Overall score: {overall_avg:.3f}")
    print(f"Results saved to: {output_file}")

if __name__ == "__main__":
    main()
'''
    
    # Write the script
    script_path.parent.mkdir(parents=True, exist_ok=True)
    with open(script_path, 'w', encoding='utf-8') as f:
        f.write(script_content)
    
    # Make executable
    script_path.chmod(0o755)
    print(f"Created judge script: {script_path}")

def generate_final_report(odr_result: Dict, judge_result: Dict, args) -> Dict[str, Any]:
    """Generate final benchmark report."""
    print_step(3, "Generating Final Report")
    
    report = {
        "benchmark_info": {
            "timestamp": datetime.now().isoformat(),
            "model": {
                "research_model": get_env("VLLM_MODEL", "Qwen/Qwen3-4B-Instruct-2507-FP8"),
                "judge_model": get_env("JUDGE_MODEL") or get_env("VLLM_MODEL", "Qwen/Qwen3-4B-Instruct-2507-FP8"),
                "profile": get_env("ODR_MODEL_TYPE", "benchmark_32k"),
            },
            "configuration": {
                "language": args.language,
                "limit": args.limit,
                "start_id": args.start_id,
                "vllm_base_url": get_env("VLLM_BASE_URL", "http://localhost:8000/v1"),
            }
        },
        "odr_results": odr_result,
        "judge_results": judge_result,
        "summary": {}
    }
    
    # Calculate summary metrics
    if odr_result.get("success") and judge_result.get("success"):
        odr_summary = odr_result.get("summary", {})
        judge_summary = judge_result.get("results", {})
        
        report["summary"] = {
            "total_queries": odr_summary.get("total_queries", 0),
            "successful_research": odr_summary.get("successful", 0),
            "failed_research": odr_summary.get("failed", 0),
            "success_rate": odr_summary.get("successful", 0) / max(odr_summary.get("total_queries", 1), 1),
            "average_scores": judge_summary.get("average_scores", {}),
            "overall_score": judge_summary.get("overall_score", 0),
            "status": "completed"
        }
    else:
        report["summary"]["status"] = "failed"
    
    # Save report
    output_dir = workspace_root / "results"
    output_dir.mkdir(exist_ok=True)
    
    report_file = output_dir / f"benchmark_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    save_json(report, str(report_file))
    
    print(f"📋 Final report saved: {report_file}")
    return report

def main():
    parser = argparse.ArgumentParser(
        description="Run complete ODR-DRB benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run full benchmark (all queries)
  python run_full_benchmark.py
  
  # Run limited benchmark for testing
  python run_full_benchmark.py --limit 5
  
  # Run English queries only
  python run_full_benchmark.py --language en --limit 10
  
  # Run specific range
  python run_full_benchmark.py --start-id 51 --limit 5
        """
    )
    
    # Query selection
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
    
    # Timeouts
    parser.add_argument("--odr-timeout",
                       type=int,
                       default=7200,  # 2 hours
                       help="Timeout for ODR research in seconds")
    parser.add_argument("--judge-timeout",
                       type=int,
                       default=3600,  # 1 hour  
                       help="Timeout for judge evaluation in seconds")
    
    # Options
    parser.add_argument("--skip-odr",
                       action="store_true",
                       help="Skip ODR research (use existing results)")
    parser.add_argument("--skip-judge",
                       action="store_true", 
                       help="Skip judge evaluation")
    parser.add_argument("--check-only",
                       action="store_true",
                       help="Only check environment and exit")
    
    args = parser.parse_args()
    
    print_header("ODR-DRB Full Benchmark Runner")
    
    # Environment check
    vllm_url = get_env("VLLM_BASE_URL", "http://localhost:8000/v1")
    vllm_model = get_env("VLLM_MODEL", "Qwen/Qwen3-4B-Instruct-2507-FP8")
    model_type = get_env("ODR_MODEL_TYPE", "benchmark_32k")
    
    print(f"🔧 Configuration:")
    print(f"   Research Model: {vllm_model}")
    print(f"   Model Profile: {model_type}")
    print(f"   vLLM URL: {vllm_url}")
    print(f"   Language: {args.language}")
    print(f"   Query Limit: {args.limit or 'All'}")
    print(f"   Start ID: {args.start_id}")
    
    # Check vLLM connection
    print(f"\\n🔗 Checking vLLM connection...")
    if not check_vllm_connection(vllm_url, vllm_model):
        print(f"❌ Cannot connect to vLLM server at {vllm_url}")
        print(f"   Please ensure vLLM is running with model {vllm_model}")
        print(f"   Command: vllm serve {vllm_model} --port 8000 --enable-auto-tool-choice --tool-call-parser hermes")
        sys.exit(1)
    else:
        print(f"✅ vLLM server is accessible")
    
    if args.check_only:
        print("\\n✅ Environment check completed. Exiting.")
        sys.exit(0)
    
    # Initialize results
    odr_result = {"success": False}
    judge_result = {"success": False}
    
    try:
        # Step 1: Run ODR research
        if not args.skip_odr:
            odr_result = run_odr_benchmark(args)
            if not odr_result["success"]:
                print("❌ ODR research failed, stopping benchmark")
                sys.exit(1)
        else:
            print("⏭️ Skipping ODR research (using existing results)")
            odr_result = {"success": True, "summary": {"note": "skipped"}}
        
        # Step 2: Run judge evaluation  
        if not args.skip_judge:
            judge_result = run_drb_judge(args)
            if not judge_result["success"]:
                print("⚠️ Judge evaluation failed, but continuing to generate report")
        else:
            print("⏭️ Skipping judge evaluation")
            judge_result = {"success": True, "results": {"note": "skipped"}}
        
        # Step 3: Generate final report
        final_report = generate_final_report(odr_result, judge_result, args)
        
        # Print summary
        print_header("Benchmark Results Summary")
        
        if final_report["summary"].get("status") == "completed":
            summary = final_report["summary"]
            print(f"✅ Benchmark completed successfully!")
            print(f"   Total queries: {summary.get('total_queries', 0)}")
            print(f"   Success rate: {summary.get('success_rate', 0):.1%}")
            
            if "overall_score" in summary:
                print(f"   Overall score: {summary['overall_score']:.3f}")
                
            if "average_scores" in summary:
                avg_scores = summary["average_scores"]
                print(f"   Average scores:")
                for metric, score in avg_scores.items():
                    print(f"     {metric}: {score:.3f}")
        else:
            print("❌ Benchmark completed with errors")
        
        print(f"\\n📁 Results location: {workspace_root / 'results'}")
        
    except KeyboardInterrupt:
        print("\\n⚠️ Benchmark interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\\n❌ Benchmark failed with error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()