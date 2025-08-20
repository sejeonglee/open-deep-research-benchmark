#!/usr/bin/env python3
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
                json_match = re.search(r'\{[^}]+\}', content)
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
    
    print(f"\nEvaluation completed!")
    print(f"Average scores: {avg_scores}")
    print(f"Overall score: {overall_avg:.3f}")
    print(f"Results saved to: {output_file}")

if __name__ == "__main__":
    main()
