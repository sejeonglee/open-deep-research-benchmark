#!/bin/bash
# setup_and_run.sh
# Complete setup and execution script for ODR-DRB integration with vLLM

set -e  # Exit on any error

echo "🚀 ODR-DRB Integration Setup and Execution"
echo "=========================================="

# Check if .env file exists
if [ ! -f ".env" ]; then
    echo "📝 Creating .env file from template..."
    cp .env.example .env
    echo "⚠️  Please edit .env file with your vLLM endpoint URLs and API keys"
    echo "   Required: VLLM_BASE_URL, JUDGE_BASE_URL, TAVILY_API_KEY, JINA_API_KEY"
    echo ""
    echo "💡 Example configuration:"
    echo "   VLLM_BASE_URL=http://localhost:8000/v1"
    echo "   JUDGE_BASE_URL=http://localhost:8001/v1"
    echo "   TAVILY_API_KEY=your_tavily_key"
    echo "   JINA_API_KEY=your_jina_key"
    echo ""
    read -p "Press Enter after configuring .env file..."
fi

# Load environment variables
source .env

# Check required environment variables
echo "🔍 Checking environment configuration..."

required_vars=("VLLM_BASE_URL" "JUDGE_BASE_URL" "TAVILY_API_KEY" "JINA_API_KEY")
missing_vars=()

for var in "${required_vars[@]}"; do
    if [ -z "${!var}" ]; then
        missing_vars+=("$var")
    fi
done

if [ ${#missing_vars[@]} -ne 0 ]; then
    echo "❌ Missing required environment variables:"
    printf '   %s\n' "${missing_vars[@]}"
    echo "   Please configure these in your .env file"
    exit 1
fi

echo "✅ Environment configuration looks good"

# Apply DRB OpenAI patch
echo "🔧 Applying OpenAI-compatible patch to Deep Research Bench..."
python drb_ext/apply_openai_patch.py apply

# Test vLLM connectivity
echo "🧪 Testing vLLM endpoint connectivity..."
python -c "
import requests
import os
try:
    response = requests.get('${VLLM_BASE_URL}/models', timeout=10)
    if response.status_code == 200:
        print('✅ vLLM endpoint is accessible')
    else:
        print(f'⚠️  vLLM endpoint returned status {response.status_code}')
except Exception as e:
    print(f'❌ Failed to connect to vLLM endpoint: {e}')
"

# Test judge endpoint connectivity
echo "🧪 Testing judge endpoint connectivity..."
python -c "
import requests
import os
try:
    response = requests.get('${JUDGE_BASE_URL}/models', timeout=10)
    if response.status_code == 200:
        print('✅ Judge endpoint is accessible')
    else:
        print(f'⚠️  Judge endpoint returned status {response.status_code}')
except Exception as e:
    print(f'❌ Failed to connect to judge endpoint: {e}')
"

echo ""
echo "🎯 Ready to run ODR-DRB integration!"
echo ""
echo "Available commands:"
echo ""
echo "1. 📊 Run research on sample queries:"
echo "   python scripts/run_odr_with_bench_queries.py --limit 3"
echo ""
echo "2. 📊 Run research on English queries only:"
echo "   python scripts/run_odr_with_bench_queries.py --language en --limit 5"
echo ""
echo "3. 📊 Run research on specific query range:"
echo "   python scripts/run_odr_with_bench_queries.py --start-id 10 --limit 5"
echo ""
echo "4. 📊 Run full benchmark (all queries - may take hours):"
echo "   python scripts/run_odr_with_bench_queries.py"
echo ""
echo "5. 🔬 Run DRB evaluation on results:"
echo "   cd deep_research_bench"
echo "   python deepresearch_bench_race.py odr_qwen_vllm --raw_data_dir ../results/odr_outputs --cleaned_data_dir ../results/odr_outputs"
echo ""
echo "6. 🔄 Restore original DRB code:"
echo "   python drb_ext/apply_openai_patch.py restore"
echo ""

# Ask user what they want to do
echo "What would you like to do?"
echo "1) Test with 3 sample queries"
echo "2) Run specific language/range"
echo "3) Run full benchmark"
echo "4) Exit"
echo ""

read -p "Enter your choice (1-4): " choice

case $choice in
    1)
        echo "🏃 Running test with 3 sample queries..."
        python scripts/run_odr_with_bench_queries.py --limit 3
        echo ""
        echo "✅ Test completed! Check results in: results/odr_outputs/"
        ;;
    2)
        echo ""
        read -p "Language (en/zh/all) [en]: " lang
        lang=${lang:-en}
        read -p "Number of queries [5]: " limit
        limit=${limit:-5}
        read -p "Start from query ID [1]: " start_id
        start_id=${start_id:-1}
        
        echo "🏃 Running research with: language=$lang, limit=$limit, start-id=$start_id"
        python scripts/run_odr_with_bench_queries.py --language "$lang" --limit "$limit" --start-id "$start_id"
        echo ""
        echo "✅ Research completed! Check results in: results/odr_outputs/"
        ;;
    3)
        echo "⚠️  This will run ALL queries and may take several hours."
        read -p "Are you sure? (y/N): " confirm
        if [[ $confirm =~ ^[Yy]$ ]]; then
            echo "🏃 Running full benchmark..."
            python scripts/run_odr_with_bench_queries.py
            echo ""
            echo "✅ Full benchmark completed! Check results in: results/odr_outputs/"
        else
            echo "Cancelled."
        fi
        ;;
    4)
        echo "👋 Goodbye!"
        exit 0
        ;;
    *)
        echo "❌ Invalid choice"
        exit 1
        ;;
esac

echo ""
echo "🎉 Integration completed successfully!"
echo ""
echo "📁 Results location: results/odr_outputs/"
echo "📄 Key files:"
echo "   - predictions.jsonl     (DRB-compatible format)"
echo "   - detailed_results.jsonl (Full ODR outputs)"
echo "   - summary.json          (Run statistics)"
echo ""
echo "🔬 To evaluate with DRB judge:"
echo "   cd deep_research_bench"
echo "   python deepresearch_bench_race.py odr_qwen_vllm --raw_data_dir ../results/odr_outputs --cleaned_data_dir ../results/odr_outputs"