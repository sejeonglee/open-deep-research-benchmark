# ODR-DRB Integration: Open Deep Research with Deep Research Bench

이 프로젝트는 **Open Deep Research (ODR)**와 **Deep Research Bench (DRB)**를 통합하여, vLLM으로 호스팅된 Qwen 모델을 사용해 연구 벤치마크를 실행할 수 있도록 합니다.

## 🏗️ 아키텍처

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   DRB Queries   │───▶│   ODR Engine    │───▶│   vLLM Server   │
│  (benchmark)    │    │ (research)      │    │ (Qwen models)   │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│ predictions.jsonl│    │  Research       │    │ OpenAI-compatible│
│  (DRB format)   │    │  Reports        │    │    API          │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

## 📁 프로젝트 구조

```
odr-benchmark/
├── open_deep_research/          # ODR 원본 코드 (git submodule)
├── deep_research_bench/         # DRB 원본 코드 (git submodule)
├── scripts/
│   └── run_odr_with_bench_queries.py  # 메인 실행 스크립트
├── odr_ext/                     # ODR 확장 모듈
│   ├── qwen_vllm_langchain.py
│   └── vllm_patch.py
├── drb_ext/                     # DRB 확장 모듈
│   └── judge_openai_compatible.py
├── configs/                     # 설정 파일들
│   └── drb_judge_openai.yaml   # DRB judge 설정 (환경변수 참조)
├── results/                     # 결과 파일들
│   └── odr_outputs/
├── .env                         # 환경 변수 설정
└── README.md
```

## 🚀 빠른 시작

### 1. 환경 설정

```bash
# 프로젝트 클론
git clone <repository-url>
cd odr-benchmark

# Python 가상환경 설정 (ODR 디렉토리에서)
cd open_deep_research
uv sync  # 또는 pip install -e .
```

### 2. 환경 변수 설정

**모든 설정은 `.env` 파일로 통일되었습니다.** (YAML 설정 파일은 사용하지 않음)

`.env.example`을 복사해서 수정하거나 직접 `.env` 파일을 생성:

```bash
# .env.example을 복사 (권장)
cp .env.example .env
# 그 후 .env 파일을 수정
```

주요 설정 내용:

```bash
# === vLLM 서버 설정 ===
VLLM_BASE_URL=http://localhost:8000/v1
VLLM_API_KEY=EMPTY
VLLM_MODEL=Qwen/Qwen3-4B-Instruct-2507-FP8

# === 모델 프로필 설정 ===
ODR_MODEL_TYPE=benchmark_32k  # benchmark_32k, test_32k, prod_256k, auto

# === 생성 파라미터 ===
ODR_TEMPERATURE=0.2
ODR_MAX_TOKENS=4096

# === Tavily 검색 API (선택사항) ===
TAVILY_API_KEY=your_tavily_api_key_here

# === OpenAI API 오버라이드 ===
OPENAI_API_KEY=EMPTY
OPENAI_API_BASE=http://localhost:8000/v1
```

### 3. vLLM 서버 시작

```bash
# vLLM 서버 시작 (tool calling 지원)
vllm serve Qwen/Qwen3-4B-Instruct-2507-FP8 \
    --port 8000 \
    --enable-auto-tool-choice \
    --tool-call-parser hermes
```

### 4. 벤치마크 실행

```bash
# ODR 가상환경에서 실행
cd open_deep_research
source .venv/bin/activate

# 단일 쿼리 테스트
python ../scripts/run_odr_with_bench_queries.py --limit 1 --start-id 1

# 전체 벤치마크 실행
python ../scripts/run_odr_with_bench_queries.py --limit 10
```

## ⚙️ 설정 옵션

### 모델 프로필

환경 변수 `ODR_MODEL_TYPE`로 설정:

| 프로필 | 용도 | Context | 토큰 제한 | 특징 |
|--------|------|---------|-----------|------|
| `benchmark_32k` | 벤치마크 (기본값) | 32K | 보수적 | 검색 비활성화, 긴 보고서 생성 |
| `test_32k` | 테스트 | 32K | 매우 보수적 | 검색 활성화, 안전한 토큰 사용 |
| `prod_256k` | 프로덕션 | 256K | 관대함 | 검색 활성화, 최대 성능 |
| `auto` | 자동 감지 | 자동 | 모델별 최적화 | 모델 토큰 한계 기반 설정 |

### 세부 토큰 제한

#### benchmark_32k (권장)
```python
research_max_tokens = 4096      # 연구 단계
final_report_max_tokens = 6144  # 최종 보고서
max_content_length = 5000       # 검색 콘텐츠 (비활성화됨)
search_api = "none"             # 검색 비활성화
```

#### prod_256k (향후 사용)
```python
research_max_tokens = 8192      # 연구 단계
final_report_max_tokens = 8192  # 최종 보고서
max_content_length = 150000     # 검색 콘텐츠
search_api = "tavily"           # 검색 활성화
```

## 📊 실행 예시

### 기본 실행
```bash
# 32K 모델로 벤치마크 모드 실행
ODR_MODEL_TYPE=benchmark_32k python ../scripts/run_odr_with_bench_queries.py --limit 5

# 출력 예시:
# [CONFIG] Using BENCHMARK_32K profile - no search, long generation
# Using model: openai:Qwen/Qwen3-4B-Instruct-2507-FP8
# Model token limit: 32768
# Research max tokens: 4096
# Processing 5 queries with model vllm:Qwen2.5-32B-Instruct
# Success rate: 5/5
```

### 언어별 필터링
```bash
# 영어 쿼리만 실행
python ../scripts/run_odr_with_bench_queries.py --language en --limit 3

# 중국어 쿼리만 실행  
python ../scripts/run_odr_with_bench_queries.py --language zh --limit 3
```

### 특정 쿼리 ID부터 시작
```bash
# ID 51번부터 10개 실행
python ../scripts/run_odr_with_bench_queries.py --start-id 51 --limit 10
```

## 📁 결과 파일

실행 후 `results/odr_outputs/` 디렉토리에 생성:

```
results/odr_outputs/
├── predictions.jsonl      # DRB 호환 형식의 예측 결과
├── detailed_results.jsonl # 상세 결과 (메타데이터 포함)
├── raw_results.jsonl      # 원시 결과 (실시간 저장)
└── summary.json          # 실행 요약 통계
```

### predictions.jsonl 형식
```json
{
  "id": 1,
  "prompt": "query text...",
  "response": "generated research report..."
}
```

### summary.json 형식
```json
{
  "total_queries": 5,
  "successful": 5,
  "failed": 0,
  "model": "openai:Qwen/Qwen3-4B-Instruct-2507-FP8",
  "timestamp": "2025-08-20T10:01:19.128925"
}
```

## 🔧 모델 전환

### 32K → 256K 모델 전환

1. **vLLM 서버 교체**:
```bash
# 기존 32K 모델 중지
# 새로운 256K 모델 시작
vllm serve Qwen2.5-32B-Instruct \
    --port 8000 \
    --enable-auto-tool-choice \
    --tool-call-parser hermes \
    --max-model-len 262144
```

2. **환경 변수 업데이트**:
```bash
export VLLM_MODEL=Qwen2.5-32B-Instruct
export ODR_MODEL_TYPE=prod_256k
```

3. **실행**:
```bash
python ../scripts/run_odr_with_bench_queries.py --limit 10
```

## 🐛 문제 해결

### 일반적인 오류

#### 1. Context Length Exceeded
```
Error: maximum context length is 32768 tokens. However, you requested 38267 tokens
```
**해결책**: 더 보수적인 프로필 사용
```bash
export ODR_MODEL_TYPE=benchmark_32k  # 또는 test_32k
```

#### 2. Tool Choice 오류
```
Error: "auto" tool choice requires --enable-auto-tool-choice
```
**해결책**: vLLM 서버 시작 시 올바른 플래그 사용
```bash
vllm serve MODEL_NAME --enable-auto-tool-choice --tool-call-parser hermes
```

#### 3. Summarization Timeout
```
WARNING: Summarization timed out after 60 seconds
```
**해결책**: 벤치마크 모드 사용 (검색 비활성화)
```bash
export ODR_MODEL_TYPE=benchmark_32k
```

### 성능 최적화

#### 빠른 벤치마크 실행
```bash
# 검색 없이 모델 지식만 사용
export ODR_MODEL_TYPE=benchmark_32k

# 병렬 처리 비활성화
export ODR_CONCURRENT_UNITS=1

# 반복 횟수 제한
export ODR_MAX_ITERATIONS=1
```

#### 고품질 연구 보고서
```bash
# 검색 활성화 (Tavily API 키 필요)
export ODR_MODEL_TYPE=test_32k
export TAVILY_API_KEY=your_api_key

# 더 많은 반복 허용
export ODR_MAX_ITERATIONS=3
```

## 🧪 개발 및 디버깅

### 로그 확인
```bash
# 자세한 로그와 함께 실행
python ../scripts/run_odr_with_bench_queries.py --limit 1 --start-id 1 -v

# 출력 예시:
# [CONFIG] Using BENCHMARK_32K profile - no search, long generation
# Using model: openai:Qwen/Qwen3-4B-Instruct-2507-FP8
# Model token limit: 32768
# Research max tokens: 4096
# Max content length: 5000
```

### 설정 테스트
```bash
# 환경 변수 확인
python -c "
import os
print('VLLM_BASE_URL:', os.getenv('VLLM_BASE_URL'))
print('VLLM_MODEL:', os.getenv('VLLM_MODEL'))
print('ODR_MODEL_TYPE:', os.getenv('ODR_MODEL_TYPE'))
"

# vLLM 서버 연결 테스트
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen/Qwen3-4B-Instruct-2507-FP8","messages":[{"role":"user","content":"Hello"}]}'
```

## 📈 성능 벤치마크

### 예상 실행 시간

| 쿼리 수 | 모델 타입 | 예상 시간 | 평균 응답 길이 |
|---------|-----------|-----------|----------------|
| 1개 | benchmark_32k | 1-2분 | 15,000+ 단어 |
| 5개 | benchmark_32k | 5-10분 | 12,000+ 단어 |
| 10개 | benchmark_32k | 10-20분 | 10,000+ 단어 |
| 1개 | prod_256k | 3-5분 | 25,000+ 단어 |

### 리소스 사용량

**32K 모델 (Qwen3-4B)**:
- GPU 메모리: ~8GB
- 토큰 처리 속도: ~50-80 tokens/s
- 권장 배치 크기: 1

**256K 모델 (Qwen2.5-32B)**:
- GPU 메모리: ~60GB+
- 토큰 처리 속도: ~20-40 tokens/s  
- 권장 배치 크기: 1

## 🤝 기여

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 라이선스

이 프로젝트는 MIT 라이선스 하에 배포됩니다. 자세한 내용은 `LICENSE` 파일을 참조하세요.

## 🙏 감사의 글

- [Open Deep Research](https://github.com/langchain-ai/open_deep_research) - LangChain AI 팀
- [Deep Research Bench](https://github.com/Ayanami0730/deep_research_bench) - 벤치마크 데이터셋
- [vLLM](https://github.com/vllm-project/vllm) - 빠른 LLM 추론
- [Qwen](https://github.com/QwenLM/Qwen) - 강력한 언어 모델