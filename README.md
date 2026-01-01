# Model Comparison Tool

LLM 모델 간의 아키텍처와 가중치를 비교하는 도구입니다.

## 실험 개요

**동일 아키텍처 + 독립적 학습(B) vs 파생 학습(A')** 비교 실험을 수행합니다.

### 비교 모델

| 역할 | 모델 ID | 설명 |
|------|---------|------|
| **Model A (Base)** | `meta-llama/Llama-2-7b-hf` | Meta의 오리지널 베이스 모델 |
| **Model A' (Fine-tuned)** | `meta-llama/Llama-2-7b-chat-hf` | Model A를 RLHF로 Fine-tuning한 모델 |
| **Model B (Independent)** | `openlm-research/open_llama_7b_v2` | 동일 아키텍처로 독립적으로 학습한 모델 |

## 설치

```bash
pip install -r requirements.txt
```

### 필요 패키지
- transformers
- torch
- numpy
- scipy
- matplotlib
- seaborn
- pandas
- tqdm

## 사용 방법

### 기본 실행 (CPU)

```bash
python main.py
```

### GPU 사용

```bash
python main.py --device cuda
```

### 아키텍처만 비교 (가중치 분석 생략)

```bash
python main.py --skip-weights
```

### 출력 디렉토리 지정

```bash
python main.py --output-dir my_results
```

## 실행 결과

실행 후 `results/` 디렉토리에 다음 파일들이 생성됩니다:

1. **model_comparison_report.md**: 전체 분석 리포트
2. **layerwise_*.png**: 레이어별 유사도 그래프
3. **heatmap_*.png**: 파라미터 유사도 히트맵

## 분석 내용

### 1. 아키텍처 비교
- Hidden Size, Layer 수, Attention Head 수 등 구조적 일치 여부 확인
- 파라미터 수 추정

### 2. 가중치 유사도 분석
- **Overall Cosine Similarity**: 전체 가중치의 코사인 유사도
- **Layer-wise Analysis**: 각 Transformer 레이어별 유사도
- **Component Analysis**: Embedding, Attention, MLP, LayerNorm 등 컴포넌트별 통계

### 3. 시각화
- 레이어별 유사도 추이 그래프
- 파라미터별 유사도 히트맵

## 예상 결과

### A vs A' (Base vs Fine-tuned)
- **예상 유사도**: 0.95 ~ 0.99
- Fine-tuning은 대부분의 가중치를 유지하므로 매우 높은 유사도

### A vs B (Base vs Independent)
- **예상 유사도**: 0.0 ~ 0.3
- 독립적으로 학습했으므로 가중치가 완전히 다름

## 주의사항

### 메모리 요구사항
- **Llama-2 7B 모델**: 약 26GB의 디스크 공간
- **실행 시 RAM**: 최소 16GB 권장
- **GPU VRAM** (선택): 16GB 이상 권장

### Hugging Face 인증
Llama-2 모델은 Meta의 라이선스 동의가 필요합니다.

1. [Hugging Face](https://huggingface.co/) 계정 생성
2. [Llama-2 모델 페이지](https://huggingface.co/meta-llama/Llama-2-7b-hf)에서 접근 권한 요청
3. 토큰 생성 및 로그인:

```bash
pip install huggingface_hub
huggingface-cli login
```

## 프로젝트 구조

```
model_compare/
├── main.py                  # 메인 실행 스크립트
├── config.py                # 모델 설정
├── architecture_checker.py  # 아키텍처 비교 모듈
├── weight_analyzer.py       # 가중치 분석 모듈
├── report_generator.py      # 리포트 생성 모듈
├── requirements.txt         # 필요 패키지
├── README.md               # 이 파일
└── results/                # 출력 디렉토리
    ├── model_comparison_report.md
    ├── layerwise_*.png
    └── heatmap_*.png
```

## 문제 해결

### Out of Memory 에러
```bash
# 아키텍처만 비교 (가중치 분석 생략)
python main.py --skip-weights
```

### 모델 다운로드 느림
모델은 처음 실행 시 자동으로 다운로드됩니다. (~26GB)
캐시 위치: `~/.cache/huggingface/hub/`

## 참고 자료

- [Llama-2 Paper](https://arxiv.org/abs/2307.09288)
- [OpenLLaMA](https://github.com/openlm-research/open_llama)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)

## License

이 프로젝트는 연구 및 교육 목적으로만 사용하시기 바랍니다.
모델별 라이선스는 각 모델의 Hugging Face 페이지를 참조하세요.
