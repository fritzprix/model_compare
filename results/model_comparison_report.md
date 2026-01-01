# Model Comparison Report

**Generated:** 2026-01-01 19:17:18

---

## 1. Models Overview

### Model A
- **Name:** Llama-2-7b (Base)
- **ID:** `meta-llama/Llama-2-7b-hf`
- **Description:** Original Meta Llama-2 base model

### Model A_prime
- **Name:** Llama-2-7b-chat (Fine-tuned)
- **ID:** `meta-llama/Llama-2-7b-chat-hf`
- **Description:** RLHF fine-tuned version of Model A

### Model B
- **Name:** OpenLLaMA-7b-v2 (Independent)
- **ID:** `openlm-research/open_llama_7b_v2`
- **Description:** Independent pre-training with same architecture

---

## 2. Architecture Comparison

---

## 3. Weight Similarity Analysis

---

## 4. Conclusions

### Experimental Validity

이 실험은 다음을 확인합니다:

- ✅ 동일한 아키텍처에서 학습 방식(Fine-tuning vs Independent Pre-training)이 가중치 유사도에 미치는 영향
- ✅ RLHF/Instruction Tuning이 Base 모델의 가중치를 얼마나 보존하는지
- ✅ 독립적으로 학습된 모델이 완전히 다른 가중치 공간을 탐색하는지

