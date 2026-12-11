# 연구 기록 모음

> 8GB 그래픽카드 한 장으로 35B 모델을 돌리고, 가르치고, 결국 학습까지 시켜 본 과정을 순서대로 적은 글들. (English summary at the bottom)

처음 목표는 소박했다. "이 컴퓨터에서 큰 모델이 돌아가기는 할까?" 돌아가니까 똑똑하게 만들고 싶어졌고, 똑똑해지니까 직접 가르치고 싶어졌다. 아래는 그 순서 그대로다. 최종 결과는 [기술 보고서](../REPORT.md)에 정리해 뒀다. 이 프로젝트에서 만드는 모델의 이름은 **Dianoia(디아노이아)**다(버전 표기 `Dianoia-1 35B-A3B`, 추론 특화판 `-R`, 만든 곳 T2 Lab, 곧 Tak2의 실험실). Dianoia는 8GB 그래픽카드 한 장으로 학습하고 돌리는 한국어 단계별 추론 모델이고, 소개는 [저장소 첫 화면](../README.ko.md#dianoia-소개)에 있다.

| 편 | 글 | 한 줄 요약 |
|---|---|---|
| 1 | [큰 MoE를 VRAM·RAM·SSD에 나눠 돌려 보기](01_moe_3tier_offload.md) | 전문가를 세 층으로 나눠 담으면 GPU보다 큰 모델도 돈다 |
| 2 | [이 컴퓨터에 제일 잘 맞는 로컬 AI 찾기](02_best_local_ai_for_8gb.md) | 받기 전에 먼저 조사하고, 모델·양자화·엔진을 비교해서 골랐다 |
| 3 | [한국어 지식 붙이기와 "해마 기억"](03_korean_knowledge_hippocampal_memory.md) | 로컬 검색으로 희귀 사실 정답률이 11%에서 72%로. 한 번 보고 기억하는 구조도 만들어 봤다 |
| 4 | [한 번 듣고 배우고, 짧게 생각하기](04_learn_once_think_efficiently.md) | "기억해"라고 한 번 말하면 새 대화에서도 기억한다. 3비트 모델은 오래 생각할수록 손해였다 |
| 5 | [모델 중간 층을 직접 학습시키기](05_mid_layer_weight_training.md) | 8GB로 실제 모델의 층을 학습하는 길을 뚫었다 |
| 6 | [시험 풀이 어댑터와 전문가 캐싱](06_exam_adapter_and_expert_cache.md) | 단계별 풀이 정답률 24%에서 52%로, 생성 속도는 초당 38에서 60토큰으로 |
| 7 | [더 빨라질 수 있을까? 추가 최적화 조사](07_further_local_moe_optimization.md) | 속도는 거의 끝까지 왔다. 남은 이득은 데이터와 추론 쪽에 있다 |
| 8 | [엔비디아 공식 도구를 써 보면 나을까?](08_nvidia_local_ai_tools_comparison.md) | 2026년 11월 기준, 지금 구성을 넘는 공식 도구는 없었다 |
| 9 | [긴 풀이 어댑터, 검증 실험, 다른 모델 전문가 이식](09_round2_verification_and_transplant.md) | 단계별 풀이 63.3%까지. 다른 계열 모델의 전문가는 은닉 공간이 맞지 않아 이식이 안 됐다 |
| 10 | [다른 계열 파인튜닝판 두 개를 합쳐 보기](10_cross_family_finetune_fusion.md) | 파인튜닝 변화끼리는 직교라 잘 합쳐졌지만, 합친 모델은 우리 모델보다 약했다 |
| 11 | [같은 베이스 합치기, 혼합 양자화, 교사 증류](11_same_base_merge_quant_distill.md) | 도구 판단 62.0에서 71.3으로. 이 조합이 이후 기준 모델이 됐다 |
| 12 | [분야 공통 전문가 그룹("빅코어")만 강화하기](12_bigcore_isolated_training.md) | 그룹은 39개 층에 있었지만, 그 그룹만 학습해도 대조군보다 낫지 않았다 |
| 13 | [효과를 볼 수 있는 장치부터: CORE-Forge](13_core_forge_measurement_first.md) | 평가를 다시 세웠더니 전문가 고르기도, 양성 대조군도 성능을 못 올렸다 |
| 14 | [전문가마다 정밀도를 다르게 (보류 중)](14_expert_precision_studies.md) | 7차 시범에서 중요도로 고른 전문가도 무작위와 갈리지 않았다. 나머지는 보류 |
| 15 | [측정부터 다시 맞추고, 학습 경로 바꾸기 (진행 중)](15_round9_calibration_and_training_paths.md) | 어댑터를 요청마다 끄는 방식은 20문항 중 9문항만 원본과 같았다. 기준선은 반복 잡음 0.8% 안에서 다시 쟀다 |
| 16 | [모델 안에서 새 지식을 기록하고 갱신하기 (진행 중)](16_in_model_knowledge_layer.md) | RAG 없이 모델 안에 지식을 더하는 연구. 설계와 핵심 결과는 비공개 |
| 17 | [사람이 자는 동안 연구를 돌리는 법](17_unattended_research_operations.md) | 에이전트 운영자의 실수를 장부에 적고, 반복되면 코드 검사로 바꿨다 |

글 안의 로컬 경로는 `<local>`로 바꿨다. 학습 데이터와 데이터를 모은 과정은 공개하지 않는다. 공개 벤치마크와 웹 자료는 각 글에 출처를 남겼다.

9편부터는 "2차 연구", "3차 연구"처럼 연구 차수로 묶어 적었다. 9 - 13편은 끝난 연구, 14 - 16편은 아직 진행 중이거나 보류 중인 연구다. 핵심 아이디어와 아직 검증 중인 결과 일부는 **[비공개]**로 표시했다.

## 데이터 출처와 라이선스

**AI 허브 데이터**
- 대화 어댑터 k1(9편)의 학습에 [KakaoChatData](https://github.com/Ludobico/KakaoChatData)를 썼다. 이 데이터셋은 AI 허브의 「주제별 텍스트 일상 대화 데이터」(한국지능정보사회진흥원, 2021년 구축)를 가공해 만든 것이라, 원본 데이터의 권리와 이용 조건은 [AI 허브 데이터 이용정책](https://www.aihub.or.kr/intrcn/guid/usagepolicy.do?currMenu=151&topMenu=105)을 따른다.
- 출처 표기: **이 연구는 한국지능정보사회진흥원의 사업결과인 AI 허브(aihub.or.kr) 「주제별 텍스트 일상 대화 데이터」를 활용했다.** 이 데이터로 학습한 어댑터 등 2차적 저작물에도 같은 출처를 밝힌다.
- 원본 데이터: [AI 허브 「주제별 텍스트 일상 대화 데이터」](https://www.aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&searchKeyword=%EC%B9%B4%EC%B9%B4%EC%98%A4%ED%86%A1&aihubDataSe=data&dataSetSn=543)
- AI 허브 데이터는 승인 없이 다른 사람에게 제공하거나 재배포할 수 없으므로, 이 저장소에는 원본과 가공 데이터를 넣지 않는다. 데이터가 필요하면 AI 허브에서 직접 신청해 받아야 한다.
- KakaoChatData 제작자에게 비상업 연구용 학습과 결과 공개를 문의했고, 제작자는 프로젝트 차원의 별도 제한은 없으며 원본 데이터의 권리와 이용 조건은 AI 허브 정책을 따르니 데이터를 직접 받고 출처를 밝혀 달라고 답했다(2026-12-11). 이 저장소에는 k1 가중치를 올리지 않았다.

**학습에 쓴 그 밖의 자료**
- [BAAI/TACO](https://huggingface.co/datasets/BAAI/TACO) (Apache-2.0): 코드 문제와 테스트(12편).
- 한국어 위키백과 (CC BY-SA): 지식 검색 실험(3편).
- [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) 학습 분할 (CC BY 4.0): 빅코어 2회차 학습 문제(12편). 시험 분할은 평가에만 썼다.
- 위 목록 말고도 연구 중에 직접 만들거나 가공한 자료를 썼고, 그런 자료는 이 저장소에 넣지 않았다.

**측정·평가에만 쓴 자료**
- Rosetta Code (GFDL): 라우팅 측정 전용(12편).
- HumanEval, MBPP 시험 분할, LiveCodeBench, BFCL, When2Call, MMLU-Pro, HAE-RAE, KMMLU 등 공개 벤치마크: 평가 전용, 학습에 쓰지 않았다.

---

**English summary.** The models from this project are named **Dianoia** (T2 Lab), built on Qwen3.6-35B-A3B. The first eight posts (in Korean) cover the work in the order it happened: running a 35B MoE across VRAM/RAM/SSD (1), choosing the best local setup (2), adding local Korean knowledge retrieval and a one-shot "hippocampal" memory (3–4), training real mid-layer weights on 8 GB (5), the exam adapter and expert caching (6), and two surveys on further optimization and NVIDIA's local tools (7–8). The final result is in [../REPORT.md](../REPORT.md). Posts 9 - 17 follow the later research rounds: a long-solution exam adapter and a failed cross-family expert transplant (9), merging two cross-family fine-tunes (10), same-base merging, mixed quantization and teacher distillation that produced the current baseline (11), training only the cross-subfield "big-core" expert group (12, not supported), a measurement-first re-run that found neither expert selection nor a positive control improved code scores (13), expert-precision studies on hold (14), evaluation calibration and new training paths (15, in progress), an in-model knowledge layer (16, in progress, mostly withheld), and lessons from unattended agent-run operations (17). Some core ideas and results are marked **[비공개]** (withheld). The chat adapter (post 9) was trained with KakaoChatData, derived from AI Hub's "Topic-based Text Daily Conversation Data" (NIA). No dataset is redistributed here; see the data section above for attribution.
