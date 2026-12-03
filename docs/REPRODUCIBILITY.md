# 결과 확인과 재현

논문의 모든 수치는 아래 1~3단계로 GPU·LLM 없이 다시 계산하고 원본과 대조할 수 있다.
4단계는 원문 데이터에서 LLM 궤적부터 새로 만드는 전체 재실행이다.

| 단계 | 무엇을 확인하나 | 필요 자원 | 소요 |
|---|---|---|---|
| 1 | 저장된 5개 시드 보고서 → 집계표·신뢰구간·그림 | CPU | 수 초 |
| 2 | 공개 정책 모델 + validation 수치 기록 → 정책 성능 | CPU, Release | 수 초 |
| 3 | 공개 train 수치 기록 → 정책 재학습 → 모델·보고서 전체 일치 | CPU, Release | 약 1분 |
| 3-1 | 심사 대응 추가 분석(λ 곡선·특징 기여·비용 분해) | CPU, Release | 약 4분(16코어) |
| 4 | 원문 다운로드 → 전처리 → Qwen3-8B 궤적 생성 → 학습·평가 | GPU, Ollama, 네트워크 | 수십 시간 |
| 5 | 문항별 실험 로그 열람 | Release | — |

## 0. 환경

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q
```

`requirements-snapshot.txt`는 검증에 사용한 패키지 버전이다.
재학습이 비트 단위로 일치하려면 같은 `scikit-learn`(1.9.0)과 `numpy`(2.5.1)를 권장한다.

## 1. 저장된 보고서에서 표·신뢰구간·그림 재생성

```bash
python -m experiments.analyze_sequential_answer_gain_multiseed \
  --reports data/benchmarks/multihop/context_reader_aware/analysis/sequential_multiseed/policy_seed{42,43,44,45,46}.json \
  --output /tmp/urop-five-seed-summary.json
python -m experiments.export_paper_seed_confidence_intervals
python scripts/plot_kci_results.py
```

기대 출력(README 표와 같음):

```text
hotpotqa (7,405): F1 72.047 ± 0.144, EM 58.012 ± 0.125, searches 2.904 ± 0.510, ΔF1 vs fixed4 +0.270 ± 0.144
musique (2,417): F1 44.973 ± 0.483, EM 35.176 ± 0.511, searches 3.168 ± 0.344, ΔF1 vs fixed4 +0.485 ± 0.483
2wiki (12,576): F1 64.806 ± 0.479, EM 58.006 ± 0.457, searches 2.840 ± 0.362, ΔF1 vs fixed4 +0.792 ± 0.479
```

`/tmp/urop-five-seed-summary.json`은 저장소의
`analysis/sequential_answer_gain_multiseed.json`과 같아야 하며,
`results/evidence/`의 신뢰구간 파일은 바뀌지 않아야 한다(`git status`로 확인).
그림은 생성 시각 메타데이터와 폰트 렌더링에 따라 바이트가 달라질 수 있으나 표시 수치는 같다.

## 2. 공개 수치 기록으로 정책 성능 재생

[Release](https://github.com/iion74/UROP/releases/tag/paper-results-v1)의
`urop-numeric-replay.tar.gz`를 저장소 루트에 해제한다. 질문 ID, 105차원 상태,
단계별 EM/F1·출력 토큰·추정 지연시간이 들어 있고, 질문·문서 원문과 정답 문자열은 없다.

```bash
gh release download paper-results-v1 --repo iion74/UROP \
  --pattern 'urop-numeric-replay.tar.gz' --pattern SHA256SUMS --dir /tmp/urop-release
(cd /tmp/urop-release && sha256sum --ignore-missing -c SHA256SUMS)
tar -xzf /tmp/urop-release/urop-numeric-replay.tar.gz -C .
for seed in 42 43 44 45 46; do python scripts/replay_published_policy.py --seed $seed; done
```

각 시드는 F1·EM·평균 검색 횟수·토큰·지연시간을 원본 보고서와 오차 1e-10 이내로
비교하고, 다르면 오류로 종료한다. 성공하면 `"matches_original_report": true`를 출력한다.

## 3. 공개 수치 기록으로 정책 재학습

```bash
python scripts/retrain_from_replay.py            # 시드 42~46 전체
python scripts/retrain_from_replay.py --seeds 42 # 한 시드만
```

논문과 같은 절차(질문 단위 3분할 OOF로 단계별 임곗값 보정 → 전체 train 재학습)를
수행한 뒤 다음을 모두 대조한다. 하나라도 다르면 차이를 출력하고 실패한다.

- 학습 표본 ID 해시(데이터셋별 2,000문항)
- 단계별 임곗값, 후기 전용 임곗값, train OOF 요약
- validation 22,398문항의 예측값(공개 모델과 최대 차이 0.0)
- 보고서의 full-validation 항목 전체: 고정 1~4회, 정책, 무작위 종료 비교, 오라클,
  부트스트랩 95% 신뢰구간

### 3-1. 심사 대응 추가 분석

```bash
python -m experiments.analyze_reviewer_requests --output /tmp/reviewer_requests.json
python scripts/plot_reviewer_figures.py
```

결과는 `analysis/reviewer_requests.json`과 같다. 기록된 `replay_root` 경로 구분자만
실행 OS에 따라 `/` 또는 `\`로 다르다.

## 4. 원문 데이터부터 전체 재실행

생성 단계는 Qwen3-8B(Ollama)를 수만 번 호출하므로 GPU에서 오래 걸린다.
결과를 확인하는 데에는 필요 없다.

```bash
# 원문 다운로드와 전처리
python -m experiments.download_hotpotqa --output-dir data/benchmarks/hotpotqa/distractor
python -m experiments.download_multihop_datasets --dataset all
python -m experiments.preprocess_multihop --dataset all --split all
(cd data/benchmarks && sha256sum -c processed/SHA256SUMS)   # 논문 실험과 같은 전처리 결과인지 확인
ollama pull qwen3:8b
mkdir -p logs

# validation 궤적(3개 데이터셋 전체)
python -m experiments.evaluate_context_reader_aware_prefixes \
  --datasets hotpotqa musique 2wiki --split validation \
  --max-queries-per-dataset 0 \
  --output-root data/benchmarks/multihop/context_reader_aware/full_validation \
  2>&1 | tee logs/validation_prefixes.log

# 시드 42~46 train 궤적 생성 → 학습 → 평가 → 집계 (새 경로에 저장)
python -m experiments.run_sequential_answer_gain_multiseed \
  --output-root rerun/reports --model-root rerun/models \
  --summary-output rerun/sequential_answer_gain_multiseed.json \
  2>&1 | tee logs/multiseed.log
```

- `--output-root`·`--model-root`·`--summary-output`을 새 경로로 주어야 새로 학습한다.
  기본 경로에는 공개 보고서가 이미 있어 재사용된다.
- 궤적 생성은 중단 후 같은 명령으로 이어서 실행된다. 저장소의 manifest와 설정이
  다르면(예: 전처리 파일 지문이 다르면) 멈추며, 새로 만들려면 `--overwrite`를 준다.
- 생성된 궤적은 `full_validation/`, `train_pool_seed{시드}_2000/`의 manifest가
  덮어쓴다. 원래 manifest와 `git diff`로 설정을 비교할 수 있다.

### 원 실험 설정

| 항목 | 값 |
|---|---|
| 생성 모델 | Ollama `qwen3:8b`, digest `500a1f067a9f…4b2b8b41`, temperature 0, seed 42, 답변 thinking off |
| 최대 생성 토큰 | 질의 갱신 80, 답변 256 |
| 임베딩 / 재정렬 | `intfloat/multilingual-e5-base` / `BAAI/bge-reranker-v2-m3` (`.env.example`) |
| 검색 | 초기 후보 15, 단계 후보 8, top-k 5, 추가 검색 최대 3회 |
| 표본 | train은 데이터셋별 2,000문항(`stable_hash_v1`, 시드 42~46), validation 전체 |
| 정책 | HistGradientBoostingRegressor(lr 0.05, 180회, 잎 15, 최소 표본 25, L2 3.0), 검색 비용 0.001 |

모든 값은 각 manifest와 시드별 보고서에 그대로 기록되어 있다.
temperature 0과 고정 seed를 써도 GPU·Ollama 버전에 따라 생성 문장이 일부 달라질 수 있으므로,
4단계 결과는 1~3단계와 달리 소수점까지 같지 않을 수 있다.

## 5. 문항별 실험 로그

Release의 `urop-trajectory-logs.tar`는 논문 최종 실험(validation 전체와 시드 42~46 train
표본)의 궤적 생성 기록이다. 18개 파일, 52,398문항이며 `index.json`에 파일별 행 수와 SHA-256,
공개 수치 기록(NPZ)과의 일치 여부가 들어 있다.

```bash
gh release download paper-results-v1 --repo iion74/UROP --pattern urop-trajectory-logs.tar --dir /tmp/urop-release
tar -xf /tmp/urop-release/urop-trajectory-logs.tar -C .
zcat artifacts/logs/full_validation/hotpotqa_validation.log.jsonl.gz | head -1 | python -m json.tool
```

한 행은 한 문항이며 `actions`의 네 항목(`vector`, `planned_continue_1~3`)이 총 검색 1~4회
시점의 기록이다.

| 필드 | 내용 |
|---|---|
| `id`, `dataset`, `reasoning_type`, `hop_count` | 공식 데이터셋 문항 ID와 유형 |
| `prediction` | 그 시점에 Qwen3-8B가 생성한 답변 |
| `evidence`, `candidate_evidence` | 검색된 문서의 ID·제목·점수 |
| `em`, `f1`, `source_recall`, `support_precision` | 답변·근거 평가 |
| `policy_features` | 그 시점의 상태 특징 31개(105차원 입력의 원재료) |
| `reader_latency_seconds`, `reader_prompt_tokens`, `reader_generated_tokens` | 답변 생성 비용 |
| `planner_rewrite_latency_cumulative_seconds`, `initial_retrieval_latency_seconds` | 질의 갱신·검색 비용 |

질문 원문과 근거 체인 문장(`evidence_chain`)은 원본 문서를 그대로 인용하므로 제외하고
문장 수(`evidence_chain_clauses`)만 남겼다. 질문은 문항 ID로 공식 데이터셋에서 찾을 수 있다.
로그는 로컬 원본 궤적에서 [export_trajectory_logs.py](../scripts/export_trajectory_logs.py)로 만들었다.

## 기록으로 확인할 수 있는 것

| 기록 | 위치 | 내용 |
|---|---|---|
| 궤적 manifest | `full_validation/`, `train_pool_seed*_2000/` | 모델 digest·생성 설정·프롬프트 버전·전처리 입력 SHA-256·완료 문항 수 |
| 시드별 보고서 | `analysis/sequential_multiseed/policy_seed*.json` | 학습 표본 해시·임곗값·OOF 요약·validation 전체 지표·신뢰구간 |
| 5개 시드 집계 | `analysis/sequential_answer_gain_multiseed.json` | 논문 표의 평균·표본 표준편차 |
| 신뢰구간 증빙 | `results/evidence/` | 시드별 비교와 원본 보고서 SHA-256 |
| 다운로드 기록 | `data/benchmarks/*/download_manifest.json` | 원본 출처·배포 버전·분할별 문항 수 |
| 전처리 기록 | `data/benchmarks/processed/` | 분할별 문항·문서·근거 수 통계, 결과 파일 SHA-256 |
| 문항별 수치 기록 | Release `urop-numeric-replay.tar.gz` | 문항 ID별 상태·단계별 F1/EM·토큰·지연시간 |
| 문항별 실험 로그 | Release `urop-trajectory-logs.tar` | 단계별 모델 답변·검색 문서·점수·지표·지연시간·토큰 |
| 정책 모델 | `data/models/sequential_answer_gain_multiseed/` | 시드별 최종 모델(`joblib`) |

## 해석상 주의

- 최초 검색 포함 총 검색 1~4회이며 gold hop 예측이 아니다.
- 단위는 F1·EM 100점, `±`는 5개 시드의 표본 표준편차다.
- 지연시간은 저장 기록 기반 추정값이다. 토큰은 답변 출력만 센다.
- 고정 4회 대비 모든 시드에서 유의하게 우수한 것은 아니다.
- validation은 개발 중에도 사용했으므로 독립 test가 아니다.
