# 답변 이득 예측 기반 단계별 검색 제어 — 실험 코드와 결과

논문 「다중 홉 질의응답을 위한 답변 이득 예측 기반 단계별 검색 제어」의
실험 코드, 데이터 전처리 기록, 문항별 실험 로그, 학습된 정책과 결과를 담은 저장소입니다.
논문의 모든 표·그림 수치는 이 저장소와 [Release](https://github.com/iion74/UROP/releases/tag/paper-results-v1)
자료만으로 GPU 없이 다시 계산하고 원본과 대조할 수 있습니다.

## 방법

Qwen3-8B는 고정하고 **히스토그램 기반 그래디언트 부스팅 회귀 모델**만 학습합니다.
필수 최초 검색 이후 현재 질문·검색 점수·근거 변화·답변 상태를 105차원으로
구성하고, 후속 단계의 최대 F1에서 현재 F1을 뺀 이득을 예측합니다.
단계별 임곗값으로 STOP/SEARCH를 결정하며, 최초 검색을 포함해 최대 4회 검색합니다.

```text
질문 → 최초 검색 → 현재 답변 생성 → 상태 특징 → 이득 예측
                      ↑                         │
                      └── 질의 갱신·추가 검색 ← SEARCH
                                                └─ STOP → 현재 답변 반환
```

- 시드 42~46마다 각 데이터셋 train 2,000문항 재추출: 시드당 6,000질문, 18,000개 상태.
- 질문 단위 3분할 OOF로 단계별 임곗값 보정.
- 전체 validation: HotpotQA 7,405 / MuSiQue-Ans 2,417 / 2WikiMultiHopQA 12,576문항.
- 고정 1~4회 및 검색 깊이 분포 일치 무작위 종료와 비교.
- 평가는 저장된 궤적 재생이며 온라인 종단 간 실행 측정이 아닙니다.

자세한 입력·목표값·학습 설정: [연구 방법](docs/RESEARCH_METHOD.md)

## 결과 (5개 학습 표본 시드)

F1·EM은 100점 기준, `±`는 시드 간 표본 표준편차입니다. 검색 횟수에는 최초 검색을 포함합니다.

| 데이터셋 | 고정 4회 F1 | 정책 F1 | 정책 EM | 평균 검색 | 고정 4회 대비 검색 감소 |
|---|---:|---:|---:|---:|---:|
| HotpotQA | 71.78 | 72.05 ± 0.14 | 58.01 ± 0.13 | 2.90 ± 0.51 | 27.40 ± 12.76% |
| MuSiQue | 44.49 | 44.97 ± 0.48 | 35.18 ± 0.51 | 3.17 ± 0.34 | 20.79 ± 8.59% |
| 2WikiMultiHopQA | 64.01 | 64.81 ± 0.48 | 58.01 ± 0.46 | 2.84 ± 0.36 | 28.99 ± 9.05% |

동일 검색 깊이 분포의 무작위 종료 기대 F1 대비 차이는 각각 **+0.55 / +1.36 / +1.63점**입니다.

고정 4회 대비 모든 시드에서 통계적 우위가 확인된 것은 아닙니다. 중간 답변 생성 때문에
답변 출력 토큰은 177.49 / 213.98 / 178.91%, 추정 지연시간은 25.29 / 33.36 / 31.41% 증가했습니다.
질문별 제한된 후보 문서 환경이고 validation은 개발 중에도 사용했으므로,
검색 배분의 효과이지 전체 비용 절감이나 독립 test에서의 보편적 우위 주장이 아닙니다.

| 결과 | 위치 |
|---|---|
| 시드별 보고서 | [sequential_multiseed/](data/benchmarks/multihop/context_reader_aware/analysis/sequential_multiseed/) |
| 5개 시드 집계 | [sequential_answer_gain_multiseed.json](data/benchmarks/multihop/context_reader_aware/analysis/sequential_answer_gain_multiseed.json) |
| 추가 분석(λ 곡선·특징 기여·오라클 손실·비용 분해) | [reviewer_requests.json](data/benchmarks/multihop/context_reader_aware/analysis/reviewer_requests.json) |
| 시드별 신뢰구간 | [results/evidence](results/evidence/seed_confidence_intervals.md) |
| 논문 그림 | [results/figures](results/figures/) |
| 학습된 정책 5개 | [data/models/sequential_answer_gain_multiseed](data/models/sequential_answer_gain_multiseed/) |

## 결과 재현

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q

gh release download paper-results-v1 --repo iion74/UROP \
  --pattern urop-numeric-replay.tar.gz --dir /tmp/urop-release
tar -xzf /tmp/urop-release/urop-numeric-replay.tar.gz -C .
python scripts/replay_published_policy.py --seed 42   # 공개 모델로 성능 재생
python scripts/retrain_from_replay.py                 # 5개 시드 재학습 후 전체 일치 확인
```

두 스크립트는 결과가 원본 보고서와 다르면 실패합니다. 집계표·그림 재생성,
원문 데이터부터의 전체 재실행, 실험 설정은 [재현 가이드](docs/REPRODUCIBILITY.md)에 있습니다.

## 실험 파이프라인과 기록

| 단계 | 코드 | 공개된 기록 |
|---|---|---|
| 1. 원본 다운로드 | `experiments/download_hotpotqa.py`, `download_multihop_datasets.py` | `data/benchmarks/*/download_manifest.json` (출처·버전·문항 수) |
| 2. 전처리 | `experiments/preprocess_multihop.py` | `data/benchmarks/processed/*/*.manifest.json` (통계), `processed/SHA256SUMS` |
| 3. 검색·답변 궤적 생성 | `experiments/evaluate_context_reader_aware_prefixes.py` | 궤적 manifest(모델 digest·생성 설정·입력 지문), **문항별 로그**(Release) |
| 4. 정책 학습·평가 | `experiments/evaluate_sequential_answer_gain_policy.py` | 시드별 보고서, 정책 모델 |
| 5. 5개 시드 순차 실행 | `experiments/run_sequential_answer_gain_multiseed.py` | — |
| 6. 집계·신뢰구간 | `experiments/analyze_sequential_answer_gain_multiseed.py`, `export_paper_seed_confidence_intervals.py` | 집계 JSON, `results/evidence/` |
| 7. 추가 분석 | `experiments/analyze_reviewer_requests.py` | `reviewer_requests.json` |
| 8. 그림 | `scripts/plot_kci_*.py`, `scripts/plot_reviewer_figures.py` | `results/figures/` |
| 검증 | `scripts/replay_published_policy.py`, `retrain_from_replay.py`, `export_trajectory_logs.py` | — |

`experiments/`의 다른 파일은 이름이 이전 실험이지만 위 코드가 그 안의 함수
(데이터 적재·특징·통계)를 사용하므로 함께 둡니다. 로그의 내용과 읽는 법은
[재현 가이드](docs/REPRODUCIBILITY.md#5-문항별-실험-로그)를, 공개 범위와 데이터 권리는
[자료 안내](docs/DATA_AND_ARTIFACTS.md)를 참고하세요.

## 저장소 구조

```text
src/            검색·답변 생성·105차원 상태 특징·평가 공통 모듈
experiments/    다운로드·전처리·궤적 생성·학습·평가·집계
scripts/        그림 생성, 재생·재학습 검증, 로그 내보내기
tests/          단위 테스트
docs/           연구 방법·재현·자료 안내
results/        논문 그림과 시드별 신뢰구간
data/           다운로드·전처리·궤적 manifest, 보고서, 최종 정책 모델
```
