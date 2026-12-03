# 자료·모델·공개 범위

## 저장 위치

| 자료 | 위치 |
|---|---|
| 원본 다운로드 기록 | `data/benchmarks/{hotpotqa/distractor,musique,2wikimultihopqa}/download_manifest.json` |
| 전처리 통계·체크섬 | `data/benchmarks/processed/` |
| 궤적 생성 설정(manifest) | `data/benchmarks/multihop/context_reader_aware/{full_validation,train_pool_seed*_2000}/` |
| 시드별 보고서·집계·추가 분석 | `data/benchmarks/multihop/context_reader_aware/analysis/` |
| 최종 정책 5개 | `data/models/sequential_answer_gain_multiseed/` |
| 논문 그림·시드별 신뢰구간 | `results/` |
| 문항별 수치 기록(NPZ) | [Release](https://github.com/iion74/UROP/releases/tag/paper-results-v1) `urop-numeric-replay.tar.gz` |
| 문항별 실험 로그 | [Release](https://github.com/iion74/UROP/releases/tag/paper-results-v1) `urop-trajectory-logs.tar` |

Release 압축파일은 저장소 루트 기준 상대경로(`artifacts/...`)를 유지하므로 루트에서 그대로 해제한다.
`artifacts/`는 Git에 포함하지 않는다.

## 포함하지 않은 것

- 외부 벤치마크 원본과 전처리 결과 파일: 문서 전문을 포함하므로 공식 경로에서 내려받아
  `experiments/preprocess_multihop.py`로 다시 만든다. `processed/SHA256SUMS`로 논문 실험과
  같은 결과인지 확인할 수 있다.
- 로그 중 질문 원문과 근거 체인 문장: 원본 문서를 인용하므로 제외했다. 문항 ID로 공식
  데이터셋과 연결할 수 있다.
- `.env`, 인증정보, 가상환경, 캐시, 재생성 가능한 검색 인덱스.

일반 Git에는 100 MiB 초과 파일을 넣을 수 없으므로 대용량 묶음은 Release에 둔다.

## 외부 데이터 출처

- [HotpotQA](https://hotpotqa.github.io/): CC BY-SA 4.0.
- [MuSiQue](https://github.com/StonyBrookNLP/musique): CC BY 4.0.
- [2WikiMultiHopQA](https://github.com/Alab-NII/2wikimultihop): 원저자 배포본과 사용 조건을 따른다.

원본과 전처리 문서의 권리는 원저작자에게 있다. 이 저장소에는 별도의 오픈소스 라이선스를
부여하지 않았으므로 코드·모델의 재사용 조건과 데이터별 조건을 각각 확인해야 한다.

## 모델 안전성

`joblib`/pickle 파일은 로드 시 코드를 실행할 수 있다. 신뢰하는 출처의 파일만 사용하고
Release `SHA256SUMS`를 확인한다. 수치 기록 NPZ는 `allow_pickle=False`로 읽는다.
