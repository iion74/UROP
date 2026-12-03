# Paper results v1

Experiment records for the paper 「다중 홉 질의응답을 위한 답변 이득 예측 기반
단계별 검색 제어」. No new training or model calls were made to produce these assets.

## Assets

- `urop-numeric-replay.tar.gz`: 18 NPZ files under `artifacts/replay/` — full
  validation for three datasets and the 2,000-question train samples for seeds
  42–46. Question IDs, 105-dimensional states, per-depth EM/F1, output tokens
  and estimated latency. No question, document or gold-answer text.
- `urop-trajectory-logs.tar`: 18 gzip JSONL logs under `artifacts/logs/` (52,398
  questions) with the generation manifests and `index.json`. Per search depth:
  the model's answer, retrieved document IDs/titles/scores, EM/F1, support
  recall, policy features, latency and tokens. Question text and evidence-chain
  sentences are removed because they quote the source datasets.
- `SHA256SUMS`, `release_manifest.json`: integrity checks.

## Usage

Extract at the repository root, then:

```bash
python scripts/replay_published_policy.py --seed 42
python scripts/retrain_from_replay.py
```

Both fail if the result differs from the published reports. See
`docs/REPRODUCIBILITY.md` for the full procedure.

Load model files only from trusted sources: joblib/pickle deserialization may
execute code.
