# EVI-VLA Phase 5 Evaluation Summary

- **VQA Accuracy**: `N/A — no separate VQA QA field in val.jsonl` (reported `stance` and `incident_type` exact-match accuracy & F1 instead).

## All Evaluated Runs

| Run | Mode | Clips | JSON Valid | Stance Acc / Macro-F1 | Type Acc / Macro-F1 | Obj F1 | BLEU-4 | METEOR | ROUGE-L | CIDEr | Avg Lat (s) | Max VRAM (GB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| zeroshot_json | json | 25 | 1.0 | 0.52 / 0.3026 | 0.0 / 0.0 | 0.6 | 0.0 | 0.047 | 0.0826 | 0.0 | 13.467 | 2.433 |
| ep1_ckpt267 | json | 25 | 1.0 | 0.56 / 0.2393 | 0.32 / 0.1212 | 0.8537 | 0.2214 | 0.346 | 0.3612 | 0.1723 | 51.683 | 2.616 |
