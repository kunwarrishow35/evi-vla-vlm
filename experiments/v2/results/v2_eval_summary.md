# EVI-VLA Phase 5 Evaluation Summary

- **VQA Accuracy**: `N/A — no separate VQA QA field in val.jsonl` (reported `stance` and `incident_type` exact-match accuracy & F1 instead).

## All Evaluated Runs

| Run | Mode | Clips | JSON Valid | Stance Acc / Macro-F1 | Type Acc / Macro-F1 | Obj F1 | BLEU-4 | METEOR | ROUGE-L | CIDEr | Avg Lat (s) | Max VRAM (GB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v2_ep1 | json | 25 | 1.0 | 0.6 / 0.4507 | 0.32 / 0.1212 | 0.5909 | 0.0892 | 0.3959 | 0.4285 | 1.5633 | 33.763 | 2.591 |
| v2_ep2 | json | 25 | 1.0 | 0.36 / 0.2179 | 0.32 / 0.1212 | 0.5957 | 0.0008 | 0.2591 | 0.293 | 1.2543 | 26.742 | 2.591 |
