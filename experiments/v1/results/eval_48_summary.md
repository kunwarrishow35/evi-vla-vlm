# EVI-VLA Phase 5 Evaluation Summary

- **VQA Accuracy**: `N/A — no separate VQA QA field in val.jsonl` (reported `stance` and `incident_type` exact-match accuracy & F1 instead).

## All Evaluated Runs

| Run | Mode | Clips | JSON Valid | Stance Acc / Macro-F1 | Type Acc / Macro-F1 | Obj F1 | BLEU-4 | METEOR | ROUGE-L | CIDEr | Avg Lat (s) | Max VRAM (GB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| zeroshot_ft | free_text | 48 | N/A | N/A | N/A | N/A | 0.0157 | N/A (missing nltk wordnet corpus) | 0.1712 | 0.0001 | 19.113 | 2.383 |
| zeroshot_json | json | 48 | 1.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.5641 | 0.0 | N/A (missing nltk wordnet corpus) | 0.0675 | 0.0 | 18.512 | 2.413 |
| ep1 | json | 48 | 1.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.8148 | 0.2934 | N/A (missing nltk wordnet corpus) | 0.4417 | 0.0803 | 60.464 | 2.592 |
| ep2 | json | 48 | 0.9375 | 0.0 / 0.0 | 0.0 / 0.0 | 0.8472 | 0.2704 | N/A (missing nltk wordnet corpus) | 0.4292 | 0.0583 | 87.382 | 2.6 |
| ep3 | json | 48 | 0.9167 | 0.0 / 0.0 | 0.0 / 0.0 | 0.8472 | 0.2721 | N/A (missing nltk wordnet corpus) | 0.4302 | 0.0731 | 55.534 | 2.624 |
