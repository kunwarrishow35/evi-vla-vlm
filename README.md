# EVI-VLA: VLM & Structured Evidence Module

Structured traffic-safety evidence extraction using `Qwen/Qwen2.5-VL-3B-Instruct` (4-bit NF4 QLoRA) on the **SynWTS** multi-view dataset. Each camera view independently outputs a schema-validated `SharedEvidenceRecord` JSON (`stance`, `incident_type`, `objects`, `observation`, `confidence`, `quality`, `sensor_status`) for downstream multi-view fusion and VLA action gating.

## Repository Layout

```text
EVI-VLA/
├── configs/
│   └── config.yaml                  # Default shared model & processor config
├── src/                             # Shared Core (schema, parser, inference, trainer, evaluator, exporter)
├── scripts/                         # Shared utilities (verify_parser.py, plot_training_curves.py)
├── experiments/
│   ├── v1/                          # Baseline 3-epoch QLoRA on skewed train.jsonl (2,140 clips)
│   ├── v2/                          # Balanced & regularized 2-epoch QLoRA on train_v2_balanced.jsonl (1,639 clips)
│   └── v3/                          # Reserved for next iteration
├── data/                            # Local datasets (git-ignored)
├── checkpoints/                     # Local LoRA adapters (git-ignored)
└── outputs/                         # Local inference & eval artifacts (git-ignored)
```

## Quickstart

```powershell
# 1. Verify dataset parser & schema
.\.venv\Scripts\python.exe scripts/verify_parser.py

# 2. Run inference (zero-shot or with a LoRA adapter)
.\.venv\Scripts\python.exe src/inference_zeroshot.py --data_dir data/colab_pack --split val --mode json --adapter_path checkpoints/checkpoint-267 --sample_strategy one_per_scenario

# 3. Evaluate predictions against ground truth
.\.venv\Scripts\python.exe src/evaluate.py --val_jsonl data/colab_pack/val.jsonl --inputs run=outputs/preds.json --export_errors
```

## Master Comparison (25-Clip Mixed-Phase Validation Set)

| Version / Run | Training Data | JSON Valid | Stance Acc / Macro-F1 | Type Acc / Macro-F1 | Obj F1 | BLEU-4 | METEOR | ROUGE-L | CIDEr | Details |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Zero-Shot (`json`)** | None | `1.0` | `0.52 / 0.3026` | `0.0 / 0.0` | `0.6000` | `0.0000` | `0.0470` | `0.0826` | `0.0000` | [v1/results/smoke_25_summary.md](experiments/v1/results/smoke_25_summary.md) |
| **v1 Epoch 1 (`checkpoint-267`)** | `train.jsonl` (`2,140` clips) | `1.0` | `0.56 / 0.2393` | `0.32 / 0.1212` | **`0.8537`** | **`0.2214`** | `0.3460` | `0.3612` | `0.1723` | [experiments/v1/README.md](experiments/v1/README.md) |
| **v2 Epoch 1 (`checkpoint-205`)** | `train_v2_balanced.jsonl` (`1,639` clips) | `1.0` | **`0.60 / 0.4507`** | `0.32 / 0.1212` | `0.5909` | `0.0892` | **`0.3959`** | **`0.4285`** | **`1.5633`** | [experiments/v2/README.md](experiments/v2/README.md) |
| **v2 Epoch 2 (`final_adapter`)** | `train_v2_balanced.jsonl` (`1,639` clips) | `1.0` | `0.36 / 0.2179` | `0.32 / 0.1212` | `0.5957` | `0.0008` | `0.2591` | `0.2930` | `1.2543` | [experiments/v2/README.md](experiments/v2/README.md) |

- **v3 Status:** Planned in [experiments/v3/README.md](experiments/v3/README.md).
