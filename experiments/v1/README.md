# Experiment v1: Baseline 3-Epoch QLoRA

## 1. Objective & Hypothesis
Train a 4-bit NF4 QLoRA adapter on `Qwen/Qwen2.5-VL-3B-Instruct` using the full SynWTS training split to produce schema-valid `SharedEvidenceRecord` JSON outputs (Hypothesis H2: structured JSON vs. free-text) across multi-view traffic safety scenes.

## 2. Dataset & Split
- **Training set:** `data/colab_pack/train.jsonl` (`2,140` packaged clips across `98` scenarios; `9` clips from `20230922_17_SN47_T1` had missing frames and were skipped by `SynWTSMultimodalDataset`, leaving `2,131` active clips).
  - **Stance distribution:** `supports` `1,556` (`72.7%`), `contradicts` `387` (`18.1%`), `not_visible` `197` (`9.2%`).
  - **Incident type distribution:** `pedestrian_vehicle_conflict` `1,317` (`61.5%`), `no_incident` `428` (`20.0%`), `collision` `355` (`16.6%`), `near_miss` `40` (`1.9%`).
- **Validation set:** `data/colab_pack/val.jsonl` (`1,050` clips across `48` distinct scenarios).
- **Artifacts:** [config_v1.yaml](config_v1.yaml), [colab_train.ipynb](colab_train.ipynb), [colab_eval.ipynb](colab_eval.ipynb), [EVAL_SCHEDULE.md](EVAL_SCHEDULE.md).

## 3. Training & Hardware Setup
- **Model & Quantization:** `Qwen/Qwen2.5-VL-3B-Instruct`, 4-bit NF4 (`bnb_4bit_compute_dtype=torch.float16`, `bnb_4bit_use_double_quant=True`), frozen vision tower, `448x252` frames (`8` frames/phase).
- **QLoRA Hyperparameters:** `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]`, `learning_rate=1e-4` (cosine), `warmup_steps=0.05`, `weight_decay=0.0`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=8`, `num_train_epochs=3` (`801` steps).
- **Hardware:** Google Colab T4 (16 GB VRAM).
- **Eval Loss Progression:**
  - Epoch 1 (`checkpoint-267`): `eval_loss = 0.4694` (**best**)
  - Epoch 2 (`checkpoint-534`): `eval_loss = 0.6147`
  - Epoch 3 (`final_adapter` / `checkpoint-801`): `eval_loss = 0.7796`

![v1 Training and Validation Curves](results/training_curves.png)

## 4. Evaluation Results

### 48-Clip Epoch Ablation (`one_per_scenario` — `phase_0` only)
Full audit: [results/analysis_tier1.md](results/analysis_tier1.md) | [results/eval_48_summary.md](results/eval_48_summary.md).

| Run | Mode | Clips | JSON Valid | Stance Acc / Macro-F1 | Type Acc / Macro-F1 | Obj F1 | BLEU-4 | METEOR | ROUGE-L | CIDEr | Avg Lat (s) | Max VRAM (GB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| `zeroshot_ft` | `free_text` | 48 | N/A | N/A | N/A | N/A | 0.0157 | N/A | 0.1712 | 0.0001 | 19.113 | 2.383 |
| `zeroshot_json` | `json` | 48 | 1.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.5641 | 0.0 | N/A | 0.0675 | 0.0 | 18.512 | 2.413 |
| `ep1` (`checkpoint-267`) | `json` | 48 | 1.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.8148 | 0.2934 | N/A | 0.4417 | 0.0803 | 60.464 | 2.592 |
| `ep2` (`checkpoint-534`) | `json` | 48 | 0.9375 | 0.0 / 0.0 | 0.0 / 0.0 | 0.8472 | 0.2704 | N/A | 0.4292 | 0.0583 | 87.382 | 2.600 |
| `ep3` (`final_adapter`) | `json` | 48 | 0.9167 | 0.0 / 0.0 | 0.0 / 0.0 | 0.8472 | 0.2721 | N/A | 0.4302 | 0.0731 | 55.534 | 2.624 |

### 25-Clip Mixed-Phase Smoke Check (`outputs/smoke_multiphase/`)
Source: [results/smoke_25_summary.md](results/smoke_25_summary.md).

| Run | Mode | Clips | JSON Valid | Stance Acc / Macro-F1 | Type Acc / Macro-F1 | Obj F1 | BLEU-4 | METEOR | ROUGE-L | CIDEr | Avg Lat (s) | Max VRAM (GB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `zeroshot_json` | `json` | 25 | 1.0 | 0.52 / 0.3026 | 0.0 / 0.0 | 0.6000 | 0.0 | 0.0470 | 0.0826 | 0.0 | 13.467 | 2.433 |
| `ep1_ckpt267` | `json` | 25 | 1.0 | 0.56 / 0.2393 | 0.32 / 0.1212 | 0.8537 | 0.2214 | 0.3460 | 0.3612 | 0.1723 | 51.683 | 2.616 |

- **`ep1_ckpt267` predicted distributions (25 clips):** `stance = {'supports': 25}`, `incident_type = {'pedestrian_vehicle_conflict': 25}`.

## 5. Key Findings & Drivers for Next Version
- **Overfitting after Epoch 1:** `eval_loss` degraded every epoch (`0.4694 -> 0.6147 -> 0.7796`), and Epochs 2–3 suffered `512`-token JSON truncation failures (`3` invalid in Ep 2, `4` invalid in Ep 3).
- **Majority-Class Collapse:** Even at the best `eval_loss` (`checkpoint-267`), the model predicted `supports` + `pedestrian_vehicle_conflict` on `25/25` mixed-phase clips and hallucinated pedestrians on `not_visible` camera views—dropping Stance Macro-F1 (`0.2393`) below Zero-Shot (`0.3026`).
- **Driver for v2:** Rebalance `train.jsonl` across `(stance, incident_type)` buckets, lower the learning rate (`5e-5`), increase `lora_dropout` (`0.1`), add `weight_decay` (`0.01`), and enable `load_best_model_at_end=True`.
