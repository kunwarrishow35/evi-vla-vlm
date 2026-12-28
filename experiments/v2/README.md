# Experiment v2: Balanced & Regularized 2-Epoch QLoRA

## 1. Objective & Hypothesis
Eliminate v1's majority-class collapse (`supports` + `pedestrian_vehicle_conflict` on 100% of clips) by rebalancing the training dataset across `(stance, incident_type)` buckets and adding stronger regularization (`lr=5e-5`, `lora_dropout=0.1`, `weight_decay=0.01`, `2` epochs).

## 2. Dataset & Split
- **Training set:** `data/colab_pack/train_v2_balanced.jsonl` (`1,639` clips, `seed=42`, `0` missing frames, `0` scenario overlap with `val.jsonl`):
  - Downsampled `('supports', 'pedestrian_vehicle_conflict')` from `1,161` to `360` round-robin across scenarios (prioritizing non-boilerplate descriptions).
  - Kept `('contradicts', 'no_incident')` (`387`) and `('supports', 'collision')` (`355`) at `1×`.
  - Upsampled `('not_visible', 'pedestrian_vehicle_conflict')` `2×` (`147 -> 294`), `('not_visible', 'no_incident')` `3×` (`41 -> 123`), and `('supports', 'near_miss')` `3×` (`40 -> 120`).
  - **Final `stance` balance:** `supports` `835` (`50.9%`), `not_visible` `417` (`25.4%`), `contradicts` `387` (`23.6%`).
  - **Final `incident_type` balance:** `pedestrian_vehicle_conflict` `654` (`39.9%`), `no_incident` `510` (`31.1%`), `collision` `355` (`21.7%`), `near_miss` `120` (`7.3%`).
- **Validation set:** `data/colab_pack/val.jsonl` (`1,050` clips), evaluated on the same 25-clip mixed-phase subset (`outputs/smoke_multiphase/val.jsonl` equivalents).
- **Artifacts:** [train_v2_balanced.yaml](train_v2_balanced.yaml), [validation.ipynb](validation.ipynb).

## 3. Training & Hardware Setup
- **Model & Quantization:** `Qwen/Qwen2.5-VL-3B-Instruct`, 4-bit NF4 (`float16` compute), frozen vision tower, `448x252` frames (`8` frames/phase).
- **QLoRA Hyperparameters:** `r=16`, `lora_alpha=32`, `lora_dropout=0.1`, `learning_rate=5e-5` (cosine), `weight_decay=0.01`, `warmup_steps=0.08`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=8`, `num_train_epochs=2` (`410` steps), `load_best_model_at_end=True` (`metric_for_best_model="eval_loss"`).
- **Eval Loss Progression:**
  - Epoch 1 (`checkpoint-205`): `eval_loss = 0.4922`
  - Epoch 2 (`checkpoint-410` / `final_adapter`): `eval_loss = 0.4858` (selected by `load_best_model_at_end=True`)
- **Evaluation Hardware:** Google Colab T4 (16 GB VRAM, `float16`).

## 4. Evaluation Results (25-Clip Mixed-Phase Subset)
Source: [results/v2_eval_summary.md](results/v2_eval_summary.md) | [results/v2_eval_results.json](results/v2_eval_results.json) | [results/v2_error_analysis.json](results/v2_error_analysis.json).

| Run | Mode | Clips | JSON Valid | Stance Acc / Macro-F1 | Type Acc / Macro-F1 | Obj F1 | BLEU-4 | METEOR | ROUGE-L | CIDEr | Avg Lat (s) | Max VRAM (GB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v2_ep1` (`checkpoint-205`) | `json` | 25 | 1.0 | **0.60 / 0.4507** | 0.32 / 0.1212 | 0.5909 | 0.0892 | **0.3959** | **0.4285** | **1.5633** | 33.763 | 2.591 |
| `v2_ep2` (`final_adapter`) | `json` | 25 | 1.0 | 0.36 / 0.2179 | 0.32 / 0.1212 | 0.5957 | 0.0008 | 0.2591 | 0.2930 | 1.2543 | 26.742 | 2.591 |

- **Predicted Distributions (25 clips):**
  - `v2_ep1`: `stance = {'not_visible': 18, 'supports': 7}`, `incident_type = {'pedestrian_vehicle_conflict': 25}` (`0` `contradicts`, `0` `collision`, `0` `near_miss`, `0` `no_incident`).
  - `v2_ep2`: `stance = {'not_visible': 24, 'supports': 1}`, `incident_type = {'pedestrian_vehicle_conflict': 25}`.

## 5. Key Findings & Drivers for Next Version
- **`eval_loss` vs. Downstream Macro-F1 Divergence:** Although `v2_ep2` had slightly lower `eval_loss` (`0.4858` vs. `0.4922`), `v2_ep1` was dramatically better downstream (`Stance Macro-F1 = 0.4507` vs. `0.2179`, `CIDEr = 1.5633` vs. `1.2543`, `METEOR = 0.3959` vs. `0.2591`). `v2_ep2` over-abstained (`24/25` `not_visible`).
- **Progress over v1:** `v2_ep1` broke v1's `supports`-only collapse (`Stance Macro-F1` improved from `0.2393` in v1 to `0.4507`, beating Zero-Shot's `0.3026`, with `100%` JSON validity and `0` truncations).
- **Remaining Gaps Driving v3:**
  1. `v2_ep1` still predicted `0` `contradicts` clips and `25/25` `pedestrian_vehicle_conflict` on `incident_type` (likely because `not_visible` upsampling + `contradicts`/`no_incident` visual similarity still confused the classifier).
  2. In `v3`, target balanced `incident_type` representation (`no_incident`, `collision`, `near_miss`, `conflict`) without over-upsampling `not_visible`, and evaluate/select checkpoints using downstream `stance` + `incident_type` Macro-F1 rather than `eval_loss` alone.
