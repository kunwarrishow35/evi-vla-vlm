# EVI-VLA Phase 4 Evaluation, Plotting & Export Runbook

## 1. Project & Checkpoint Quick Reference

- **Repository**: `https://github.com/kunwarrishow35/evi-vla-vlm` (public)
- **Python Environment**: `.venv\Scripts\python.exe` (Windows PowerShell)
- **Base Model**: `Qwen/Qwen2.5-VL-3B-Instruct`
- **Validation Pack**: `data/colab_pack/val.jsonl` (`1,050` clips, `48` distinct scenarios, `210` distinct `(scenario_id, camera_id)` pairs; frames under `data/colab_pack/frames/`). *Note: There is no `test.jsonl` in `data/colab_pack/`.*
- **Clean `checkpoints/` Layout (`458.19 MB` total)**:
  - `checkpoints/checkpoint-267/` — Epoch 1, `eval_loss = 0.4694` (**primary candidate**)
  - `checkpoints/checkpoint-534/` — Epoch 2, `eval_loss = 0.6147` (ablation)
  - `checkpoints/final_adapter/` — Epoch 3, `eval_loss = 0.7796` (ablation; byte-for-byte identical weights to `checkpoint-801`)
  - `checkpoints/trainer_state.json` — full 801-step training log
- **Existing 5-Clip Sanity Baselines (Hardware-Matched)**:
  - `outputs/zeroshot_sanity/` (local RTX 4050 6 GB)
  - `outputs/evi_vla_results/baseline/` (Colab L4)
- **Training Curve Visual**: `outputs/figures/training_curves.png`

---

## 2. Progress Checklist

- [x] 3-epoch QLoRA training completed (`801/801` steps)
- [x] Token/secret & weight integrity audits passed (`0` NaN/Inf, SHA-256 verified)
- [x] `checkpoints/` cleaned up (`1,463.07 MB` -> `458.19 MB`)
- [x] `.gitignore` hardened (`checkpoints/`, `outputs/`, `*.safetensors`, `*.pt`, `*.pth`, `*.bin`)
- [x] Phase 4/5 evaluation, plotting & export scripts built and CPU smoke-tested
- [x] `outputs/figures/training_curves.png` generated
- [ ] Download & verify NLTK `wordnet` / `omw-1.4` for METEOR
- [ ] Run 2-clip GPU smoke test on `checkpoints/checkpoint-267` (`outputs/eval_smoke/ep1_ckpt267_2clips.json`)
- [ ] Visually inspect `outputs/figures/training_curves.png`
- [ ] Git commit and push pending files (`.gitignore`, `scripts/plot_training_curves.py`, `src/inference_zeroshot.py`, `src/evaluate.py`, `src/export_evidence.py`, `EVAL_SCHEDULE.md`)
- [ ] Tier 1: 48-clip epoch ablation (`one_per_scenario`)
- [ ] Tier 2: 210-clip multi-camera evaluation (`one_per_scenario_camera`)
- [ ] Tier 3: Full 1,050-clip validation (`all`) + schema-validated evidence export (`outputs/evidence_records/`)
- [ ] Handoff `outputs/evidence_records/` to Ratnadip (fusion) and Arghyadeep (action gate)
- [ ] Mentor review with `training_curves.png`, ablation tables, and `error_analysis.json`
- [ ] Confirm Ratnadip revoked temporary GitHub token from Colab Cell 28 and disconnected Colab runtime

---

## 3. Runtime Estimates Table (Batch Size 1)

> **Note**: Timings below are approximate estimates based on measured zero-shot baselines (`~21.6s/clip` JSON and `~27.2s/clip` free-text on local RTX 4050 6 GB; `~13.8s/clip` JSON and `~18.9s/clip` free-text on Colab L4 23 GB). Actual fine-tuned speed will vary with output length and LoRA overhead.

| Stage | Scope | Local RTX 4050 (6 GB) | Colab L4 (23 GB) |
| :--- | :--- | :--- | :--- |
| **Step 0** | 2-clip GPU smoke test (`checkpoint-267`) | ~1.5–3 min *(assuming cached base weights)* | ~1 min |
| **Tier 1 (`eval_48`)** | 4 JSON runs: Zero-Shot + Ep 1–3 (`48` clips each) | ~69 min *(+ ~22 min if adding `zeroshot_free_text` for H2)* | ~44 min *(+ ~15 min if adding `zeroshot_free_text` for H2)* |
| **Tier 2 (`eval_210`)** | 2 JSON runs: Zero-Shot + winning epoch (`210` clips each) | ~2.5 hrs | ~1.6 hrs |
| **Tier 3 (`eval_full`)** | 1,050 clips, winning epoch JSON | ~6.3 hrs | ~4.0 hrs |

---

## 4. Step 0 — Pre-Flight & Git Sync (Run Once Locally)

### 4.1 Download NLTK WordNet Data & Verify METEOR
```powershell
.\.venv\Scripts\python.exe -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"
.\.venv\Scripts\python.exe -c "from nltk.translate.meteor_score import meteor_score; print('METEOR:', meteor_score([['a', 'pedestrian', 'walks', 'near', 'the', 'car']], ['a', 'person', 'walking', 'by', 'a', 'vehicle']))"
```

### 4.2 Run 2-Clip GPU Smoke Test (`checkpoints/checkpoint-267`) & Score
*(Note: Ensure `Qwen/Qwen2.5-VL-3B-Instruct` is cached locally first so `from_pretrained` does not stall on network I/O.)*
```powershell
.\.venv\Scripts\python.exe src/inference_zeroshot.py --data_dir data/colab_pack --split val --mode json --adapter_path checkpoints/checkpoint-267 --sample_strategy first --max_clips 2 --output_path outputs/eval_smoke/ep1_ckpt267_2clips.json
.\.venv\Scripts\python.exe src/evaluate.py --inputs ep1_smoke=outputs/eval_smoke/ep1_ckpt267_2clips.json --export_errors
```

### 4.3 Visual Check of Training Curves
```powershell
Invoke-Item outputs\figures\training_curves.png
```

### 4.4 Git Commit & Push Pending Files
```powershell
git add .gitignore scripts/plot_training_curves.py src/inference_zeroshot.py src/evaluate.py src/export_evidence.py EVAL_SCHEDULE.md
git status --short
git commit -m "Add Phase 5 plotting, adapter-aware inference, evaluation, and export runbook"
git push origin main
```

---

## 5. Tier 1 — 48-Clip Epoch Ablation (`one_per_scenario`)

Run all 5 evaluations (`zeroshot_free_text` is recommended for **Hypothesis H2: Free-Text vs. JSON**):

```powershell
# 1) Zero-Shot Free-Text (Hypothesis H2 baseline)
.\.venv\Scripts\python.exe src/inference_zeroshot.py --data_dir data/colab_pack --split val --mode free_text --sample_strategy one_per_scenario --output_path outputs/eval_48/zeroshot_free_text.json

# 2) Zero-Shot JSON
.\.venv\Scripts\python.exe src/inference_zeroshot.py --data_dir data/colab_pack --split val --mode json --sample_strategy one_per_scenario --output_path outputs/eval_48/zeroshot_json.json

# 3) Epoch 1 (checkpoint-267, eval_loss = 0.4694)
.\.venv\Scripts\python.exe src/inference_zeroshot.py --data_dir data/colab_pack --split val --mode json --adapter_path checkpoints/checkpoint-267 --sample_strategy one_per_scenario --output_path outputs/eval_48/ep1_ckpt267_json.json

# 4) Epoch 2 (checkpoint-534, eval_loss = 0.6147)
.\.venv\Scripts\python.exe src/inference_zeroshot.py --data_dir data/colab_pack --split val --mode json --adapter_path checkpoints/checkpoint-534 --sample_strategy one_per_scenario --output_path outputs/eval_48/ep2_ckpt534_json.json

# 5) Epoch 3 (final_adapter, eval_loss = 0.7796)
.\.venv\Scripts\python.exe src/inference_zeroshot.py --data_dir data/colab_pack --split val --mode json --adapter_path checkpoints/final_adapter --sample_strategy one_per_scenario --output_path outputs/eval_48/ep3_final_json.json
```

Score and archive Tier 1 results so Tier 2/Tier 3 do not overwrite them:
```powershell
.\.venv\Scripts\python.exe src/evaluate.py --inputs zeroshot_ft=outputs/eval_48/zeroshot_free_text.json zeroshot_json=outputs/eval_48/zeroshot_json.json ep1_ckpt267=outputs/eval_48/ep1_ckpt267_json.json ep2_ckpt534=outputs/eval_48/ep2_ckpt534_json.json ep3_final=outputs/eval_48/ep3_final_json.json --export_errors

New-Item -ItemType Directory -Force -Path outputs\eval_48 | Out-Null
Copy-Item outputs\eval_summary.md, outputs\eval_results.json, outputs\error_analysis.json -Destination outputs\eval_48\ -Force
```
*(Tip: `src/evaluate.py` also supports `--output_md`, `--output_json`, and `--error_analysis_path` directly.)*

> **Reading the Winner**: Compare `stance` Macro-F1, `incident_type` Macro-F1, `objects` F1, JSON schema validity rate, and captioning metrics (`BLEU-4`, `METEOR`, `ROUGE-L`, `CIDEr`) alongside `eval_loss`. Do **not** blindly assume Epoch 1 wins until Tier 1 finishes.

---

## 6. Tier 2 — 210-Clip Multi-Camera Evaluation (`one_per_scenario_camera`)

*(Defaulting to `checkpoints/checkpoint-267` below — swap `--adapter_path` to `checkpoints/checkpoint-534` or `checkpoints/final_adapter` if another epoch wins Tier 1.)*

```powershell
# Optional: Zero-Shot Free-Text for H2 on 210 clips
.\.venv\Scripts\python.exe src/inference_zeroshot.py --data_dir data/colab_pack --split val --mode free_text --sample_strategy one_per_scenario_camera --output_path outputs/eval_210/zeroshot_free_text.json

# Zero-Shot JSON
.\.venv\Scripts\python.exe src/inference_zeroshot.py --data_dir data/colab_pack --split val --mode json --sample_strategy one_per_scenario_camera --output_path outputs/eval_210/zeroshot_json.json

# Winning Adapter JSON (swap --adapter_path if Tier 1 selects another epoch)
.\.venv\Scripts\python.exe src/inference_zeroshot.py --data_dir data/colab_pack --split val --mode json --adapter_path checkpoints/checkpoint-267 --sample_strategy one_per_scenario_camera --output_path outputs/eval_210/winner_json.json

# Score & Archive
.\.venv\Scripts\python.exe src/evaluate.py --inputs zeroshot_ft=outputs/eval_210/zeroshot_free_text.json zeroshot_json=outputs/eval_210/zeroshot_json.json winner=outputs/eval_210/winner_json.json --export_errors
New-Item -ItemType Directory -Force -Path outputs\eval_210 | Out-Null
Copy-Item outputs\eval_summary.md, outputs\eval_results.json, outputs\error_analysis.json -Destination outputs\eval_210\ -Force
```

---

## 7. Tier 3 — Full 1,050-Clip Validation & Evidence Export (`all`)

*(Swap `--adapter_path` to `checkpoints/checkpoint-534` or `checkpoints/final_adapter` if another epoch wins Tier 1.)*

```powershell
# 1) Full 1,050-clip validation inference on winning adapter
.\.venv\Scripts\python.exe src/inference_zeroshot.py --data_dir data/colab_pack --split val --mode json --adapter_path checkpoints/checkpoint-267 --sample_strategy all --output_path outputs/eval_full/winner_val_json.json

# 2) Score & Archive
.\.venv\Scripts\python.exe src/evaluate.py --inputs winner_full=outputs/eval_full/winner_val_json.json --export_errors
New-Item -ItemType Directory -Force -Path outputs\eval_full | Out-Null
Copy-Item outputs\eval_summary.md, outputs\eval_results.json, outputs\error_analysis.json -Destination outputs\eval_full\ -Force

# 3) Export schema-validated JSONL + manifest (reuses saved predictions via --dry_run_from_preds — no second GPU pass)
.\.venv\Scripts\python.exe src/export_evidence.py --dry_run_from_preds outputs/eval_full/winner_val_json.json --output_dir outputs/evidence_records
```

- **Reuse Reminder**: `--dry_run_from_preds` validates and exports directly from `outputs/eval_full/winner_val_json.json` without running GPU inference a second time.
- **Team Handoff**: Share `outputs/evidence_records/` (schema-validated `SharedEvidenceRecord` JSONL + manifest JSON) with **Ratnadip** (multi-view evidence fusion) and **Arghyadeep** (VLA action gate).
- **Hardware Consistency**: Always pair Colab L4 runs with Colab L4 baselines (`outputs/evi_vla_results/baseline/`) and local RTX 4050 runs with local baselines (`outputs/zeroshot_sanity/`) when comparing latency and VRAM.

---

## 8. After Evaluation — Mentor Decision Notes

- **Materials for Mentor Review**:
  - `outputs/figures/training_curves.png` (showing Epoch 1 `eval_loss = 0.4694` vs. Epoch 2/3 overfitting)
  - Tier 1 (`outputs/eval_48/eval_summary.md`) epoch ablation table & Hypothesis H2 (`free_text` vs. `json`) comparison
  - Tier 2 (`outputs/eval_210/eval_summary.md`) and Tier 3 (`outputs/eval_full/eval_summary.md`) results
  - Qualitative success & failure cases from `error_analysis.json`
- **Candidate v2 Regularized QLoRA Changes (if a rerun is requested)**:
  - Set `load_best_model_at_end=True`, `metric_for_best_model="eval_loss"`, `greater_is_better=False`
  - Add light `weight_decay` (e.g., `0.01–0.1`)
  - Increase `lora_dropout` slightly (e.g., `0.1`)
  - Lower `learning_rate` or `lora_alpha`
  - Evaluate more frequently inside Epochs 1–2 (e.g., `eval_strategy="steps"`, `eval_steps=100`)
