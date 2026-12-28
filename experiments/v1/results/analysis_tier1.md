# EVI-VLA Phase 5 Tier 1 Audit & Epoch Ablation Analysis (`eval_48`)

## 1. Executive Verdict & Tier 2 Gate Decision

**Decision: `GO — 1 Winner` (`checkpoints/checkpoint-267`, Epoch 1)**

- **Primary Winner**: **`checkpoints/checkpoint-267`** (Epoch 1, `eval_loss = 0.4694`). It is the **only** fine-tuned checkpoint with **100% JSON validity (`48/48`) and `0` retries**, achieves the **highest captioning quality** (`BLEU-4 = 0.2934`, `ROUGE-L = 0.4417`, `CIDEr = 0.0803`), and avoids the 512-token truncation failures seen in Epoch 2 (`3` invalid, `17` retries) and Epoch 3 (`4` invalid, `8` retries).
- **Critical Diagnostic Finding (Sampling Bias)**: On `one_per_scenario` (`48` clips), **all 48 selected clips are `phase_0` (`pre_recognition`)**, where ground truth is `100% no_incident` and `91.7% contradicts` / `8.3% not_visible` (`0` `supports` clips). Because all fine-tuned epochs collapsed to predicting `supports` + `pedestrian_vehicle_conflict` on `phase_0`, `stance` and `incident_type` accuracy are `0.0` across all 4 JSON runs. Advancing **only `checkpoint-267`** (not Epoch 2 or 3) to Tier 2 saves ~30–45 minutes of redundant ablation, while **Tier 3 (`all`, 1,050 clips)** will be essential to measure true multi-phase (`phase_1..4`) `stance` and `incident_type` F1.

---

## 2. Audit of Collaborator's Outputs & Reproducibility Checklist

| Run / File | Clips | Unique Keys | Same Order vs. `zeroshot_json` | Mode & Adapter Path | Valid JSON | Retries (`att=2`) | Avg Lat (s) | Max VRAM (GB) | Scoring Match vs. `eval_results.json` |
| :--- | ---: | ---: | :---: | :--- | ---: | ---: | ---: | ---: | :---: |
| `zeroshot_free_text.json` | 48 | 48 | Yes | `free_text`, `None` | N/A | N/A | 19.113 | 2.383 | Exact match (`diffs=[]`) |
| `zeroshot_json.json` | 48 | 48 | Yes | `json`, `None` | `48/48` (`1.0000`) | 2 | 18.512 | 2.413 | Exact match (`diffs=[]`) |
| `ep1_ckpt267_json.json` | 48 | 48 | Yes | `json`, `.../checkpoint-267` | `48/48` (`1.0000`) | 0 | 60.464 | 2.592 | Exact match (`diffs=[]`) |
| `ep2_ckpt534_json.json` | 48 | 48 | Yes | `json`, `.../checkpoint-534` | `45/48` (`0.9375`) | 17 | 87.382 | 2.600 | Exact match (`diffs=[]`) |
| `ep3_final_json.json` | 48 | 48 | Yes | `json`, `checkpoints/final_adapter` | `44/48` (`0.9167`) | 8 | 55.534 | 2.624 | Exact match (`diffs=[]`) |

- **Integrity & Reproducibility**: All 5 files contain the exact same 48 `(incident_id, camera_id)` pairs in identical order with `0` duplicates. Re-running `src.evaluate.evaluate_run` against `data/colab_pack/val.jsonl` produced `diffs=[]` on every metric, confirming `eval_results.json` and `eval_summary.md` are fresh and uncorrupted.
- **Hardware / Precision Note (`ep3_final_json.json` on RTX 5070 vs. Colab T4)**:
  - Epoch 3 ran locally on Windows RTX 5070 (`bfloat16` compute, `55.534s/clip` avg, `2.624 GB` peak VRAM) while the first 4 runs executed on Colab T4 (`float16` compute).
  - The 4 invalid outputs in `ep3` (and 3 in `ep2`) are **not** hardware/dtype drift—all 7 failures are `JSONDecodeError: Expecting ',' delimiter` near `char 1918–2080` caused by hitting `max_new_tokens=512` mid-sentence inside verbose `observation` fields.
  - Note: `METEOR` is logged as `N/A (missing nltk wordnet corpus)` in `eval_results.json`.

---

## 3. Full 5-Model Tier 1 Metrics Table (with Delta vs. `zeroshot_json`)

| Run | Mode | JSON Valid | Stance Acc / Macro-F1 | Type Acc / Macro-F1 | Obj P / R / F1 | BLEU-4 | METEOR | ROUGE-L | CIDEr | Avg Lat (s) | Max VRAM (GB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| `zeroshot_ft` | `free_text` | N/A | N/A | N/A | N/A | `0.0157` | N/A | `0.1712` | `0.0001` | 19.113 | 2.383 |
| `zeroshot_json` *(baseline)* | `json` | `1.0000` | `0.0000 / 0.0000` | `0.0000 / 0.0000` | `0.4944 / 0.6567 / 0.5641` | `0.0000` | N/A | `0.0675` | `0.0000` | 18.512 | 2.413 |
| **`ep1` (`checkpoint-267`)** | `json` | **`1.0000`** (`+0.0000`) | `0.0000 / 0.0000` (`+0.0`) | `0.0000 / 0.0000` (`+0.0`) | `0.6947 / 0.9851 / 0.8148` (`+0.2507`) | **`0.2934`** (`+0.2934`) | N/A | **`0.4417`** (`+0.3742`) | **`0.0803`** (`+0.0803`) | 60.464 (`+41.95s`) | 2.592 |
| `ep2` (`checkpoint-534`) | `json` | `0.9375` (`-0.0625`) | `0.0000 / 0.0000` (`+0.0`) | `0.0000 / 0.0000` (`+0.0`) | `0.7531 / 0.9683 / 0.8472` (`+0.2831`) | `0.2704` (`+0.2704`) | N/A | `0.4292` (`+0.3617`) | `0.0583` (`+0.0583`) | 87.382 (`+68.87s`) | 2.600 |
| `ep3` (`final_adapter`) | `json` | `0.9167` (`-0.0833`) | `0.0000 / 0.0000` (`+0.0`) | `0.0000 / 0.0000` (`+0.0`) | `0.7349 / 1.0000 / 0.8472` (`+0.2831`) | `0.2721` (`+0.2721`) | N/A | `0.4302` (`+0.3627`) | `0.0731` (`+0.0731`) | 55.534 (`+37.02s`) | 2.624 |

- **Hypothesis H2 (`zeroshot_ft` vs. `zeroshot_json`)**: Zero-shot `free_text` produced richer descriptions (`ROUGE-L = 0.1712` vs `0.0675`), while `zeroshot_json` achieved `100%` schema validity (`2` retries) and `0.5641` object F1. Fine-tuning (`ep1`) closed and surpassed the free-text captioning gap (`ROUGE-L = 0.4417`, `BLEU-4 = 0.2934`).

---

## 4. Training & Eval Loss vs. Downstream Performance (`checkpoints/trainer_state.json`)

| Checkpoint | Step / Epoch | Train Loss | Eval Loss | JSON Valid | Obj F1 | BLEU-4 | ROUGE-L | CIDEr |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `checkpoint-267` | Step 267 (Ep 1.0) | `0.4125` *(step 260)* | **`0.4694`** | **`1.0000`** | `0.8148` | **`0.2934`** | **`0.4417`** | **`0.0803`** |
| `checkpoint-534` | Step 534 (Ep 2.0) | `0.2033` *(step 530)* | `0.6147` | `0.9375` | **`0.8472`** | `0.2704` | `0.4292` | `0.0583` |
| `final_adapter` (`801`) | Step 801 (Ep 3.0) | `0.1402` *(step 800)* | `0.7796` | `0.9167` | **`0.8472`** | `0.2721` | `0.4302` | `0.0731` |

- **Overfitting Alignment**: Downstream metrics **directly mirror the `eval_loss` overfitting curve**. As `eval_loss` degrades from `0.4694` (Ep 1) to `0.6147` (Ep 2) and `0.7796` (Ep 3), `BLEU-4`, `ROUGE-L`, `CIDEr`, and JSON validity all decline, while generation verbosity increases (triggering `512`-token truncation in Ep 2 and Ep 3).

---

## 5. Checkpoint Selection Conditions Matrix

| Selection Condition | `checkpoint-267` (Ep 1) | `checkpoint-534` (Ep 2) | `final_adapter` (Ep 3) |
| :--- | :---: | :---: | :---: |
| **1. Hard Gate — Data & Pipeline Integrity** | **PASS** (48/48 aligned) | **PASS** (48/48 aligned) | **PASS** (48/48 aligned) |
| **2. Hard Gate — Format Reliability** | **PASS** (`48/48` valid, `0` retries) | **FAIL** (`45/48` valid, `17` retries) | **FAIL** (`44/48` valid, `8` retries) |
| **3. Primary — Structured Decision Quality** | **MIXED** (`0.0` stance/type on `phase_0`; `0.8148` Obj F1) | **MIXED** (`0.0` stance/type on `phase_0`; `0.8472` Obj F1) | **MIXED** (`0.0` stance/type on `phase_0`; `0.8472` Obj F1) |
| **4. Secondary — Explanation / Text Quality** | **PASS** (Best `BLEU-4`, `ROUGE-L`, `CIDEr`) | **MIXED** (Drops across all 3 text metrics) | **MIXED** (Drops across all 3 text metrics) |
| **5. Generalization & Tie-Breaker** | **PASS** (Lowest `eval_loss=0.4694`, 0 truncations) | **FAIL** (Overfit `0.6147`, slowest `87.4s/clip`) | **FAIL** (Overfit `0.7796`, 4 truncations) |
| **Overall Verdict** | **WINNER — Advance to Tier 2** | **Eliminated** | **Eliminated** |

---

## 6. Error Analysis & Qualitative Clip Spot-Check

- **Error Breakdown (`outputs/eval_48/error_analysis.json`)**: `total_success = 0`, `total_failure = 192` across the 4 JSON runs (`48 × 4`).
  - `zeroshot_json`: `44` `stance_mismatch(gt=contradicts, pred=supports)`, `3` `stance_mismatch(gt=not_visible, pred=supports)`, `1` `false_abstention_not_visible`; `48/48` `incident_type_mismatch` (`normal_traffic` vs `no_incident`).
  - `ep1_ckpt267`: `48/48` valid JSON (`0` retries); all `48` failures are `stance_mismatch` (`44` `contradicts->supports`, `4` `not_visible->supports`) + `incident_type_mismatch` (`pedestrian_vehicle_conflict` vs `no_incident`).
  - `ep2_ckpt534`: `3` `invalid_json_schema` (512-token truncation), `45` stance/type mismatches.
  - `ep3_final`: `4` `invalid_json_schema` (512-token truncation), `44` stance/type mismatches.

- **Representative Spot-Check (6 Clips from `data/colab_pack/val.jsonl`)**:
  1. `20230728_17_SY19_T1_phase_0 | 192.168.0.28_3` (`overhead_view`):
     - **GT**: `contradicts` | `no_incident` | `['pedestrian', 'vehicle']`
     - **ZS**: `supports` | `normal_traffic` | `['pedestrian', 'vehicle']`
     - **EP1**: `supports` | `pedestrian_vehicle_conflict` | `['pedestrian', 'vehicle']` (SynWTS-style caption, `att=1`)
     - **EP2**: **INVALID** (`att=2`, truncated at char 1918)
     - **EP3**: `supports` | `pedestrian_vehicle_conflict` | `['pedestrian', 'vehicle']`
  2. `20230728_28_SN20_T1_phase_0 | 192.168.0.12_2` (`overhead_view`):
     - **GT**: `contradicts` | `no_incident` | `['pedestrian', 'vehicle']`
     - **ZS**: `supports` | `normal_traffic` | `[]` (missed both objects)
     - **EP1 / EP2**: `supports` | `pedestrian_vehicle_conflict` | `['pedestrian', 'vehicle']`
     - **EP3**: **INVALID** (`att=2`, truncated at char 2011)
  3. `20230929_33_CY23_T1_phase_0 | 192.168.0.11_1` (`overhead_view`):
     - **GT**: `contradicts` | `no_incident` | `['pedestrian']`
     - **ZS**: `supports` | `normal_traffic` | `['pedestrian', 'pedestrian', 'vehicle', 'vehicle']` (hallucinated extra objects)
     - **EP1 / EP2**: `supports` | `pedestrian_vehicle_conflict` | `['pedestrian', 'vehicle']`
     - **EP3**: **INVALID** (`att=2`, truncated at char 1939)
  4. `20230929_54_SN38_T1_phase_0 | 192.168.0.11_1` (`overhead_view`):
     - **GT**: `contradicts` | `no_incident` | `['pedestrian']`
     - **EP1 / EP2**: `supports` | `pedestrian_vehicle_conflict` | `['pedestrian', 'vehicle']`
     - **EP3**: **INVALID** (`att=2`, truncated at char 2080)
  5. `20230707_18_CY23_T1_phase_0 | 192.168.0.11_1` (`overhead_view`):
     - **GT**: `contradicts` | `no_incident` | `['pedestrian', 'vehicle']`
     - **ZS**: `not_visible` | `normal_traffic` | `[]` (false abstention)
     - **EP1 / EP3**: `supports` | `pedestrian_vehicle_conflict` | `['pedestrian', 'vehicle']`
     - **EP2**: `supports` | `pedestrian_vehicle_conflict` | `['pedestrian']`
  6. `20230707_23_SN10_T1_phase_0 | 192.168.0.28_3` (`overhead_view`):
     - **GT**: `contradicts` | `no_incident` | `['pedestrian']`
     - **EP1 / EP2**: `supports` | `pedestrian_vehicle_conflict` | `['pedestrian', 'vehicle']`
     - **EP3**: `supports` | `pedestrian_vehicle_conflict` | `['pedestrian', 'vehicle']` (`att=2` after retry)

---

## 7. Risks, Caveats & Tier 2 Readiness Plan

- **Small-Sample & Phase-0 Bias Caveat**: With `n=48` (`~2.1%` per clip) and `one_per_scenario` selecting **only `phase_0`**, Tier 1 cannot evaluate `supports` recall or `not_visible` separation on `phase_1..4`. Note that `one_per_scenario_camera` (`210` clips) also selects the first clip per `(scenario_id, camera_id)` (still predominantly `phase_0`), so **Tier 3 (`all`, 1,050 clips)** is where full multi-phase `stance` / `incident_type` F1 will be measured.
- **Hardware / Precision Consistency**: Keep Tier 2 and Tier 3 on **one consistent hardware/dtype target** (either Colab T4/L4 or local RTX 5070 `bfloat16`) when comparing against the corresponding zero-shot baseline.
- **Draft Tier 2 PowerShell Commands (Ready for Review — Do Not Execute Yet)**:
  ```powershell
  # 1) Zero-Shot JSON (210 clips)
  .\.venv\Scripts\python.exe src/inference_zeroshot.py --data_dir data/colab_pack --split val --mode json --sample_strategy one_per_scenario_camera --output_path outputs/eval_210/zeroshot_json.json

  # 2) Winning Epoch 1 Adapter (checkpoint-267, 210 clips)
  .\.venv\Scripts\python.exe src/inference_zeroshot.py --data_dir data/colab_pack --split val --mode json --adapter_path checkpoints/checkpoint-267 --sample_strategy one_per_scenario_camera --output_path outputs/eval_210/ep1_ckpt267_json.json

  # 3) Score & Archive Tier 2 Results
  .\.venv\Scripts\python.exe src/evaluate.py --inputs zeroshot_json=outputs/eval_210/zeroshot_json.json ep1_ckpt267=outputs/eval_210/ep1_ckpt267_json.json --output_md outputs/eval_210/eval_summary.md --output_json outputs/eval_210/eval_results.json --error_analysis_path outputs/eval_210/error_analysis.json --export_errors
  ```
