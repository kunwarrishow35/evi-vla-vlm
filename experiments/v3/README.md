# Experiment v3: Field-Weighted Multi-Task QLoRA + Decoupled Inference & Semantic Refiner

## 1. Hypothesis & Key Upgrades over v2
v2 broke v1's `supports`-only collapse (`v2_ep1` Stance Macro-F1 `0.4507`), but `stance` (`0.45%`) + `incident_type` (`0.94%`) received only **`1.39%`** of total causal-LM tokens, causing `incident_type` collapse (`25/25` `pedestrian_vehicle_conflict`) and `18/18` intra-clip contradictions (`not_visible` paired with active observations).

v3 introduces four targeted upgrades inside `experiments/v3/`:
1. **Field-Weighted Multi-Task SFT (`weighted_trainer.py`, `build_v3_dataset.py`):** Normalized per-token loss weights (`stance=6.0`, `incident_type=5.0`, `objects=2.0`, `observation=1.0`, `json_syntax=0.25`) + ~500 stratified auxiliary VQA rows (`uniform=1.0`), `1.25` epochs max (`lr=3e-5`), and sub-epoch checkpoints (`0.5, 0.75, 1.0, 1.25`).
2. **StateBridge Track Summaries + 40% Dropout (`visual_evidence.py`, `build_v3_dataset.py`):** Normalized actor presence/displacement summaries from `bbox_annotated` with `40%` training dropout and `--disable-tracks` evaluation toggle.
3. **Decoupled 2-Pass Inference with Prefix KV Caching (`decoupled_inference.py`):** Pass 1 caches the 8-frame vision prefix once per clip to score `stance` & `incident_type` log-probs; Pass 2 generates `observation` (`max_new_tokens=280`) conditioned on the locked labels.
4. **Training-Free Semantic Refiner (`semantic_refiner.py`):** Empirical relational compatibility + gap-safe Viterbi temporal decoding ($T^{\Delta \phi}$) + multi-camera consensus + StateBridge fact-locked repair (fit strictly on `train.jsonl`).

## 2. Architecture
```text
[8 Capped 448x252 Frames + Optional Track Summary]
          │
          ▼  (Prefix KV Cache — 1 visual forward pass)
[Pass 1: Calibrated Candidate Log-Probs (stance, incident_type) + objects]
          │
          ▼  (Training-free on train.jsonl priors)
[SemanticRefiner: Relational Compatibility + Gap-Safe Viterbi + Fact-Lock]
          │
          ▼  (Conditioned on locked labels, max_new_tokens=280)
[Pass 2: Fact-Grounded Observation -> SharedEvidenceRecord JSON]
```

## 3. Verification & Ablation Tracker
- **Offline Refiner Proof Gate (`v2_ep1_ckpt205.jsonl`):** see [results/offline_refiner_benchmark.md](results/offline_refiner_benchmark.md)
- **Phase 1 Audit Report:** see [results/audit_report.json](results/audit_report.json)
