"""Reproducible Phase 1 diagnostic script writing experiments/v3/results/audit_report.json."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def summarize_dataset(path: Path) -> dict:
    lines = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    joint = Counter()
    scenarios = set()
    for s in lines:
        scenarios.add(s["scenario_id"])
        g = json.loads(s["messages"][-1]["content"])
        joint[f"{g['stance']}|{g['incident_type']}"] += 1
    return {"num_clips": len(lines), "num_scenarios": len(scenarios), "joint_counts": dict(sorted(joint.items())), "scenarios": scenarios}


def main() -> None:
    ds_info = {}
    for name, rel in (
        ("train", "data/colab_pack/train.jsonl"),
        ("train_v2", "data/colab_pack/train_v2_balanced.jsonl"),
        ("val", "data/colab_pack/val.jsonl"),
        ("smoke_25", "outputs/shared_eval_25/smoke_multiphase/val.jsonl"),
    ):
        p = PROJECT_ROOT / rel
        if p.is_file():
            ds_info[name] = summarize_dataset(p)

    leakage = {
        "train_val_overlap": len(ds_info["train"]["scenarios"] & ds_info["val"]["scenarios"]) if ("train" in ds_info and "val" in ds_info) else 0,
        "train_smoke25_overlap": len(ds_info["train"]["scenarios"] & ds_info["smoke_25"]["scenarios"]) if ("train" in ds_info and "smoke_25" in ds_info) else 0,
    }
    for v in ds_info.values():
        v.pop("scenarios", None)

    # Token budget ratio using local adapter tokenizer
    tok_dir = PROJECT_ROOT / "checkpoints/v2_balanced/final_adapter"
    token_budget = {}
    if tok_dir.is_dir() and "train_v2" in ds_info:
        tok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
        v2_rows = [json.loads(l) for l in (PROJECT_ROOT / "data/colab_pack/train_v2_balanced.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()][:400]
        tot, st_t, it_t, ob_t, obs_t = [], [], [], [], []
        for s in v2_rows:
            raw = s["messages"][-1]["content"]
            g = json.loads(raw)
            tot.append(len(tok.encode(raw, add_special_tokens=False)))
            st_t.append(len(tok.encode(g["stance"], add_special_tokens=False)))
            it_t.append(len(tok.encode(g["incident_type"], add_special_tokens=False)))
            ob_t.append(len(tok.encode(json.dumps(g["objects"]), add_special_tokens=False)))
            obs_t.append(len(tok.encode(g["observation"], add_special_tokens=False)))
        avg_t = sum(tot) / len(tot)
        token_budget = {
            "avg_total_tokens": round(avg_t, 2),
            "stance_pct": round(sum(st_t) * 100 / (len(tot) * avg_t), 2),
            "incident_type_pct": round(sum(it_t) * 100 / (len(tot) * avg_t), 2),
            "objects_pct": round(sum(ob_t) * 100 / (len(tot) * avg_t), 2),
            "observation_pct": round(sum(obs_t) * 100 / (len(tot) * avg_t), 2),
        }

    report = {"datasets": ds_info, "leakage": leakage, "token_budget": token_budget}
    out_p = PROJECT_ROOT / "experiments/v3/results/audit_report.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
