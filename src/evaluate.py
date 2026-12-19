"""Evaluation, comparison tables (H2 & LoRA ablation), and error analysis for EVI-VLA."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.schema import SharedEvidenceRecord


def load_ground_truth(val_jsonl: Path) -> tuple[dict[tuple[str, str], dict[str, Any]], bool]:
    """Load ground truth SharedEvidenceRecord dicts keyed by (incident_id, camera_id)."""
    gt_map: dict[tuple[str, str], dict[str, Any]] = {}
    has_vqa = False
    with open(val_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            sample = json.loads(line)
            if "vqa" in sample or "vqa_pairs" in sample:
                has_vqa = True
            gt_rec = json.loads(sample["messages"][-1]["content"])
            gt_rec["view"] = sample.get("view", "")
            key = (gt_rec["incident_id"], gt_rec["camera_id"])
            gt_map[key] = gt_rec
    return gt_map, has_vqa


def compute_caption_metrics(
    refs: list[str], hyps: list[str]
) -> dict[str, float | str]:
    """Compute BLEU-4, METEOR, ROUGE-L, and CIDEr without crashing on missing packages."""
    results: dict[str, float | str] = {
        "bleu4": "N/A",
        "meteor": "N/A",
        "rouge_l": "N/A",
        "cider": "N/A",
    }
    if not refs or not hyps:
        return results

    # BLEU-4 (nltk)
    try:
        from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu

        ref_tok = [[r.lower().split()] for r in refs]
        hyp_tok = [h.lower().split() for h in hyps]
        results["bleu4"] = round(
            float(corpus_bleu(ref_tok, hyp_tok, smoothing_function=SmoothingFunction().method1)),
            4,
        )
    except ImportError:
        results["bleu4"] = "N/A (missing nltk)"
    except Exception:
        results["bleu4"] = "N/A"

    # ROUGE-L (rouge_score)
    try:
        from rouge_score import rouge_scorer

        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        scores = [scorer.score(r, h)["rougeL"].fmeasure for r, h in zip(refs, hyps)]
        results["rouge_l"] = round(sum(scores) / len(scores), 4)
    except ImportError:
        results["rouge_l"] = "N/A (missing rouge_score)"
    except Exception:
        results["rouge_l"] = "N/A"

    # CIDEr (pycocoevalcap)
    try:
        from pycocoevalcap.cider.cider import Cider

        gts = {i: [r] for i, r in enumerate(refs)}
        res = {i: [h] for i, h in enumerate(hyps)}
        cider_score, _ = Cider().compute_score(gts, res)
        results["cider"] = round(float(cider_score), 4)
    except ImportError:
        results["cider"] = "N/A (missing pycocoevalcap)"
    except Exception:
        results["cider"] = "N/A"

    # METEOR (nltk wordnet or pycocoevalcap)
    try:
        from nltk.translate.meteor_score import meteor_score

        m_scores = [meteor_score([r.lower().split()], h.lower().split()) for r, h in zip(refs, hyps)]
        results["meteor"] = round(sum(m_scores) / len(m_scores), 4)
    except LookupError:
        results["meteor"] = "N/A (missing nltk wordnet corpus)"
    except ImportError:
        results["meteor"] = "N/A (missing nltk)"
    except Exception:
        results["meteor"] = "N/A"

    return results


def _prf_metrics(y_true: list[str], y_pred: list[str]) -> dict[str, float]:
    """Compute exact-match accuracy and macro/weighted P/R/F1."""
    if not y_true:
        return {"acc": 0.0, "macro_p": 0.0, "macro_r": 0.0, "macro_f1": 0.0, "weighted_f1": 0.0}
    acc = float(accuracy_score(y_true, y_pred))
    mp, mr, mf1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    _, _, wf1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    return {
        "acc": round(acc, 4),
        "macro_p": round(float(mp), 4),
        "macro_r": round(float(mr), 4),
        "macro_f1": round(float(mf1), 4),
        "weighted_f1": round(float(wf1), 4),
    }


def _object_class_f1(gt_objs: list[dict[str, Any]], pred_objs: list[dict[str, Any]]) -> tuple[int, int, int]:
    """Return (tp, fp, fn) based on object class multiset overlap per clip."""
    gt_classes = [str(o.get("class", "")).lower() for o in gt_objs]
    pred_classes = [str(o.get("class", "")).lower() for o in pred_objs]
    tp = 0
    remaining = list(gt_classes)
    for c in pred_classes:
        if c in remaining:
            tp += 1
            remaining.remove(c)
    fp = len(pred_classes) - tp
    fn = len(gt_classes) - tp
    return tp, fp, fn


def evaluate_run(
    label: str,
    pred_path: Path,
    gt_map: dict[tuple[str, str], dict[str, Any]],
    has_vqa: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Score one prediction JSON file and collect success/failure samples."""
    data = json.loads(pred_path.read_text(encoding="utf-8"))
    recs = data.get("results", [])
    mode = data.get("mode", "unknown")

    refs, hyps = [], []
    y_true_stance, y_pred_stance = [], []
    y_true_type, y_pred_type = [], []
    obj_tp = obj_fp = obj_fn = 0
    valid_count = 0
    matched = 0

    successes: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for r in recs:
        key = (r.get("incident_id", ""), r.get("camera_id", ""))
        gt = gt_map.get(key)
        if gt is None:
            continue
        matched += 1

        if mode == "free_text":
            hyp_text = (r.get("output_text") or "").strip()
            refs.append(gt["observation"])
            hyps.append(hyp_text)
            continue

        # JSON mode: validate against SharedEvidenceRecord schema
        raw_rec = r.get("record")
        is_schema_valid = False
        if raw_rec is not None:
            try:
                SharedEvidenceRecord.model_validate(raw_rec)
                is_schema_valid = True
            except ValidationError:
                is_schema_valid = False

        if is_schema_valid:
            valid_count += 1
            pred_obs = (raw_rec.get("observation") or "").strip()
            refs.append(gt["observation"])
            hyps.append(pred_obs)

            p_stance = raw_rec["stance"]
            p_type = raw_rec["incident_type"]
            y_true_stance.append(gt["stance"])
            y_pred_stance.append(p_stance)
            y_true_type.append(gt["incident_type"])
            y_pred_type.append(p_type)

            tp, fp, fn = _object_class_f1(gt.get("objects", []), raw_rec.get("objects", []))
            obj_tp += tp
            obj_fp += fp
            obj_fn += fn

            reasons = []
            if p_stance == "not_visible" and gt["stance"] != "not_visible":
                reasons.append("false_abstention_not_visible")
            elif p_stance != gt["stance"]:
                reasons.append(f"stance_mismatch(gt={gt['stance']}, pred={p_stance})")
            if p_type != gt["incident_type"]:
                reasons.append(f"incident_type_mismatch(gt={gt['incident_type']}, pred={p_type})")

            entry = {
                "run": label,
                "incident_id": key[0],
                "camera_id": key[1],
                "view": r.get("view", gt.get("view", "")),
                "ground_truth": gt,
                "prediction": raw_rec,
            }
            if not reasons:
                successes.append(entry)
            else:
                entry["failure_reason"] = "; ".join(reasons)
                failures.append(entry)
        else:
            failures.append(
                {
                    "run": label,
                    "incident_id": key[0],
                    "camera_id": key[1],
                    "view": r.get("view", gt.get("view", "")),
                    "ground_truth": gt,
                    "prediction": r.get("raw_output"),
                    "failure_reason": f"invalid_json_schema: {r.get('error')}",
                }
            )

    lats = [r["latency_sec"] for r in recs if "latency_sec" in r]
    vrams = [r["peak_vram_gb"] for r in recs if "peak_vram_gb" in r]
    cap_metrics = compute_caption_metrics(refs, hyps)

    obj_p = obj_tp / (obj_tp + obj_fp) if (obj_tp + obj_fp) > 0 else 0.0
    obj_r = obj_tp / (obj_tp + obj_fn) if (obj_tp + obj_fn) > 0 else 0.0
    obj_f1 = (2 * obj_p * obj_r / (obj_p + obj_r)) if (obj_p + obj_r) > 0 else 0.0

    summary: dict[str, Any] = {
        "label": label,
        "file": pred_path.as_posix(),
        "mode": mode,
        "num_clips": len(recs),
        "matched_gt": matched,
        "vqa_accuracy": "N/A — no separate VQA QA field in val.jsonl" if not has_vqa else "computed",
        "json_validity_rate": round(valid_count / matched, 4) if (mode == "json" and matched) else "N/A",
        "caption_metrics": cap_metrics,
        "stance_metrics": _prf_metrics(y_true_stance, y_pred_stance) if mode == "json" else "N/A",
        "incident_type_metrics": _prf_metrics(y_true_type, y_pred_type) if mode == "json" else "N/A",
        "objects_metrics": (
            {"precision": round(obj_p, 4), "recall": round(obj_r, 4), "f1": round(obj_f1, 4)}
            if mode == "json"
            else "N/A"
        ),
        "latency_sec": {
            "avg": round(sum(lats) / len(lats), 3) if lats else 0.0,
            "min": round(min(lats), 3) if lats else 0.0,
            "max": round(max(lats), 3) if lats else 0.0,
        },
        "max_peak_vram_gb": round(max(vrams), 3) if vrams else 0.0,
    }
    return summary, successes, failures


def render_markdown(results: list[dict[str, Any]]) -> str:
    """Render side-by-side Markdown comparison tables for H2 and LoRA ablations."""
    lines = [
        "# EVI-VLA Phase 5 Evaluation Summary",
        "",
        "- **VQA Accuracy**: `N/A — no separate VQA QA field in val.jsonl` (reported `stance` and `incident_type` exact-match accuracy & F1 instead).",
        "",
        "## All Evaluated Runs",
        "",
        "| Run | Mode | Clips | JSON Valid | Stance Acc / Macro-F1 | Type Acc / Macro-F1 | Obj F1 | BLEU-4 | METEOR | ROUGE-L | CIDEr | Avg Lat (s) | Max VRAM (GB) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        cm = r["caption_metrics"]
        sm = r["stance_metrics"]
        tm = r["incident_type_metrics"]
        om = r["objects_metrics"]
        s_str = f"{sm['acc']} / {sm['macro_f1']}" if isinstance(sm, dict) else "N/A"
        t_str = f"{tm['acc']} / {tm['macro_f1']}" if isinstance(tm, dict) else "N/A"
        o_str = f"{om['f1']}" if isinstance(om, dict) else "N/A"
        lines.append(
            f"| {r['label']} | {r['mode']} | {r['num_clips']} | {r['json_validity_rate']} | "
            f"{s_str} | {t_str} | {o_str} | {cm['bleu4']} | {cm['meteor']} | {cm['rouge_l']} | "
            f"{cm['cider']} | {r['latency_sec']['avg']} | {r['max_peak_vram_gb']} |"
        )
    return "\n".join(lines) + "\n"


def parse_input_arg(item: str) -> tuple[str, Path]:
    if "=" in item:
        label, path_str = item.split("=", 1)
        return label.strip(), Path(path_str.strip())
    p = Path(item)
    return p.stem, p


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate EVI-VLA VLM predictions against val.jsonl")
    parser.add_argument("--val_jsonl", type=str, default="data/colab_pack/val.jsonl")
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="Prediction JSON files as path or label=path",
    )
    parser.add_argument("--output_md", type=str, default="outputs/eval_summary.md")
    parser.add_argument("--output_json", type=str, default="outputs/eval_results.json")
    parser.add_argument("--error_analysis_path", type=str, default="outputs/error_analysis.json")
    parser.add_argument("--export_errors", action="store_true", help="Export up to 20 success & 20 failure examples")
    args = parser.parse_args()

    gt_map, has_vqa = load_ground_truth(Path(args.val_jsonl))
    all_summaries: list[dict[str, Any]] = []
    all_successes: list[dict[str, Any]] = []
    all_failures: list[dict[str, Any]] = []

    for item in args.inputs:
        label, p = parse_input_arg(item)
        summary, succ, fail = evaluate_run(label, p, gt_map, has_vqa)
        all_summaries.append(summary)
        all_successes.extend(succ)
        all_failures.extend(fail)

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"runs": all_summaries}, indent=2), encoding="utf-8")

    md_text = render_markdown(all_summaries)
    out_md = Path(args.output_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md_text, encoding="utf-8")

    if args.export_errors or args.error_analysis_path:
        err_path = Path(args.error_analysis_path)
        err_path.parent.mkdir(parents=True, exist_ok=True)
        err_payload = {
            "num_success_sampled": min(20, len(all_successes)),
            "num_failure_sampled": min(20, len(all_failures)),
            "total_success": len(all_successes),
            "total_failure": len(all_failures),
            "success_examples": all_successes[:20],
            "failure_examples": all_failures[:20],
        }
        err_path.write_text(json.dumps(err_payload, indent=2), encoding="utf-8")

    print(md_text)
    print(f"Saved JSON results to {out_json}, summary to {out_md}, errors to {args.error_analysis_path}")


if __name__ == "__main__":
    main()
