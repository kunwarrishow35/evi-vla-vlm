"""Generate publication-ready training and validation curves from trainer_state.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_curves(trainer_state_path: Path, output_path: Path) -> None:
    """Plot train/eval loss, learning rate, and grad_norm from trainer_state.json."""
    state = json.loads(trainer_state_path.read_text(encoding="utf-8"))
    history = state.get("log_history", [])

    train_steps, train_loss, grad_norms, lrs = [], [], [], []
    eval_steps, eval_losses, eval_epochs = [], [], []

    for item in history:
        step = item.get("step")
        if "loss" in item and step is not None:
            train_steps.append(step)
            train_loss.append(item["loss"])
            grad_norms.append(item.get("grad_norm", 0.0))
            lrs.append(item.get("learning_rate", 0.0))
        if "eval_loss" in item and step is not None:
            eval_steps.append(step)
            eval_losses.append(item["eval_loss"])
            eval_epochs.append(item.get("epoch"))

    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 10,
        }
    )

    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True, gridspec_kw={"height_ratios": [2.0, 1.0, 1.0]})

    # Panel 1: Train Loss vs Eval Loss
    ax1 = axes[0]
    ax1.plot(train_steps, train_loss, label="Train Loss", color="#1f77b4", linewidth=1.8, alpha=0.9)
    ax1.plot(
        eval_steps,
        eval_losses,
        label="Validation Eval Loss",
        color="#d62728",
        marker="o",
        markersize=7,
        linewidth=2.2,
    )

    # Annotate Epoch 1, 2, 3 eval_loss points
    for idx, (st, ev, ep) in enumerate(zip(eval_steps, eval_losses, eval_epochs), start=1):
        tag = f"Epoch {int(round(ep)) if ep else idx}: {ev:.4f}"
        if idx == 1:
            tag += " (Best)"
        offset_y = 14 if idx != 1 else -18
        offset_x = -20 if idx == 3 else 0
        ax1.annotate(
            tag,
            xy=(st, ev),
            xytext=(offset_x, offset_y),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            fontweight="bold" if idx == 1 else "normal",
            color="#2ca02c" if idx == 1 else "#b22222",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#2ca02c" if idx == 1 else "#d62728", alpha=0.9),
            arrowprops=dict(arrowstyle="->", color="#555555", lw=0.8),
        )

    if eval_steps:
        ax1.axvline(eval_steps[0], color="#2ca02c", linestyle="--", alpha=0.45, linewidth=1.2, label="Overfitting onset (Epoch 1)")

    ax1.set_ylabel("Loss")
    ax1.set_title("Qwen2.5-VL-3B-Instruct QLoRA Training vs. Validation Loss (SynWTS)", fontsize=12, fontweight="bold")
    ax1.legend(loc="upper right", frameon=True)

    # Panel 2: Learning Rate Schedule
    ax2 = axes[1]
    ax2.plot(train_steps, lrs, color="#ff7f0e", linewidth=1.8, label="Learning Rate (Cosine)")
    ax2.set_ylabel("Learning Rate")
    ax2.ticklabel_format(axis="y", style="sci", scilimits=(-4, -4))
    ax2.legend(loc="upper right", frameon=True)

    # Panel 3: Gradient Norm
    ax3 = axes[2]
    ax3.plot(train_steps, grad_norms, color="#9467bd", linewidth=1.4, label="Gradient Norm")
    ax3.set_ylabel("Grad Norm")
    ax3.set_xlabel("Training Step (Global Step 0–801)")
    ax3.legend(loc="upper right", frameon=True)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved training curves plot to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot QLoRA training curves from trainer_state.json")
    parser.add_argument(
        "--trainer_state",
        type=str,
        default="checkpoints/trainer_state.json",
        help="Path to trainer_state.json",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/figures/training_curves.png",
        help="Output PNG path",
    )
    args = parser.parse_args()
    plot_curves(Path(args.trainer_state), Path(args.output))


if __name__ == "__main__":
    main()
