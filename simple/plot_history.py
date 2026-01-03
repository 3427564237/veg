"""Plot training curves from simple/model_tf2_mat/history.json.

Usage:
  python3 -m simple.plot_history --history simple/model_tf2_mat/history.json

Outputs:
  - simple/model_tf2_mat/history.png

This is intentionally minimal and has no TensorFlow dependency.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plot loss/accuracy curves from history.json")
    p.add_argument(
        "--history",
        type=Path,
        default=Path(__file__).resolve().parent / "model_tf2_mat" / "history.json",
        help="Path to history.json",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output PNG path (default: same folder as history.json / history.png)",
    )
    return p.parse_args()


def _load_history(path: Path) -> dict[str, list[float]]:
    obj: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, list[float]] = {}
    for k, v in obj.items():
        if isinstance(v, list) and v and all(isinstance(x, (int, float)) for x in v):
            out[k] = [float(x) for x in v]
    return out


def _best_epoch(history: dict[str, list[float]]) -> dict[str, int] | None:
    # Return 1-based epochs.
    if not history:
        return None
    best: dict[str, int] = {}

    if "val_loss" in history and history["val_loss"]:
        best["min_val_loss"] = int(min(range(len(history["val_loss"])), key=lambda i: history["val_loss"][i])) + 1
    if "val_accuracy" in history and history["val_accuracy"]:
        best["max_val_accuracy"] = int(max(range(len(history["val_accuracy"])), key=lambda i: history["val_accuracy"][i])) + 1
    return best or None


def main() -> None:
    args = parse_args()
    if not args.history.is_file():
        raise FileNotFoundError(f"history.json not found: {args.history}")

    history = _load_history(args.history)
    out_path = args.out if args.out is not None else (args.history.parent / "history.png")

    try:
        import matplotlib.pyplot as plt
    except Exception as e:  # pragma: no cover
        raise RuntimeError("matplotlib is required. Install via: python3 -m pip install matplotlib") from e

    epochs = None
    # Choose a canonical length.
    for k in ("loss", "accuracy", "val_loss", "val_accuracy"):
        if k in history:
            epochs = list(range(1, len(history[k]) + 1))
            break
    if epochs is None:
        raise ValueError(f"No plottable metrics found in {args.history}")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=150)

    # Loss
    ax = axes[0]
    if "loss" in history:
        ax.plot(epochs, history["loss"], label="train")
    if "val_loss" in history:
        ax.plot(epochs, history["val_loss"], label="val")
    ax.set_title("Loss")
    ax.set_xlabel("Epoch")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Accuracy
    ax = axes[1]
    if "accuracy" in history:
        ax.plot(epochs, history["accuracy"], label="train")
    if "val_accuracy" in history:
        ax.plot(epochs, history["val_accuracy"], label="val")
    ax.set_title("Accuracy")
    ax.set_xlabel("Epoch")
    ax.grid(True, alpha=0.3)
    ax.legend()

    best = _best_epoch(history)
    if best:
        fig.suptitle(
            "  ".join([f"{k}: epoch {v}" for k, v in best.items()]),
            fontsize=9,
        )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    print(f"Saved plot: {out_path}")


if __name__ == "__main__":
    main()
