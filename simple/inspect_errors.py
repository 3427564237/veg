"""Inspect misclassified / suspicious samples from a saved TF2 model.

Typical use (test set):
  python3 -u -m simple.inspect_errors \
    --model-dir /workspace/simple/best_model \
    --mat /workspace/try/test.mat \
    --out-dir /workspace/simple/best_model/errors_test \
    --save-images --max-save 200

Outputs:
  - report.csv: per-sample predictions (optionally filtered)
  - confusion_matrix.csv: rows=true, cols=pred counts
  - summary.json: per-class accuracy + top confusion pairs
  - (optional) images/*.png

This is intentionally lightweight and reuses helpers from simple.veg_tf2_mat.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import tensorflow as tf

from simple.veg_tf2_mat import (
    _loadmat,
    _pick_xy,
    _standardize_images,
    _standardize_labels,
    apply_label_mapping,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Inspect misclassified / noisy samples")
    p.add_argument("--model-dir", type=Path, required=True, help="Directory containing saved_model/ and labels.json")
    p.add_argument("--mat", type=Path, required=True, help="Path to .mat split (train/val/test)")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory")

    p.add_argument(
        "--mode",
        choices=["misclassified", "high_conf_wrong", "high_loss"],
        default="misclassified",
        help=(
            "Which samples to export: misclassified (wrong only), high_conf_wrong (wrong + conf>=threshold), "
            "high_loss (highest -log p_true; can include correct)."
        ),
    )
    p.add_argument("--min-confidence", type=float, default=0.90, help="For high_conf_wrong: min softmax confidence")
    p.add_argument("--top-k", type=int, default=500, help="Max rows in report (after filtering/sorting)")

    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--save-images", action="store_true", help="Save selected samples as PNG")
    p.add_argument("--max-save", type=int, default=200, help="Max PNGs to save")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    logits = logits.astype(np.float64, copy=False)
    logits = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(logits)
    return (exp / np.sum(exp, axis=-1, keepdims=True)).astype(np.float32)


def _maybe_normalize_uint8(x: np.ndarray) -> np.ndarray:
    # Matches veg_tf2_mat: cast float and divide by 255 if max looks like 0..255.
    x_f = x.astype(np.float32, copy=False)
    if float(np.max(x_f)) > 1.5:
        x_f = x_f / 255.0
    return x_f


def _ensure_rgb_uint8(img: np.ndarray) -> np.ndarray:
    # Input img expected float32 [0,1] or uint8 [0,255] with shape (H,W,C)
    if img.dtype != np.uint8:
        img2 = img
        if img2.dtype != np.float32:
            img2 = img2.astype(np.float32, copy=False)
        if float(np.max(img2)) <= 1.5:
            img2 = np.clip(img2 * 255.0, 0, 255)
        img2 = img2.astype(np.uint8)
    else:
        img2 = img

    if img2.ndim != 3:
        raise ValueError(f"Expected HWC image, got shape={img2.shape}")

    c = img2.shape[2]
    if c == 1:
        img2 = np.repeat(img2, 3, axis=2)
    elif c >= 3:
        img2 = img2[:, :, :3]
    return img2


def _save_png(path: Path, img_uint8_rgb: np.ndarray) -> None:
    # Prefer Pillow if present; otherwise fall back to matplotlib.
    try:
        from PIL import Image  # type: ignore

        Image.fromarray(img_uint8_rgb).save(path)
        return
    except Exception:
        pass

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(2, 2), dpi=120)
    plt.axis("off")
    plt.imshow(img_uint8_rgb)
    plt.tight_layout(pad=0)
    plt.savefig(path, bbox_inches="tight", pad_inches=0)
    plt.close()


def _confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n: int) -> np.ndarray:
    cm = np.zeros((n, n), dtype=np.int64)
    for t, p in zip(y_true.tolist(), y_pred.tolist()):
        cm[int(t), int(p)] += 1
    return cm


def _write_csv(path: Path, header: list[str], rows: Iterable[list[Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main() -> None:
    args = parse_args()
    tf.keras.utils.set_random_seed(args.seed)

    labels_path = args.model_dir / "labels.json"
    model_path = args.model_dir / "saved_model"
    if not labels_path.is_file():
        raise FileNotFoundError(f"labels.json not found: {labels_path}")
    if not model_path.is_dir():
        raise FileNotFoundError(f"saved_model dir not found: {model_path}")

    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    label_to_index = {int(k): int(v) for k, v in labels["label_to_index"].items()}
    index_to_class_name = labels.get("index_to_class_name")
    if isinstance(index_to_class_name, dict):
        idx_to_name = {int(k): str(v) for k, v in index_to_class_name.items()}
    else:
        idx_to_name = {i: str(i) for i in range(int(labels.get("num_classes", 0)))}

    mat = _loadmat(args.mat)
    x_raw, y_raw, xk, yk = _pick_xy(mat)
    x = _standardize_images(x_raw)
    y = _standardize_labels(y_raw, n_samples=x.shape[0])
    y = apply_label_mapping(y, label_to_index)

    n = x.shape[0]
    num_classes = int(labels.get("num_classes", len(set(label_to_index.values()))))

    model = tf.keras.models.load_model(model_path, compile=False)

    # Predict
    y_pred = np.empty((n,), dtype=np.int64)
    conf = np.empty((n,), dtype=np.float32)
    p_true = np.empty((n,), dtype=np.float32)

    for i in range(0, n, args.batch_size):
        xb = _maybe_normalize_uint8(x[i : i + args.batch_size])
        logits = model(tf.convert_to_tensor(xb), training=False).numpy()
        probs = _softmax_np(logits)
        pred = np.argmax(probs, axis=1).astype(np.int64)
        y_pred[i : i + len(pred)] = pred
        conf[i : i + len(pred)] = probs[np.arange(len(pred)), pred]
        yb = y[i : i + len(pred)]
        p_true[i : i + len(pred)] = probs[np.arange(len(pred)), yb]

    correct = (y_pred == y)
    loss = (-np.log(np.clip(p_true, 1e-8, 1.0))).astype(np.float32)

    # Select indices
    if args.mode == "misclassified":
        sel = np.where(~correct)[0]
        # sort by confidence desc (most confident wrong first)
        sel = sel[np.argsort(-conf[sel])]
    elif args.mode == "high_conf_wrong":
        sel = np.where((~correct) & (conf >= float(args.min_confidence)))[0]
        sel = sel[np.argsort(-conf[sel])]
    else:  # high_loss
        sel = np.argsort(-loss)

    sel = sel[: int(args.top_k)]

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Write confusion matrix over all samples
    cm = _confusion_matrix(y, y_pred, num_classes)
    cm_path = args.out_dir / "confusion_matrix.csv"
    cm_header = ["true\\pred"] + [idx_to_name.get(j, str(j)) for j in range(num_classes)]
    cm_rows = []
    for i_cls in range(num_classes):
        cm_rows.append([idx_to_name.get(i_cls, str(i_cls))] + cm[i_cls].tolist())
    _write_csv(cm_path, cm_header, cm_rows)

    # Summary
    per_class = {}
    top_pairs = []
    for i_cls in range(num_classes):
        total = int((y == i_cls).sum())
        ok = int(((y == i_cls) & (y_pred == i_cls)).sum())
        per_class[idx_to_name.get(i_cls, str(i_cls))] = {
            "total": total,
            "correct": ok,
            "acc": (ok / total) if total else None,
        }

    # top confusion pairs (exclude diagonal)
    for i_cls in range(num_classes):
        for j_cls in range(num_classes):
            if i_cls == j_cls:
                continue
            cnt = int(cm[i_cls, j_cls])
            if cnt:
                top_pairs.append(
                    {
                        "true": idx_to_name.get(i_cls, str(i_cls)),
                        "pred": idx_to_name.get(j_cls, str(j_cls)),
                        "count": cnt,
                    }
                )
    top_pairs.sort(key=lambda d: d["count"], reverse=True)

    summary = {
        "model_dir": str(args.model_dir),
        "mat": str(args.mat),
        "x_key": xk,
        "y_key": yk,
        "num_samples": int(n),
        "num_classes": int(num_classes),
        "overall_acc": float(correct.mean()),
        "mode": args.mode,
        "min_confidence": float(args.min_confidence),
        "top_k": int(args.top_k),
        "per_class": per_class,
        "top_confusions": top_pairs[:20],
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Per-sample report for selected indices
    report_path = args.out_dir / "report.csv"
    header = [
        "idx",
        "true_idx",
        "pred_idx",
        "true_name",
        "pred_name",
        "correct",
        "confidence",
        "p_true",
        "neg_log_p_true",
    ]

    rows = []
    for idx in sel.tolist():
        t = int(y[idx])
        p = int(y_pred[idx])
        rows.append(
            [
                idx,
                t,
                p,
                idx_to_name.get(t, str(t)),
                idx_to_name.get(p, str(p)),
                bool(correct[idx]),
                float(conf[idx]),
                float(p_true[idx]),
                float(loss[idx]),
            ]
        )
    _write_csv(report_path, header, rows)

    # Optional: save images for selected indices
    if args.save_images:
        img_dir = args.out_dir / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        to_save = sel[: int(args.max_save)]
        for idx in to_save.tolist():
            t = int(y[idx])
            p = int(y_pred[idx])
            fname = f"idx{idx:06d}_T-{idx_to_name.get(t,str(t))}_P-{idx_to_name.get(p,str(p))}_conf{conf[idx]:.3f}_loss{loss[idx]:.3f}.png"
            img = _ensure_rgb_uint8(_maybe_normalize_uint8(x[idx]))
            _save_png(img_dir / fname, img)

    print(f"Wrote: {report_path}")
    print(f"Wrote: {cm_path}")
    print(f"Wrote: {args.out_dir / 'summary.json'}")
    if args.save_images:
        print(f"Saved images to: {args.out_dir / 'images'}")


if __name__ == "__main__":
    main()
