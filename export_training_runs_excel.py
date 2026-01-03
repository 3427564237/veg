"""Export training runs (params + results) to an Excel workbook.

This script scans known output directories (e.g. simple/model_tf2_mat_*)
that contain:
  - labels.json
  - history.json (optional)
  - saved_model/

It then computes:
  - epoch counts and best epochs from history.json
  - test loss/accuracy by loading the saved_model and evaluating on test.mat

Output:
    /workspace/training_runs_summary.xlsx (by default)

Usage:
    python3 export_training_runs_excel.py --out /workspace/training_runs_summary.xlsx
    python3 export_training_runs_excel.py --root /workspace/simple --pattern 'model_*'
    python3 export_training_runs_excel.py --skip-eval
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export training runs to Excel")
    p.add_argument(
        "--root",
        type=Path,
        default=Path("/workspace/simple"),
        help="Directory to scan for run subdirectories",
    )
    p.add_argument(
        "--pattern",
        type=str,
        default="model_*",
        help="Glob pattern under --root to treat as a run directory",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path("/workspace/training_runs_summary.xlsx"),
        help="Output .xlsx file",
    )
    p.add_argument(
        "--skip-eval",
        action="store_true",
        help="Skip loading/evaluating saved_model (faster, no TF needed)",
    )
    return p.parse_args()


def _safe_float(x: Any) -> float | None:
    if x is None:
        return None
    try:
        if isinstance(x, (np.generic,)):
            return float(x.item())
        return float(x)
    except Exception:
        return None


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _maybe_read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return _read_json(path)
    except Exception:
        return None


def _best_epoch_min(values: list[float]) -> int | None:
    if not values:
        return None
    return int(min(range(len(values)), key=lambda i: values[i])) + 1


def _best_epoch_max(values: list[float]) -> int | None:
    if not values:
        return None
    return int(max(range(len(values)), key=lambda i: values[i])) + 1


@dataclass
class RunRow:
    run_name: str
    out_dir: str
    train_mat: str | None
    val_mat: str | None
    test_mat: str | None
    epochs_max: int | None
    epochs_ran: int | None
    batch_size: int | None
    learning_rate: float | None
    l2: float | None
    dropout_rate: float | None
    conv_dropout_rate: float | None
    early_stop: bool | None
    early_stop_monitor: str | None
    early_stop_patience: int | None
    early_stop_min_delta: float | None
    lr_schedule: str | None
    reduce_lr_monitor: str | None
    reduce_lr_factor: float | None
    reduce_lr_patience: int | None
    reduce_lr_min: float | None
    best_epoch_val_acc: int | None
    best_epoch_val_loss: int | None
    final_train_acc: float | None
    final_val_acc: float | None
    final_train_loss: float | None
    final_val_loss: float | None
    test_loss: float | None
    test_accuracy: float | None
    notes: str | None


def _infer_run_name(dir_path: Path) -> str:
    return dir_path.name


def _load_history_metrics(history_path: Path) -> dict[str, list[float]]:
    raw = _read_json(history_path)
    out: dict[str, list[float]] = {}
    for k, v in raw.items():
        if isinstance(v, list):
            vals: list[float] = []
            for x in v:
                fx = _safe_float(x)
                if fx is None or (isinstance(fx, float) and (math.isnan(fx) or math.isinf(fx))):
                    continue
                vals.append(float(fx))
            out[k] = vals
    return out


def _maybe_get_last(history: dict[str, list[float]], key: str) -> float | None:
    vals = history.get(key)
    if not vals:
        return None
    return float(vals[-1])


def _maybe_get_best_epoch(history: dict[str, list[float]], key: str, *, mode: str) -> int | None:
    vals = history.get(key)
    if not vals:
        return None
    if mode == "min":
        return _best_epoch_min(vals)
    if mode == "max":
        return _best_epoch_max(vals)
    raise ValueError(mode)


def _evaluate_saved_model(labels_json: dict[str, Any], saved_model_dir: Path) -> tuple[float | None, float | None, str | None]:
    """Return (loss, accuracy, note)."""
    test_mat = labels_json.get("test_mat")
    if not test_mat:
        return None, None, "missing test_mat in labels.json"

    # Lazy imports so excel export still works even if TF isn't available.
    try:
        import tensorflow as tf
    except Exception as e:
        return None, None, f"tensorflow import failed: {e}"

    try:
        from simple import veg_tf2_mat as v
    except Exception as e:
        return None, None, f"cannot import simple.veg_tf2_mat helpers: {e}"

    try:
        model = tf.keras.models.load_model(saved_model_dir)
    except Exception as e:
        return None, None, f"load_model failed: {e}"

    try:
        test_mat_dict = v._loadmat(Path(test_mat))
        x_raw, y_raw, _, _ = v._pick_xy(test_mat_dict)
        x = v._standardize_images(x_raw)
        y = v._standardize_labels(y_raw, n_samples=x.shape[0])

        mapping = labels_json.get("label_to_index")
        if not isinstance(mapping, dict):
            return None, None, "missing label_to_index mapping"
        mapping_int = {int(k): int(vv) for k, vv in mapping.items()}
        y_mapped = v.apply_label_mapping(y, mapping_int)

        input_shape = labels_json.get("input_shape")
        if isinstance(input_shape, list) and len(input_shape) == 3:
            h, w, c = map(int, input_shape)
        else:
            # infer from x
            h, w, c = x.shape[1:]

        ds = tf.data.Dataset.from_tensor_slices((x, y_mapped))
        ds = (
            ds.map(lambda im, lab: v._preprocess_image_and_label(im, lab, input_shape=(h, w, c)), num_parallel_calls=tf.data.AUTOTUNE)
            .batch(64)
            .prefetch(tf.data.AUTOTUNE)
        )

        # Compile for evaluate; safe even if model was saved uncompiled.
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
            loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            metrics=["accuracy"],
        )
        res = model.evaluate(ds, return_dict=True, verbose=0)
        return _safe_float(res.get("loss")), _safe_float(res.get("accuracy")), None
    except Exception as e:
        return None, None, f"evaluate failed: {e}"


def _collect_run(dir_path: Path, *, skip_eval: bool, manual_notes: str | None = None) -> RunRow:
    labels_path = dir_path / "labels.json"
    history_path = dir_path / "history.json"
    args_path = dir_path / "args.json"
    saved_model_dir = dir_path / "saved_model"

    labels_json = _read_json(labels_path) if labels_path.is_file() else {}
    history = _load_history_metrics(history_path) if history_path.is_file() else {}

    # Hyper-params: prefer args.json (new runs); fallback to labels.json["hyperparams"] (older).
    hp: dict[str, Any] = {}
    args_json = _maybe_read_json(args_path)
    if isinstance(args_json, dict):
        hp = args_json
    else:
        hp2 = labels_json.get("hyperparams")
        if isinstance(hp2, dict):
            hp = hp2

    epochs_ran = None
    for k in ("loss", "accuracy", "val_loss", "val_accuracy", "lr"):
        if k in history and history[k]:
            epochs_ran = len(history[k])
            break

    test_loss, test_acc, eval_note = (None, None, None)
    if (not skip_eval) and saved_model_dir.is_dir() and labels_json:
        test_loss, test_acc, eval_note = _evaluate_saved_model(labels_json, saved_model_dir)

    notes = "; ".join([x for x in [manual_notes, eval_note] if x]) or None

    return RunRow(
        run_name=_infer_run_name(dir_path),
        out_dir=str(dir_path),
        train_mat=labels_json.get("train_mat"),
        val_mat=labels_json.get("val_mat"),
        test_mat=labels_json.get("test_mat"),
        epochs_max=hp.get("epochs"),
        epochs_ran=epochs_ran,
        batch_size=hp.get("batch_size"),
        learning_rate=_safe_float(hp.get("learning_rate")),
        l2=_safe_float(hp.get("l2")),
        dropout_rate=_safe_float(hp.get("dropout_rate")),
        conv_dropout_rate=_safe_float(hp.get("conv_dropout_rate")),
        early_stop=bool(hp.get("early_stop")) if "early_stop" in hp else None,
        early_stop_monitor=hp.get("early_stop_monitor"),
        early_stop_patience=hp.get("early_stop_patience"),
        early_stop_min_delta=_safe_float(hp.get("early_stop_min_delta")),
        lr_schedule=hp.get("lr_schedule"),
        reduce_lr_monitor=hp.get("reduce_lr_monitor"),
        reduce_lr_factor=_safe_float(hp.get("reduce_lr_factor")),
        reduce_lr_patience=hp.get("reduce_lr_patience"),
        reduce_lr_min=_safe_float(hp.get("reduce_lr_min")),
        best_epoch_val_acc=_maybe_get_best_epoch(history, "val_accuracy", mode="max"),
        best_epoch_val_loss=_maybe_get_best_epoch(history, "val_loss", mode="min"),
        final_train_acc=_maybe_get_last(history, "accuracy"),
        final_val_acc=_maybe_get_last(history, "val_accuracy"),
        final_train_loss=_maybe_get_last(history, "loss"),
        final_val_loss=_maybe_get_last(history, "val_loss"),
        test_loss=test_loss,
        test_accuracy=test_acc,
        notes=notes,
    )


def _write_excel(out_path: Path, rows: list[RunRow]) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    ws = wb.active
    ws.title = "runs"

    headers = [
        "run_name",
        "out_dir",
        "train_mat",
        "val_mat",
        "test_mat",
        "epochs_max",
        "epochs_ran",
        "batch_size",
        "learning_rate",
        "l2",
        "dropout_rate",
        "conv_dropout_rate",
        "early_stop",
        "early_stop_monitor",
        "early_stop_patience",
        "early_stop_min_delta",
        "lr_schedule",
        "reduce_lr_monitor",
        "reduce_lr_factor",
        "reduce_lr_patience",
        "reduce_lr_min",
        "best_epoch_val_acc",
        "best_epoch_val_loss",
        "final_train_acc",
        "final_val_acc",
        "final_train_loss",
        "final_val_loss",
        "test_accuracy",
        "test_loss",
        "notes",
    ]

    ws.append(headers)
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for r in rows:
        ws.append([
            r.run_name,
            r.out_dir,
            r.train_mat,
            r.val_mat,
            r.test_mat,
            r.epochs_max,
            r.epochs_ran,
            r.batch_size,
            r.learning_rate,
            r.l2,
            r.dropout_rate,
            r.conv_dropout_rate,
            r.early_stop,
            r.early_stop_monitor,
            r.early_stop_patience,
            r.early_stop_min_delta,
            r.lr_schedule,
            r.reduce_lr_monitor,
            r.reduce_lr_factor,
            r.reduce_lr_patience,
            r.reduce_lr_min,
            r.best_epoch_val_acc,
            r.best_epoch_val_loss,
            r.final_train_acc,
            r.final_val_acc,
            r.final_train_loss,
            r.final_val_loss,
            r.test_accuracy,
            r.test_loss,
            r.notes,
        ])

    # Basic formatting
    ws.freeze_panes = "A2"
    end_col = get_column_letter(len(headers))
    ws.auto_filter.ref = f"A1:{end_col}{len(rows) + 1}"

    # Set column widths (roughly)
    widths = {
        "A": 20,
        "B": 38,
        "C": 30,
        "D": 30,
        "E": 30,
        "AD": 40,
    }
    for col, w in widths.items():
        ws.column_dimensions[col].width = w

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)


def main() -> None:
    args = parse_args()

    root = args.root
    if not root.is_dir():
        raise FileNotFoundError(f"Root directory not found: {root}")

    # Auto-discover run directories.
    run_dirs = sorted([p for p in root.glob(args.pattern) if p.is_dir()])

    rows: list[RunRow] = []
    for d in run_dirs:
        if (d / "labels.json").is_file() or (d / "args.json").is_file() or (d / "history.json").is_file():
            rows.append(_collect_run(d, skip_eval=bool(args.skip_eval)))

    if not rows:
        raise RuntimeError(f"No runs found under {root} matching pattern {args.pattern!r}")

    # Sort by run_name for stable output.
    rows.sort(key=lambda r: r.run_name)

    _write_excel(args.out, rows)

    print(f"Wrote: {args.out} (rows={len(rows)})")


if __name__ == "__main__":
    main()
