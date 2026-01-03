"""TF2.x vegetable classifier from train.mat / test.mat (minimal, runnable).

This mirrors the TF1.x "simple" structure but uses tf.keras in TF2.

Expected .mat formats (common cases):
- SVHN-like: X shape (H, W, C, N), y shape (N, 1) or (N,)
- Or already in N-first: X shape (N, H, W, C)

The script will:
- Load mat files
- Auto-detect X/y keys (prefers X & y)
- Normalize images to [0, 1]
- Remap labels to 0..K-1 (saves mapping)
- Train + evaluate + save model

Example:
  python -m simple.veg_tf2_mat --epochs 3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf


def _summarize_split(name: str, x: np.ndarray, y: np.ndarray) -> None:
    y = np.asarray(y).reshape(-1)
    unique, counts = np.unique(y, return_counts=True)
    dist = {int(k): int(v) for k, v in zip(unique.tolist(), counts.tolist())}

    x_np = np.asarray(x)
    # Use float32 only for summary math; avoid copying huge arrays when possible.
    x_f = x_np.astype(np.float32, copy=False)
    x_min = float(np.min(x_f))
    x_max = float(np.max(x_f))
    x_mean = float(np.mean(x_f))
    x_std = float(np.std(x_f))

    print(
        f"Split[{name}]: N={x_np.shape[0]}, shape={tuple(x_np.shape[1:])}, "
        f"x_min={x_min:.3f}, x_max={x_max:.3f}, x_mean={x_mean:.3f}, x_std={x_std:.3f}, "
        f"class_dist={dist}"
    )


def _loadmat(path: Path) -> dict[str, Any]:
    try:
        from scipy.io import loadmat  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "Missing dependency: scipy. Install with: pip install scipy"
        ) from e

    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    data = loadmat(path)
    # strip matlab internals
    return {k: v for k, v in data.items() if not k.startswith("__")}


def _pick_xy(mat: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, str, str]:
    # Prefer canonical names.
    preferred_x = ["X", "x", "images", "image", "data"]
    preferred_y = ["y", "Y", "labels", "label", "target", "targets"]

    x_key = next((k for k in preferred_x if k in mat), None)
    y_key = next((k for k in preferred_y if k in mat), None)

    if x_key is None or y_key is None:
        # Fallback: pick first 4D array as X and first 1D/2D as y.
        arrays = [(k, v) for k, v in mat.items() if isinstance(v, np.ndarray)]
        if x_key is None:
            x_key = next((k for k, v in arrays if v.ndim == 4), None)
        if y_key is None:
            y_key = next((k for k, v in arrays if v.ndim in (1, 2) and v.size > 1), None)

    if x_key is None or y_key is None:
        keys = ", ".join(sorted(mat.keys()))
        raise ValueError(
            "Cannot detect X/y from mat file. "
            f"Available keys: {keys}. "
            "Expected keys like X/y or images/labels."
        )

    x = mat[x_key]
    y = mat[y_key]
    if not isinstance(x, np.ndarray) or not isinstance(y, np.ndarray):
        raise TypeError("Detected X/y are not numpy arrays")

    return x, y, x_key, y_key


def _standardize_images(x: np.ndarray) -> np.ndarray:
    # Common MATLAB layout: (H, W, C, N) -> (N, H, W, C)
    if x.ndim != 4:
        raise ValueError(f"Expected X to be 4D, got shape={x.shape}")

    # Heuristic: if last dim is the largest, it's likely N.
    # Works for typical (H,W,C,N) where N >> 3.
    if x.shape[-1] > 10 and x.shape[0] <= 256 and x.shape[1] <= 256 and x.shape[2] in (1, 3, 4):
        x = np.transpose(x, (3, 0, 1, 2))

    # If channels accidentally first, try to fix (C,H,W,N) or (C,H,W)
    # Keep it minimal: only handle obvious (C,H,W,N).
    if x.shape[1] in (1, 3, 4) and x.shape[-1] not in (1, 3, 4) and x.shape[0] > 1:
        # (N, C, H, W) -> (N, H, W, C)
        x = np.transpose(x, (0, 2, 3, 1))

    return x


def _extract_class_names(mat: dict[str, Any]) -> list[str] | None:
    arr = mat.get("class_names")
    if not isinstance(arr, np.ndarray):
        return None
    if arr.dtype != object:
        return None
    names: list[str] = []
    for v in arr.ravel().tolist():
        if isinstance(v, str):
            names.append(v)
        elif isinstance(v, np.ndarray):
            # Sometimes stored as array of chars/strings
            try:
                s = v.squeeze().tolist()
                if isinstance(s, str):
                    names.append(s)
                else:
                    names.append(str(s))
            except Exception:
                names.append(str(v))
        else:
            names.append(str(v))
    return names or None


def _preprocess_image_and_label(
    img: tf.Tensor, label: tf.Tensor, *, input_shape: tuple[int, int, int]
) -> tuple[tf.Tensor, tf.Tensor]:
    # Keep numpy X in uint8 to save RAM; cast+normalize here.
    img = tf.cast(img, tf.float32)
    # If source was already float in [0,1], dividing by 255 would be wrong.
    # Heuristic: if values look like 0..255 integers, normalize; else leave as-is.
    img_max = tf.reduce_max(img)
    img = tf.cond(img_max > 1.5, lambda: img / 255.0, lambda: img)
    img = tf.ensure_shape(img, (None, None, input_shape[2]))
    return img, label


def _looks_like_one_hot(a: np.ndarray, axis: int) -> bool:
    if not np.issubdtype(a.dtype, np.number):
        return False
    # In some datasets labels are uint8 0/1.
    if not np.all((a == 0) | (a == 1)):
        return False
    sums = a.sum(axis=axis)
    return np.all(sums == 1)


def _standardize_labels(y: np.ndarray, *, n_samples: int | None = None) -> np.ndarray:
    """Convert labels into shape (N,) int64.

    Supports common MATLAB-exported formats:
    - (N, 1) / (1, N)
    - (N, K) one-hot or multi-column (uses argmax for one-hot, else first column)
    - (K, N) one-hot (argmax over axis=0)
    """
    y = np.asarray(y)

    if y.ndim == 2:
        # Common: (N,1) or (1,N)
        if y.shape[1] == 1:
            y = y[:, 0]
        elif y.shape[0] == 1:
            y = y[0, :]
        elif n_samples is not None and y.shape[0] == n_samples:
            # (N,K)
            y_num = y.astype(np.int64, copy=False)
            if _looks_like_one_hot(y_num, axis=1):
                y = np.argmax(y_num, axis=1)
            else:
                y = y[:, 0]
        elif n_samples is not None and y.shape[1] == n_samples:
            # (K,N)
            y_num = y.astype(np.int64, copy=False)
            if _looks_like_one_hot(y_num, axis=0):
                y = np.argmax(y_num, axis=0)
            else:
                y = y[0, :]

    if y.ndim != 1:
        y = y.reshape(-1)

    # If still mismatched, try to rescue cases where it flattened from (N,K).
    if n_samples is not None and y.shape[0] != n_samples and y.size % n_samples == 0:
        k = y.size // n_samples
        y2 = y.reshape(n_samples, k)
        y2_num = y2.astype(np.int64, copy=False)
        if k > 1 and _looks_like_one_hot(y2_num, axis=1):
            y = np.argmax(y2_num, axis=1)
        else:
            y = y2[:, 0]

    return y.astype(np.int64, copy=False)


def remap_labels_to_zero_based(y: np.ndarray) -> tuple[np.ndarray, dict[int, int]]:
    unique = np.unique(y)
    unique_sorted = np.sort(unique)
    mapping = {int(label): int(i) for i, label in enumerate(unique_sorted.tolist())}
    y_mapped = np.vectorize(lambda v: mapping[int(v)], otypes=[np.int64])(y)
    return y_mapped.astype(np.int64), mapping


def apply_label_mapping(y: np.ndarray, mapping: dict[int, int]) -> np.ndarray:
    try:
        return np.vectorize(lambda v: mapping[int(v)], otypes=[np.int64])(y).astype(np.int64)
    except KeyError as e:
        raise ValueError(
            "Found label(s) not present in train set. "
            f"Train labels: {sorted(mapping.keys())}."
        ) from e


def stratified_split_indices(y: np.ndarray, val_ratio: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if not (0.0 < val_ratio < 1.0):
        raise ValueError("val_ratio must be in (0,1)")
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    train_idx: list[int] = []
    val_idx: list[int] = []
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        # Keep at least 1 sample per class in train when possible.
        if len(idx) < 2:
            n_val = 0
        else:
            n_val = int(round(len(idx) * val_ratio))
            n_val = max(1, min(len(idx) - 1, n_val))
        val_idx.extend(idx[:n_val].tolist())
        train_idx.extend(idx[n_val:].tolist())
    train_idx_arr = np.asarray(train_idx, dtype=np.int64)
    val_idx_arr = np.asarray(val_idx, dtype=np.int64)
    rng.shuffle(train_idx_arr)
    rng.shuffle(val_idx_arr)
    return train_idx_arr, val_idx_arr


def build_model(
    input_shape: tuple[int, int, int],
    num_classes: int,
    *,
    dropout_rate: float,
    conv_dropout_rate: float,
    l2: float,
) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=input_shape, name="images")

    x = inputs
    # Data already normalized to [0,1] in numpy; keep model minimal.

    reg = tf.keras.regularizers.l2(l2) if l2 and l2 > 0 else None

    x = tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu", kernel_regularizer=reg, name="conv1")(x)
    x = tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu", kernel_regularizer=reg, name="conv2")(x)
    x = tf.keras.layers.MaxPooling2D(pool_size=2, name="pool2")(x)
    if conv_dropout_rate and conv_dropout_rate > 0:
        x = tf.keras.layers.SpatialDropout2D(conv_dropout_rate, name="drop2")(x)

    x = tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu", kernel_regularizer=reg, name="conv3")(x)
    x = tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu", kernel_regularizer=reg, name="conv4")(x)
    x = tf.keras.layers.MaxPooling2D(pool_size=2, name="pool4")(x)
    if conv_dropout_rate and conv_dropout_rate > 0:
        x = tf.keras.layers.SpatialDropout2D(conv_dropout_rate, name="drop4")(x)

    x = tf.keras.layers.Flatten(name="flatten")(x)
    x = tf.keras.layers.Dense(128, activation="relu", kernel_regularizer=reg, name="fc1")(x)
    x = tf.keras.layers.Dropout(dropout_rate, name="dropout")(x)
    outputs = tf.keras.layers.Dense(num_classes, kernel_regularizer=reg, name="fc2_logits")(x)

    return tf.keras.Model(inputs=inputs, outputs=outputs, name="simple_veg_cnn")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Minimal TF2 classifier from train.mat/test.mat")
    repo_root = Path(__file__).resolve().parents[1]
    p.add_argument("--train-mat", type=Path, default=repo_root / "train.mat")
    p.add_argument(
        "--val-mat",
        type=Path,
        default=None,
        help="可选：验证集 mat 文件（如果不提供，可用 --val-split 从 train 中切一部分）",
    )
    p.add_argument("--test-mat", type=Path, default=repo_root / "test.mat")
    p.add_argument(
        "--val-split",
        type=float,
        default=0.1,
        help="当 --val-mat 未提供时，从训练集按比例切出验证集（默认 0.1，设为 0 表示不切）",
    )
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument(
        "--lr-schedule",
        choices=["none", "plateau"],
        default="plateau",
        help="学习率调度策略：none 或 plateau（ReduceLROnPlateau）",
    )
    p.add_argument(
        "--reduce-lr-monitor",
        type=str,
        default="val_loss",
        help="ReduceLROnPlateau: 监控指标（默认 val_loss；无验证集时会自动回退到 loss）",
    )
    p.add_argument(
        "--reduce-lr-factor",
        type=float,
        default=0.5,
        help="ReduceLROnPlateau: 学习率缩放因子（默认 0.5）",
    )
    p.add_argument(
        "--reduce-lr-patience",
        type=int,
        default=2,
        help="ReduceLROnPlateau: 指标多少个 epoch 不改善就降 LR（默认 2）",
    )
    p.add_argument(
        "--reduce-lr-min",
        type=float,
        default=1e-6,
        help="ReduceLROnPlateau: 最小学习率（默认 1e-6）",
    )
    p.add_argument("--dropout-rate", type=float, default=0.1)
    p.add_argument(
        "--conv-dropout-rate",
        type=float,
        default=0.1,
        help="卷积块的 SpatialDropout2D 比例（默认 0.1；设为 0 关闭）",
    )
    p.add_argument(
        "--l2",
        type=float,
        default=1e-4,
        help="L2 正则系数（默认 1e-4；设为 0 关闭）",
    )
    p.add_argument(
        "--label-smoothing",
        type=float,
        default=0.0,
        help="SparseCategoricalCrossentropy 的 label_smoothing（默认 0；常用 0.05~0.1）",
    )
    p.add_argument(
        "--augment",
        choices=["none", "basic"],
        default="none",
        help="训练集增广：none 或 basic（随机翻转+轻微色彩抖动；仅作用于训练集）",
    )
    p.add_argument(
        "--early-stop",
        action="store_true",
        help="启用 EarlyStopping（根据验证集或训练集指标早停）",
    )
    p.add_argument(
        "--early-stop-monitor",
        type=str,
        default="val_accuracy",
        help="EarlyStopping: 监控指标（默认 val_accuracy；无验证集时会自动回退到 accuracy）",
    )
    p.add_argument(
        "--early-stop-patience",
        type=int,
        default=5,
        help="EarlyStopping: 指标多少个 epoch 不改善就停止（默认 5）",
    )
    p.add_argument(
        "--early-stop-min-delta",
        type=float,
        default=0.0,
        help="EarlyStopping: 最小改善幅度（默认 0）",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "model_tf2_mat",
        help="Directory to save model + label mapping",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    tf.keras.utils.set_random_seed(args.seed)

    # GPU: avoid pre-allocating all memory.
    try:
        gpus = tf.config.list_physical_devices("GPU")
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except Exception:
        pass

    # Reduce noisy (but typically harmless) Grappler layout optimizer warnings on some TF+GPU setups.
    try:
        tf.config.optimizer.set_experimental_options({"layout_optimizer": False})
    except Exception:
        pass

    train_mat = _loadmat(args.train_mat)
    val_mat = _loadmat(args.val_mat) if args.val_mat is not None else None
    test_mat = _loadmat(args.test_mat)

    class_names = _extract_class_names(train_mat) or ( _extract_class_names(val_mat) if val_mat is not None else None) or _extract_class_names(test_mat)

    x_train_raw, y_train_raw, xk_tr, yk_tr = _pick_xy(train_mat)
    if val_mat is not None:
        x_val_raw, y_val_raw, xk_va, yk_va = _pick_xy(val_mat)
    x_test_raw, y_test_raw, xk_te, yk_te = _pick_xy(test_mat)

    x_train = _standardize_images(x_train_raw)
    if val_mat is not None:
        x_val = _standardize_images(x_val_raw)
    x_test = _standardize_images(x_test_raw)

    y_train = _standardize_labels(y_train_raw, n_samples=x_train.shape[0])
    if val_mat is not None:
        y_val = _standardize_labels(y_val_raw, n_samples=x_val.shape[0])
    y_test = _standardize_labels(y_test_raw, n_samples=x_test.shape[0])

    if x_train.shape[0] != y_train.shape[0]:
        raise ValueError(f"Train X/y length mismatch: X={x_train.shape}, y={y_train.shape}")
    if val_mat is not None and x_val.shape[0] != y_val.shape[0]:
        raise ValueError(f"Val X/y length mismatch: X={x_val.shape}, y={y_val.shape}")
    if x_test.shape[0] != y_test.shape[0]:
        raise ValueError(f"Test X/y length mismatch: X={x_test.shape}, y={y_test.shape}")

    # Remap labels to 0..K-1 based on train set.
    y_train_mapped, mapping = remap_labels_to_zero_based(y_train)

    if val_mat is not None:
        y_val_mapped = apply_label_mapping(y_val, mapping)
    else:
        y_val_mapped = None

    y_test_mapped = apply_label_mapping(y_test, mapping)

    num_classes = len(mapping)
    n, h, w, c = x_train.shape

    print(f"Loaded train: X[{xk_tr}]={x_train_raw.shape} -> {x_train.shape}, y[{yk_tr}]={y_train_raw.shape} -> {y_train_mapped.shape}")
    if val_mat is not None:
        print(f"Loaded   val: X[{xk_va}]={x_val_raw.shape} -> {x_val.shape}, y[{yk_va}]={y_val_raw.shape} -> {y_val_mapped.shape}")
    print(f"Loaded  test: X[{xk_te}]={x_test_raw.shape} -> {x_test.shape}, y[{yk_te}]={y_test_raw.shape} -> {y_test_mapped.shape}")
    print(f"Classes: {num_classes}; input shape: ({h},{w},{c})")
    if class_names is not None:
        print(f"class_names (from mat): {class_names}")

    # Quick stats: class distribution and value range (helps spot imbalance / scaling issues).
    _summarize_split("train", x_train, y_train_mapped)
    if val_mat is not None:
        _summarize_split("val", x_val, y_val_mapped)
    _summarize_split("test", x_test, y_test_mapped)

    input_shape = (h, w, c)

    if val_mat is None and args.val_split and args.val_split > 0:
        train_idx, val_idx = stratified_split_indices(y_train_mapped, val_ratio=args.val_split, seed=args.seed)
        x_val = x_train[val_idx]
        y_val_mapped = y_train_mapped[val_idx]
        x_train = x_train[train_idx]
        y_train_mapped = y_train_mapped[train_idx]
        print(f"Auto-split val from train: train={x_train.shape[0]}, val={x_val.shape[0]} (val_split={args.val_split})")
    elif val_mat is None:
        print("⚠️  No val.mat and val_split=0; training will run without validation.")

    def _augment_basic(img: tf.Tensor) -> tf.Tensor:
        # Keep augmentation minimal and robust for small 64x64 images.
        img = tf.image.random_flip_left_right(img)
        img = tf.image.random_brightness(img, max_delta=0.08)
        img = tf.image.random_contrast(img, lower=0.9, upper=1.1)
        # Saturation only valid for RGB; guard by channel count.
        img = tf.cond(
            tf.shape(img)[-1] == 3,
            lambda: tf.image.random_saturation(img, lower=0.9, upper=1.1),
            lambda: img,
        )
        img = tf.clip_by_value(img, 0.0, 1.0)
        return img

    use_label_smoothing = bool(args.label_smoothing and args.label_smoothing > 0)

    def _maybe_one_hot(label: tf.Tensor) -> tf.Tensor:
        if use_label_smoothing:
            return tf.one_hot(tf.cast(label, tf.int32), depth=num_classes, dtype=tf.float32)
        return label

    train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train_mapped))
    train_ds = (
        train_ds.shuffle(buffer_size=min(len(x_train), 10_000), seed=args.seed)
        .map(lambda im, lab: _preprocess_image_and_label(im, lab, input_shape=input_shape), num_parallel_calls=tf.data.AUTOTUNE)
        .map(lambda im, lab: (im, _maybe_one_hot(lab)), num_parallel_calls=tf.data.AUTOTUNE)
        .map(lambda im, lab: (_augment_basic(im) if args.augment == "basic" else im, lab), num_parallel_calls=tf.data.AUTOTUNE)
        .batch(args.batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )

    val_ds = None
    if y_val_mapped is not None:
        val_ds = tf.data.Dataset.from_tensor_slices((x_val, y_val_mapped))
        val_ds = (
            val_ds.map(lambda im, lab: _preprocess_image_and_label(im, lab, input_shape=input_shape), num_parallel_calls=tf.data.AUTOTUNE)
            .map(lambda im, lab: (im, _maybe_one_hot(lab)), num_parallel_calls=tf.data.AUTOTUNE)
            .batch(args.batch_size)
            .prefetch(tf.data.AUTOTUNE)
        )

    test_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test_mapped))
    test_ds = (
        test_ds.map(lambda im, lab: _preprocess_image_and_label(im, lab, input_shape=input_shape), num_parallel_calls=tf.data.AUTOTUNE)
        .map(lambda im, lab: (im, _maybe_one_hot(lab)), num_parallel_calls=tf.data.AUTOTUNE)
        .batch(args.batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )

    model = build_model(
        input_shape=(h, w, c),
        num_classes=num_classes,
        dropout_rate=args.dropout_rate,
        conv_dropout_rate=args.conv_dropout_rate,
        l2=args.l2,
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss=(
            tf.keras.losses.CategoricalCrossentropy(from_logits=True, label_smoothing=float(args.label_smoothing))
            if use_label_smoothing
            else tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
        ),
        metrics=["accuracy"],
    )
    model.summary()

    # Callbacks: early stopping + LR schedule.
    has_val = val_ds is not None

    # Choose monitors with graceful fallback if val_* is requested but no validation set exists.
    reduce_lr_monitor = args.reduce_lr_monitor
    early_stop_monitor = args.early_stop_monitor
    if not has_val:
        if reduce_lr_monitor.startswith("val_"):
            reduce_lr_monitor = reduce_lr_monitor.removeprefix("val_")
        if early_stop_monitor.startswith("val_"):
            early_stop_monitor = early_stop_monitor.removeprefix("val_")

    callbacks: list[tf.keras.callbacks.Callback] = []

    if args.lr_schedule == "plateau":
        callbacks.append(
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor=reduce_lr_monitor,
                factor=args.reduce_lr_factor,
                patience=args.reduce_lr_patience,
                min_lr=args.reduce_lr_min,
                verbose=1,
            )
        )

    if args.early_stop:
        callbacks.append(
            tf.keras.callbacks.EarlyStopping(
                monitor=early_stop_monitor,
                patience=args.early_stop_patience,
                min_delta=args.early_stop_min_delta,
                restore_best_weights=True,
                verbose=1,
            )
        )

    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)
    eval_result = model.evaluate(test_ds, return_dict=True)
    print("Final eval:", eval_result)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Save the exact CLI args for reproducibility.
    args_json: dict[str, Any] = {}
    for k, v in vars(args).items():
        if isinstance(v, Path):
            args_json[k] = str(v)
        else:
            args_json[k] = v
    (args.out_dir / "args.json").write_text(
        json.dumps(args_json, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    model_save_path = args.out_dir / "saved_model"
    model.save(model_save_path)

    # Save mapping both directions for inference convenience.
    mapping_json: dict[str, Any] = {
        "train_mat": str(args.train_mat),
        "val_mat": str(args.val_mat) if args.val_mat is not None else None,
        "test_mat": str(args.test_mat),
        "x_key_train": xk_tr,
        "y_key_train": yk_tr,
        "x_key_val": xk_va if val_mat is not None else None,
        "y_key_val": yk_va if val_mat is not None else None,
        "x_key_test": xk_te,
        "y_key_test": yk_te,
        "label_to_index": {str(k): v for k, v in mapping.items()},
        "index_to_label": {str(v): k for k, v in mapping.items()},
        "input_shape": [h, w, c],
        "num_classes": num_classes,
        "val_split": args.val_split if args.val_mat is None else None,
    }
    if class_names is not None:
        mapping_json["class_names"] = class_names
        if len(class_names) == num_classes:
            mapping_json["index_to_class_name"] = {str(i): name for i, name in enumerate(class_names)}
    (args.out_dir / "labels.json").write_text(json.dumps(mapping_json, ensure_ascii=False, indent=2), encoding="utf-8")
    # history.history may contain numpy/tf scalars (e.g. lr=float32); normalize to JSON-friendly floats.
    history_json: dict[str, Any] = {}
    for k, v in history.history.items():
        if isinstance(v, (list, tuple)):
            history_json[k] = [float(x) for x in v]
        else:
            history_json[k] = v
    (args.out_dir / "history.json").write_text(
        json.dumps(history_json, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Saved model to: {model_save_path}")
    print(f"Saved labels to: {args.out_dir / 'labels.json'}")


if __name__ == "__main__":
    main()
