import argparse
import os
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.io import savemat
from tqdm import tqdm


SUPPORTED_EXTS = (".jpg", ".jpeg", ".png")


@dataclass(frozen=True)
class Sample:
    path: str
    label: int


def iter_image_paths(root_dir: str) -> list[str]:
    paths: list[str] = []
    for base, _dirs, files in os.walk(root_dir):
        for name in files:
            if name.lower().endswith(SUPPORTED_EXTS):
                paths.append(os.path.join(base, name))
    paths.sort()
    return paths


def parse_size(value: str) -> tuple[int, int]:
    parts = value.lower().replace("x", ",").split(",")
    if len(parts) != 2:
        raise ValueError(f"Invalid --size '{value}'. Use like 64,64 or 64x64")
    w = int(parts[0].strip())
    h = int(parts[1].strip())
    if w <= 0 or h <= 0:
        raise ValueError("--size must be positive")
    return (w, h)


def load_split(dataset_root: str, split: str, class_names: list[str]) -> list[Sample]:
    """Collect samples for dataset_root/{split}/{class}/*"""
    samples: list[Sample] = []
    for label, cls in enumerate(class_names):
        class_dir = os.path.join(dataset_root, split, cls)
        if not os.path.isdir(class_dir):
            raise FileNotFoundError(f"Missing directory: {class_dir}")
        for p in iter_image_paths(class_dir):
            samples.append(Sample(path=p, label=label))

    if not samples:
        raise RuntimeError(f"No images found in {os.path.join(dataset_root, split)}")

    return samples


def build_arrays(
    samples: list[Sample],
    dataset_root: str,
    target_size: tuple[int, int],
    desc: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    def imread_unicode(path: str) -> np.ndarray | None:
        try:
            data = np.fromfile(path, dtype=np.uint8)
            if data.size == 0:
                return None
            return cv2.imdecode(data, cv2.IMREAD_COLOR)
        except Exception:
            return None

    w, h = target_size
    x_list: list[np.ndarray] = []
    y_list: list[int] = []
    p_list: list[str] = []

    bad = 0
    for s in tqdm(samples, desc=desc):
        img = imread_unicode(s.path)
        if img is None:
            bad += 1
            continue
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        # OpenCV is BGR; convert to RGB (matches most DL pipelines).
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        x_list.append(img)
        y_list.append(s.label)
        p_list.append(os.path.relpath(s.path, dataset_root))

    if not x_list:
        raise RuntimeError(f"All images failed to load for {desc}")

    x = np.stack(x_list, axis=0).astype(np.uint8, copy=False)  # (N,H,W,C)
    y = np.asarray(y_list, dtype=np.int32)
    relpaths = np.asarray(p_list, dtype=object)

    if bad:
        print(f"⚠️  {desc}: skipped {bad} unreadable images")

    return x, y, relpaths


def to_one_hot(y: np.ndarray, num_classes: int) -> np.ndarray:
    if y.ndim != 1:
        y = y.reshape(-1)
    n = int(y.shape[0])
    out = np.zeros((n, num_classes), dtype=np.uint8)
    out[np.arange(n), y.astype(np.int64)] = 1
    return out


def main():
    p = argparse.ArgumentParser(
        description=(
            "将 dataset_64x64/{train,val,test}/{Class} 目录打包成 mat 文件。"
            "输出 key: X, y, relpaths, class_names（可选输出 one-hot: Y）"
        )
    )
    p.add_argument(
        "--dataset-root",
        default="dataset_64x64",
        help="数据集根目录（默认 dataset_64x64）",
    )
    p.add_argument(
        "--classes",
        default="Carrot,Ginger,Onion,Potato,Radish",
        help="类别列表（逗号分隔）",
    )
    p.add_argument(
        "--splits",
        default="train,val,test",
        help="要导出的 split（逗号分隔），默认 train,val,test",
    )
    p.add_argument(
        "--size",
        default="64,64",
        help="输出尺寸，默认 64,64（也支持 64x64）",
    )
    p.add_argument(
        "--out-dir",
        default=".",
        help="输出目录（默认当前目录）",
    )
    p.add_argument(
        "--onehot",
        action="store_true",
        help="同时输出 one-hot 标签矩阵 Y（默认不输出）",
    )

    args = p.parse_args()
    dataset_root = args.dataset_root
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    class_names = [c.strip() for c in args.classes.split(",") if c.strip()]
    if not class_names:
        p.error("--classes 不能为空")

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    if not splits:
        p.error("--splits 不能为空")

    target_size = parse_size(args.size)

    for split in splits:
        samples = load_split(dataset_root=dataset_root, split=split, class_names=class_names)
        x, y, relpaths = build_arrays(
            samples=samples,
            dataset_root=dataset_root,
            target_size=target_size,
            desc=f"{split}",
        )

        mat_dict: dict[str, object] = {
            "X": x,
            "y": y,
            "relpaths": relpaths,
            "class_names": np.asarray(class_names, dtype=object),
            "layout": "NHWC",
            "color": "RGB",
            "size": np.asarray(target_size, dtype=np.int32),
        }

        if args.onehot:
            mat_dict["Y"] = to_one_hot(y, num_classes=len(class_names))

        out_path = os.path.join(out_dir, f"{split}.mat")
        savemat(
            out_path,
            mat_dict,
            do_compression=True,
        )

        if args.onehot:
            y_shape = tuple(mat_dict["Y"].shape)  # type: ignore[union-attr]
            print(
                f"✅ Saved {split}: X={x.shape}, y={y.shape}, Y={y_shape} -> {out_path}"
            )
        else:
            print(f"✅ Saved {split}: X={x.shape}, y={y.shape} -> {out_path}")


if __name__ == "__main__":
    main()
