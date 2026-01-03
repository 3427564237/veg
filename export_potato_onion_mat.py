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


def load_split(
    dataset_root: str,
    split: str,
    class_names: list[str],
) -> list[Sample]:
    """Collects samples for a split from dataset_root/{split}/{class}/*"""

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
        # OpenCV is BGR; convert to RGB to be more standard in DL pipelines.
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
    parser = argparse.ArgumentParser(
        description="将 dataset_64x64 下的 Potato/Onion train+test 打包成 .mat（X_train/y_train/X_test/y_test）。"
    )
    parser.add_argument(
        "--dataset-root",
        default="dataset_64x64",
        help="数据集根目录（默认 dataset_64x64）",
    )
    parser.add_argument(
        "--classes",
        default="Potato,Onion",
        help="要打包的类别，用逗号分隔（默认 Potato,Onion）",
    )
    parser.add_argument(
        "--size",
        default="64,64",
        help="输出尺寸，默认 64,64（也支持 64x64）",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="输出文件名前缀（可选）。如果不传，则默认生成 train.mat 和 test.mat。",
    )

    args = parser.parse_args()
    dataset_root = args.dataset_root
    class_names = [c.strip() for c in args.classes.split(",") if c.strip()]
    if not class_names:
        parser.error("--classes 不能为空")

    target_size = parse_size(args.size)

    train_samples = load_split(dataset_root, "train", class_names)
    test_samples = load_split(dataset_root, "test", class_names)

    x_train, y_train, paths_train = build_arrays(
        train_samples, dataset_root, target_size, desc="train"
    )
    x_test, y_test, paths_test = build_arrays(
        test_samples, dataset_root, target_size, desc="test"
    )

    num_classes = len(class_names)
    y_train_oh = to_one_hot(y_train, num_classes)
    y_test_oh = to_one_hot(y_test, num_classes)

    out_train = "train.mat" if args.out is None else f"{args.out}_train.mat"
    out_test = "test.mat" if args.out is None else f"{args.out}_test.mat"

    common = {
        "class_names": np.asarray(class_names, dtype=object),
        "layout": "NHWC",
        "color": "RGB",
        "size": np.asarray(target_size, dtype=np.int32),
    }

    train_dict = {
        **common,
        "X": x_train,
        "Y": y_train_oh,
        "paths": paths_train,
    }
    test_dict = {
        **common,
        "X": x_test,
        "Y": y_test_oh,
        "paths": paths_test,
    }

    savemat(out_train, train_dict, do_compression=False)
    savemat(out_test, test_dict, do_compression=False)

    print("✅ 导出完成（train/test 分开 + one-hot）")
    print(f"- train: {out_train} | X={x_train.shape} Y={y_train_oh.shape}")
    print(f"- test:  {out_test} | X={x_test.shape} Y={y_test_oh.shape}")


if __name__ == "__main__":
    main()
