import argparse
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

SUPPORTED_EXTS = (".jpg", ".jpeg", ".png")


@dataclass(frozen=True)
class Job:
    src_root: Path
    dst_root: Path
    split_name: str


def iter_image_paths(root_dir: Path) -> list[Path]:
    paths: list[Path] = []
    for base, _dirs, files in os.walk(root_dir):
        base_p = Path(base)
        for name in files:
            if name.lower().endswith(SUPPORTED_EXTS):
                paths.append(base_p / name)
    paths.sort(key=lambda p: str(p).lower())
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


def get_known_classes(dataset_root: Path) -> list[str]:
    # Prefer train split as source of truth.
    train_dir = dataset_root / "train"
    if train_dir.is_dir():
        classes = [p.name for p in train_dir.iterdir() if p.is_dir()]
        classes.sort(key=lambda s: s.lower())
        return classes

    # Fallback: union of existing splits.
    classes_set: set[str] = set()
    for split in ("train", "val", "test"):
        d = dataset_root / split
        if d.is_dir():
            for p in d.iterdir():
                if p.is_dir():
                    classes_set.add(p.name)
    classes = sorted(classes_set, key=lambda s: s.lower())
    return classes


def canonicalize_class(name: str, known_classes: list[str]) -> str:
    name_l = name.strip().lower()
    for cls in known_classes:
        if cls.lower() == name_l:
            return cls
    # If unknown, keep original but normalized (title-case-ish is risky; keep as-is).
    return name.strip()


def ensure_class_dirs(dst_split_dir: Path, class_names: list[str]) -> None:
    dst_split_dir.mkdir(parents=True, exist_ok=True)
    for cls in class_names:
        (dst_split_dir / cls).mkdir(parents=True, exist_ok=True)


def unique_dest_path(dst_dir: Path, src_path: Path) -> Path:
    # Keep extension; avoid collisions by appending _001, _002...
    stem = src_path.stem
    suffix = src_path.suffix.lower() or ".jpg"
    candidate = dst_dir / f"{stem}{suffix}"
    if not candidate.exists():
        return candidate

    i = 1
    while True:
        candidate = dst_dir / f"{stem}_{i:03d}{suffix}"
        if not candidate.exists():
            return candidate
        i += 1


def _imread_unicode(path: Path) -> np.ndarray | None:
    # OpenCV on Windows may fail to open non-ASCII paths via cv2.imread.
    # Use fromfile + imdecode for Unicode filename compatibility.
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None


def _imwrite_unicode(path: Path, img: np.ndarray) -> bool:
    # Use imencode + tofile for Unicode filename compatibility.
    try:
        ext = path.suffix.lower() or ".jpg"
        ok, enc = cv2.imencode(ext, img)
        if not ok:
            return False
        enc.tofile(str(path))
        return True
    except Exception:
        return False


def resize_and_write(src: Path, dst: Path, size: tuple[int, int]) -> bool:
    img = _imread_unicode(src)
    if img is None:
        return False
    w, h = size
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)

    # Ensure parent directory exists.
    dst.parent.mkdir(parents=True, exist_ok=True)

    return _imwrite_unicode(dst, img)


def import_split(job: Job, *, size: tuple[int, int], known_classes: list[str], overwrite: bool, dry_run: bool) -> None:
    if not job.src_root.is_dir():
        raise FileNotFoundError(f"Source folder not found: {job.src_root}")

    dst_split_dir = job.dst_root / job.split_name
    ensure_class_dirs(dst_split_dir, known_classes)

    # Find class folders under source root (immediate children).
    src_class_dirs = [p for p in job.src_root.iterdir() if p.is_dir()]
    if not src_class_dirs:
        raise RuntimeError(f"No class subfolders found under: {job.src_root}")

    counters: dict[str, dict[str, int]] = {}

    # Pre-scan for progress bar total.
    all_images: list[tuple[str, Path]] = []
    for src_cls_dir in src_class_dirs:
        dst_cls = canonicalize_class(src_cls_dir.name, known_classes)
        imgs = iter_image_paths(src_cls_dir)
        for p in imgs:
            all_images.append((dst_cls, p))

    for dst_cls, src_img in tqdm(all_images, desc=f"Import {job.split_name}"):
        counters.setdefault(dst_cls, {"ok": 0, "skipped": 0, "bad": 0})
        dst_cls_dir = dst_split_dir / dst_cls

        # Preserve basename when possible; otherwise auto-unique.
        dst_path = dst_cls_dir / src_img.name
        if dst_path.exists() and not overwrite:
            counters[dst_cls]["skipped"] += 1
            continue
        if dst_path.exists() and overwrite and not dry_run:
            try:
                dst_path.unlink(missing_ok=True)
            except Exception:
                pass

        if dry_run:
            counters[dst_cls]["ok"] += 1
            continue

        ok = resize_and_write(src_img, dst_path, size)
        if ok:
            counters[dst_cls]["ok"] += 1
        else:
            counters[dst_cls]["bad"] += 1

    print(f"\n=== {job.split_name} summary ===")
    for cls in sorted(counters.keys(), key=lambda s: s.lower()):
        c = counters[cls]
        print(f"- {cls}: ok={c['ok']} skipped={c['skipped']} bad={c['bad']} (dry_run={dry_run})")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "将 temp_data\\temp_Test 和 temp_data\\temp_val 的图片 resize 后分别导入到 "
            "dataset_64x64\\test 和 dataset_64x64\\val（按类别子文件夹）。"
        )
    )
    p.add_argument("--dataset-root", type=Path, default=Path("dataset_64x64"), help="目标数据集根目录")
    p.add_argument("--temp-test", type=Path, default=Path("temp_data") / "temp_Test", help="来源 temp_Test 目录")
    p.add_argument("--temp-val", type=Path, default=Path("temp_data") / "temp_val", help="来源 temp_val 目录")
    p.add_argument("--size", default="64,64", help="输出尺寸，默认 64,64（也支持 64x64）")
    p.add_argument("--overwrite", action="store_true", help="如果目标文件存在则覆盖（默认不覆盖，会跳过）")
    p.add_argument("--dry-run", action="store_true", help="只统计，不实际写文件")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    size = parse_size(args.size)

    dataset_root: Path = args.dataset_root
    known_classes = get_known_classes(dataset_root)
    if not known_classes:
        raise RuntimeError(
            f"Cannot detect class folders under dataset root: {dataset_root}. "
            "Expected dataset_64x64/train/<Class> ..."
        )

    jobs = [
        Job(src_root=args.temp_test, dst_root=dataset_root, split_name="test"),
        Job(src_root=args.temp_val, dst_root=dataset_root, split_name="val"),
    ]

    print(f"Known classes: {known_classes}")
    print(f"Resize to: {size[0]}x{size[1]}")
    print(f"Overwrite: {args.overwrite} | Dry-run: {args.dry_run}\n")

    for job in jobs:
        import_split(
            job,
            size=size,
            known_classes=known_classes,
            overwrite=args.overwrite,
            dry_run=args.dry_run,
        )


if __name__ == "__main__":
    main()
