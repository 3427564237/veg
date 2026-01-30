import argparse
import os
from datetime import datetime

import cv2
from tqdm import tqdm


SUPPORTED_EXTS = (".png", ".jpg", ".jpeg")


def _iter_image_files(input_dir: str):
    for name in os.listdir(input_dir):
        if name.lower().endswith(SUPPORTED_EXTS):
            yield os.path.join(input_dir, name)


def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def _parse_size(value: str) -> tuple[int, int]:
    parts = value.lower().replace("x", ",").split(",")
    if len(parts) != 2:
        raise ValueError(f"Invalid --size '{value}'. Use like 64,64 or 64x64")
    w = int(parts[0].strip())
    h = int(parts[1].strip())
    if w <= 0 or h <= 0:
        raise ValueError("--size must be positive")
    return (w, h)


def _write_jpg(path: str, img) -> bool:
    return bool(cv2.imwrite(path, img, [int(cv2.IMWRITE_JPEG_QUALITY), 95]))


def _augment_8(img, target_size: tuple[int, int]):
    w, h = target_size
    center = (w / 2.0, h / 2.0)

    yield "orig", img
    yield "hflip", cv2.flip(img, 1)
    yield "vflip", cv2.flip(img, 0)
    yield "blur", cv2.GaussianBlur(img, (5, 5), 0)
    yield "bright", cv2.convertScaleAbs(img, alpha=1.2, beta=30)
    yield "dark", cv2.convertScaleAbs(img, alpha=0.7, beta=-10)

    m1 = cv2.getRotationMatrix2D(center, 15, 1.0)
    rot1 = cv2.warpAffine(
        img,
        m1,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    yield "rot15", rot1

    m2 = cv2.getRotationMatrix2D(center, -15, 1.0)
    rot2 = cv2.warpAffine(
        img,
        m2,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    yield "rot-15", rot2


def process_flat_dir_as_category(
    input_dir: str,
    category: str,
    output_dir: str,
    target_size: tuple[int, int] = (64, 64),
    run_tag: str | None = None,
    dry_run: bool = False,
):
    if run_tag is None:
        run_tag = datetime.now().strftime("%Y%m%d_%H%M%S")

    _ensure_dir(output_dir)
    files = sorted(_iter_image_files(input_dir))
    print(f"🔥 正在扩充 {category}: 输入 {len(files)} 张 -> 输出到 {output_dir}")

    w, h = target_size
    saved = 0
    skipped = 0

    for idx, img_path in enumerate(tqdm(files, desc=category)):
        img = cv2.imread(img_path)
        if img is None:
            skipped += 1
            continue

        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)

        for aug_name, aug_img in _augment_8(img, target_size):
            out_name = f"{category}_{run_tag}_{idx:05d}_{aug_name}.jpg"
            out_path = os.path.join(output_dir, out_name)
            if dry_run:
                saved += 1
                continue
            if _write_jpg(out_path, aug_img):
                saved += 1

    print(f"✅ {category} 完成：生成 {saved} 张（跳过坏图 {skipped} 张）")


def process_and_augment_extreme(input_base_dir: str, output_base_dir: str, target_size=(64, 64)):
    """兼容你原来的目录结构：input_base_dir/类别/图片"""
    categories = [
        d
        for d in os.listdir(input_base_dir)
        if os.path.isdir(os.path.join(input_base_dir, d))
    ]
    for category in categories:
        process_flat_dir_as_category(
            input_dir=os.path.join(input_base_dir, category),
            category=category,
            output_dir=os.path.join(output_base_dir, category),
            target_size=target_size,
        )
    print("\n✨ 任务完成：数据集已增强（默认 8 倍）")


def _parse_map_arg(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise ValueError("--map 需要形如 Category=InputDir")
    category, path = value.split("=", 1)
    category = category.strip()
    path = path.strip().strip('"')
    if not category:
        raise ValueError("--map 的 Category 不能为空")
    if not path:
        raise ValueError("--map 的 InputDir 不能为空")
    return category, path


def main():
    parser = argparse.ArgumentParser(
        description="Resize 到 64x64 并做 8 倍图像增强（翻转/模糊/亮暗/旋转）。"
    )
    parser.add_argument(
        "--map",
        action="append",
        default=[],
        help="输入映射：Category=InputDir（可重复传入）",
    )
    parser.add_argument(
        "--output-train",
        default=os.path.join("dataset_64x64", "train"),
        help="输出根目录（默认 dataset_64x64/train）",
    )
    parser.add_argument(
        "--size",
        default="64,64",
        help="输出尺寸，默认 64,64（也支持 64x64）",
    )
    parser.add_argument(
        "--run-tag",
        default=None,
        help="文件名前缀标签（默认自动用时间戳，避免覆盖历史文件）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只统计将生成的数量，不写文件",
    )

    args = parser.parse_args()
    target_size = _parse_size(args.size)

    if not args.map:
        parser.error(
            "缺少 --map。示例：--map Potato=temp_data/temp_Potato/train --map Onion=temp_data/temp_Onion/train"
        )

    mappings = [_parse_map_arg(v) for v in args.map]
    for category, input_dir in mappings:
        out_dir = os.path.join(args.output_train, category)
        process_flat_dir_as_category(
            input_dir=input_dir,
            category=category,
            output_dir=out_dir,
            target_size=target_size,
            run_tag=args.run_tag,
            dry_run=args.dry_run,
        )


if __name__ == "__main__":
    main()