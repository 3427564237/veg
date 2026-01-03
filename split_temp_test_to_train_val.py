import argparse
import os
import random
from datetime import datetime

import cv2

SUPPORTED_EXTS = (".jpg", ".jpeg", ".png")


def iter_image_paths(input_dir: str):
    for name in os.listdir(input_dir):
        if name.lower().endswith(SUPPORTED_EXTS):
            yield os.path.join(input_dir, name)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def write_jpg(path: str, img_bgr) -> bool:
    return bool(cv2.imwrite(path, img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95]))


def split_resize_copy(
    *,
    category: str,
    input_dir: str,
    output_train_dir: str,
    output_val_dir: str,
    val_ratio: float,
    seed: int,
    run_tag: str,
    dry_run: bool,
):
    if not (0.0 < val_ratio < 1.0):
        raise ValueError("val_ratio 必须在 (0,1) 之间")

    ensure_dir(output_train_dir)
    ensure_dir(output_val_dir)

    image_paths = sorted(list(iter_image_paths(input_dir)))
    if not image_paths:
        raise ValueError(f"未在目录中找到图片：{input_dir}")

    rng = random.Random(seed)
    rng.shuffle(image_paths)

    val_count = int(round(len(image_paths) * val_ratio))
    val_paths = image_paths[:val_count]
    train_paths = image_paths[val_count:]

    def process(paths, out_dir: str, split_name: str):
        saved = 0
        skipped = 0
        for idx, path in enumerate(paths):
            img = cv2.imread(path, cv2.IMREAD_COLOR)
            if img is None:
                skipped += 1
                continue
            img64 = cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA)
            out_name = f"{category}_{split_name}_{run_tag}_{idx:06d}.jpg"
            out_path = os.path.join(out_dir, out_name)
            if dry_run:
                saved += 1
                continue
            if write_jpg(out_path, img64):
                saved += 1
        return saved, skipped

    train_saved, train_skipped = process(train_paths, output_train_dir, "fromTempTest")
    val_saved, val_skipped = process(val_paths, output_val_dir, "fromTempTest")

    print(
        f"✅ {category}: input={len(image_paths)} -> train={train_saved}, val={val_saved}; "
        f"skipped(train={train_skipped}, val={val_skipped}); run_tag={run_tag}"
    )
    return {
        "category": category,
        "input": len(image_paths),
        "train": train_saved,
        "val": val_saved,
        "skipped": train_skipped + val_skipped,
    }


def main():
    parser = argparse.ArgumentParser(
        description="把 temp_data/temp_*/test 的图片随机拆分到 dataset_64x64/train 和 dataset_64x64/val，并统一 resize 到 64x64。"
    )
    parser.add_argument(
        "--map",
        action="append",
        required=True,
        help="Category=InputDir，可重复多次，例如 --map Carrot=temp_data/temp_Carrot/test",
    )
    parser.add_argument(
        "--output-train-root",
        default=os.path.join("dataset_64x64", "train"),
        help="训练输出根目录（默认 dataset_64x64/train）",
    )
    parser.add_argument(
        "--output-val-root",
        default=os.path.join("dataset_64x64", "val"),
        help="验证输出根目录（默认 dataset_64x64/val）",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.5,
        help="分到 val 的比例（默认 0.5，即随机一半进 val）",
    )
    parser.add_argument("--seed", type=int, default=42, help="随机种子（默认 42）")
    parser.add_argument(
        "--run-tag",
        default=None,
        help="文件名前缀标签（默认自动用时间戳，避免覆盖）",
    )
    parser.add_argument("--dry-run", action="store_true", help="只统计，不写文件")

    args = parser.parse_args()

    run_tag = args.run_tag or datetime.now().strftime("%Y%m%d_%H%M%S")

    summaries = []
    for item in args.map:
        if "=" not in item:
            raise ValueError(f"--map 参数格式错误，应为 Category=InputDir：{item}")
        category, input_dir = item.split("=", 1)
        category = category.strip()
        input_dir = input_dir.strip()
        out_train = os.path.join(args.output_train_root, category)
        out_val = os.path.join(args.output_val_root, category)
        summaries.append(
            split_resize_copy(
                category=category,
                input_dir=input_dir,
                output_train_dir=out_train,
                output_val_dir=out_val,
                val_ratio=args.val_ratio,
                seed=args.seed,
                run_tag=run_tag,
                dry_run=args.dry_run,
            )
        )

    total_in = sum(s["input"] for s in summaries)
    total_train = sum(s["train"] for s in summaries)
    total_val = sum(s["val"] for s in summaries)
    total_skipped = sum(s["skipped"] for s in summaries)
    print(
        f"\n=== 汇总 run_tag={run_tag} ===\n"
        f"input={total_in}, train={total_train}, val={total_val}, skipped={total_skipped}\n"
    )


if __name__ == "__main__":
    main()
