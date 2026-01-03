import albumentations as A
import cv2
import os
import argparse
import random
import numpy as np
from datetime import datetime
from tqdm import tqdm

# 1. 定义增强流水线（新增 Resize 步骤）
def get_fridge_augmentation():
    return A.Compose([
        # 核心步骤：强制缩放到 64x64
        A.Resize(64, 64), 
        
        # --- 几何变换 ---
        A.Affine(
            translate_percent={"x": (-0.1, 0.1), "y": (-0.1, 0.1)},
            scale=(0.8, 1.2),
            rotate=(-45, 45),
            border_mode=cv2.BORDER_REFLECT_101,
            fill=0,
            p=0.8,
        ),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.3),
        
        # --- 冰箱环境模拟 ---
        A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.7),
        A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=0.5),
        
        # --- 噪声与模糊 ---
        A.OneOf([
            A.MotionBlur(p=0.2),
            A.GaussNoise(std_range=(0.02, 0.08), mean_range=(0.0, 0.0), p=0.3),
        ], p=0.4),
        
        # --- 遮挡模拟 ---
        A.CoarseDropout(
            num_holes_range=(1, 4),
            hole_height_range=(0.05, 0.15),
            hole_width_range=(0.05, 0.15),
            fill=0,
            p=0.4,
        ),
    ])

# 2. 执行扩充并强制执行 3 通道和 64x64 缩放
def augment_and_resize_fridge(input_path, output_path, target_count=2000):
    aug = get_fridge_augmentation()
    
    # 建立简单的缩放器，用于处理不需要增强但需要缩放的原图
    simple_resize = A.Resize(64, 64)
    
    if not os.path.exists(output_path):
        os.makedirs(output_path)
        
    image_files = [f for f in os.listdir(input_path) if f.endswith(('.jpg', '.png', '.jpeg'))]
    num_original = len(image_files)
    
    if num_original == 0:
        print("错误：未在路径中找到图片。")
        return

    loops_per_image = target_count // num_original

    print(f"开始处理：将生成 {target_count} 张 64x64 RGB 图像...")
    
    for img_name in tqdm(image_files):
        # 显式读取为 3 通道彩色图 (IMREAD_COLOR)
        image = cv2.imread(os.path.join(input_path, img_name), cv2.IMREAD_COLOR)
        if image is None: continue
        
        # 处理原图：仅缩放到 64x64
        resized_orig = simple_resize(image=image)["image"]
        cv2.imwrite(os.path.join(output_path, f"orig_64_{img_name}"), resized_orig)
        
        # 处理增强图：缩放 + 增强
        for i in range(loops_per_image):
            augmented = aug(image=image)["image"]
            # 确保保存为 .jpg 或 .png，保持 3 通道
            save_name = f"aug_{i}_{img_name}"
            cv2.imwrite(os.path.join(output_path, save_name), augmented)


SUPPORTED_EXTS = (".jpg", ".jpeg", ".png")


def _iter_image_files(input_dir: str):
    for name in os.listdir(input_dir):
        if name.lower().endswith(SUPPORTED_EXTS):
            yield name


def _iter_image_paths(input_dir: str, recursive: bool = False):
    if not recursive:
        for name in _iter_image_files(input_dir):
            yield os.path.join(input_dir, name)
        return

    for root, _dirs, files in os.walk(input_dir):
        for name in files:
            if name.lower().endswith(SUPPORTED_EXTS):
                yield os.path.join(root, name)


def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def _write_jpg(path: str, img) -> bool:
    return bool(cv2.imwrite(path, img, [int(cv2.IMWRITE_JPEG_QUALITY), 95]))


def augment_8x_into_train(
    input_dir: str,
    output_train_dir: str,
    category: str,
    multiplier: int = 8,
    seed: int = 42,
    run_tag: str | None = None,
    recursive: bool = False,
    dry_run: bool = False,
):
    """将 input_dir 中的真实图片按 8x（默认）增强后写入训练目录。

    约定：每张原图生成 multiplier 张输出，其中 1 张为 resize 后的 orig，
    剩余 (multiplier-1) 张为 Albumentations 随机增强。
    """
    if multiplier <= 0:
        raise ValueError("multiplier 必须为正数")
    if run_tag is None:
        run_tag = datetime.now().strftime("%Y%m%d_%H%M%S")

    _ensure_dir(output_train_dir)
    random.seed(seed)
    np.random.seed(seed)

    simple_resize = A.Resize(64, 64)
    aug = get_fridge_augmentation()

    image_paths = sorted(list(_iter_image_paths(input_dir, recursive=recursive)))
    if not image_paths:
        raise ValueError(f"未在目录中找到图片：{input_dir}")

    saved = 0
    skipped = 0
    idx = 0
    pbar = tqdm(total=len(image_paths) * multiplier, desc=f"{category}_8x")
    for path in image_paths:
        img_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if img_bgr is None:
            skipped += 1
            pbar.update(multiplier)
            continue

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        # 1) orig (resize only)
        orig64_rgb = simple_resize(image=img_rgb)["image"]
        orig64_bgr = cv2.cvtColor(orig64_rgb, cv2.COLOR_RGB2BGR)
        out_name = f"{category}_{run_tag}_{idx:06d}_orig.jpg"
        out_path = os.path.join(output_train_dir, out_name)
        if dry_run:
            saved += 1
        else:
            if _write_jpg(out_path, orig64_bgr):
                saved += 1
        pbar.update(1)

        # 2) augmented
        for j in range(multiplier - 1):
            aug_rgb = aug(image=img_rgb)["image"]
            aug_bgr = cv2.cvtColor(aug_rgb, cv2.COLOR_RGB2BGR)
            out_name = f"{category}_{run_tag}_{idx:06d}_aug{j+1}.jpg"
            out_path = os.path.join(output_train_dir, out_name)
            if dry_run:
                saved += 1
            else:
                if _write_jpg(out_path, aug_bgr):
                    saved += 1
            pbar.update(1)

        idx += 1

    pbar.close()
    print(
        f"✅ 完成 {category}: 输入 {len(image_paths)} 张，输出 {saved} 张（{multiplier}x），跳过坏图 {skipped} 张；run_tag={run_tag}"
    )
    return run_tag


def augment_exact_count_with_holdout(
    input_dir: str,
    output_train_dir: str,
    output_test_dir: str,
    category: str,
    target_train_aug_count: int,
    holdout_count: int = 2,
    seed: int = 42,
    run_tag: str | None = None,
    dry_run: bool = False,
):
    """从 input_dir 读取真实照片：
    - 随机留出 holdout_count 张到 test（只 resize，不增强）
    - 用剩余图片随机增强，严格生成 target_train_aug_count 张 64x64 训练图
    """
    if run_tag is None:
        run_tag = datetime.now().strftime("%Y%m%d_%H%M%S")

    _ensure_dir(output_train_dir)
    _ensure_dir(output_test_dir)

    image_names = sorted(list(_iter_image_files(input_dir)))
    if not image_names:
        raise ValueError(f"未在目录中找到图片：{input_dir}")
    if holdout_count < 0:
        raise ValueError("holdout_count 不能为负数")
    if holdout_count >= len(image_names):
        raise ValueError(
            f"holdout_count({holdout_count}) 必须小于图片数量({len(image_names)})"
        )
    if target_train_aug_count <= 0:
        raise ValueError("target_train_aug_count 必须为正数")

    rng = random.Random(seed)
    rng.shuffle(image_names)
    test_names = image_names[:holdout_count]
    train_src_names = image_names[holdout_count:]

    simple_resize = A.Resize(64, 64)
    aug = get_fridge_augmentation()

    # 1) 写 test：只 resize，不增强
    skipped = 0
    test_saved = 0
    for idx, name in enumerate(test_names):
        img = cv2.imread(os.path.join(input_dir, name), cv2.IMREAD_COLOR)
        if img is None:
            skipped += 1
            continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img64_rgb = simple_resize(image=img_rgb)["image"]
        img64_bgr = cv2.cvtColor(img64_rgb, cv2.COLOR_RGB2BGR)
        out_name = f"{category}_test_{run_tag}_{idx:03d}.jpg"
        out_path = os.path.join(output_test_dir, out_name)
        if dry_run:
            test_saved += 1
            continue
        if _write_jpg(out_path, img64_bgr):
            test_saved += 1

    # 2) 写 train：严格生成 target_train_aug_count 张
    train_saved = 0
    src_index = 0
    pbar = tqdm(total=target_train_aug_count, desc="train_aug")
    while train_saved < target_train_aug_count:
        name = train_src_names[src_index]
        src_index = (src_index + 1) % len(train_src_names)

        img = cv2.imread(os.path.join(input_dir, name), cv2.IMREAD_COLOR)
        if img is None:
            skipped += 1
            continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        augmented_rgb = aug(image=img_rgb)["image"]
        augmented_bgr = cv2.cvtColor(augmented_rgb, cv2.COLOR_RGB2BGR)
        out_name = f"{category}_train_{run_tag}_{train_saved:06d}.jpg"
        out_path = os.path.join(output_train_dir, out_name)
        if dry_run:
            train_saved += 1
            pbar.update(1)
            continue
        if _write_jpg(out_path, augmented_bgr):
            train_saved += 1
            pbar.update(1)
    pbar.close()

    print(
        f"✅ 完成：test {test_saved} 张（不增强），train {train_saved} 张（增强）；跳过坏图 {skipped} 张"
    )


def main():
    parser = argparse.ArgumentParser(
        description="将真实冰箱照片 resize 到 64x64，并用 Albumentations 随机增强生成指定数量（带 holdout，避免数据泄漏）。"
    )
    parser.add_argument(
        "--map",
        action="append",
        default=None,
        help=(
            "批量模式：Category=InputDir。可重复多次，例如 --map Carrot=temp_data/real_Carrot --map Ginger=temp_data/real_Ginger"
        ),
    )
    parser.add_argument(
        "--output-train-root",
        default=os.path.join("dataset_64x64", "train"),
        help="批量模式：训练输出根目录（默认 dataset_64x64/train）",
    )
    parser.add_argument(
        "--multiplier",
        type=int,
        default=8,
        help="批量模式：每张原图输出倍数（默认 8）",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="批量模式：递归读取子目录图片",
    )
    parser.add_argument(
        "--input",
        required=True,
        help="输入目录（例如 temp_data/real_Carrot）",
    )
    parser.add_argument(
        "--output-train",
        default=os.path.join("dataset_64x64", "train", "Carrot"),
        help="训练输出目录（默认 dataset_64x64/train/Carrot）",
    )
    parser.add_argument(
        "--output-test",
        default=os.path.join("dataset_64x64", "test", "Carrot"),
        help="测试输出目录（默认 dataset_64x64/test/Carrot）",
    )
    parser.add_argument(
        "--category",
        default="Carrot",
        help="单类模式：类别名（用于文件名前缀，默认 Carrot）",
    )
    parser.add_argument(
        "--train-count",
        type=int,
        default=1000,
        help="训练增强图数量（严格生成，默认 1000）",
    )
    parser.add_argument(
        "--holdout",
        type=int,
        default=2,
        help="留作测试的原图数量（只 resize 不增强，默认 2）",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子（默认 42）",
    )
    parser.add_argument(
        "--run-tag",
        default=None,
        help="文件名前缀标签（默认自动用时间戳，避免覆盖）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只统计将生成数量，不写文件",
    )

    args = parser.parse_args()

    # 批量模式：按类别直接写入 dataset_64x64/train/<Category>
    if args.map:
        run_tag = args.run_tag or datetime.now().strftime("%Y%m%d_%H%M%S")
        for item in args.map:
            if "=" not in item:
                raise ValueError(f"--map 参数格式错误，应为 Category=InputDir：{item}")
            category, input_dir = item.split("=", 1)
            category = category.strip()
            input_dir = input_dir.strip()
            out_dir = os.path.join(args.output_train_root, category)
            augment_8x_into_train(
                input_dir=input_dir,
                output_train_dir=out_dir,
                category=category,
                multiplier=args.multiplier,
                seed=args.seed,
                run_tag=run_tag,
                recursive=args.recursive,
                dry_run=args.dry_run,
            )
        return

    # 单类 holdout 模式（兼容旧用法）
    augment_exact_count_with_holdout(
        input_dir=args.input,
        output_train_dir=args.output_train,
        output_test_dir=args.output_test,
        category=args.category,
        target_train_aug_count=args.train_count,
        holdout_count=args.holdout,
        seed=args.seed,
        run_tag=args.run_tag,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()

# 使用示例
# augment_and_resize_fridge("raw_fridge_images", "dataset_64x64", target_count=2000)