#!/usr/bin/env python3
"""
最终训练数据准备脚本

功能：
1. 将验证集图片合并到训练集
2. 对现实拍摄的图片（冰箱内拍摄）进行强增强
3. 对普通验证集图片进行基础增强

使用场景：
- 超参数调优完成后，准备最终模型训练
- 解决模型对现实场景泛化不足的问题

用法：
  python3 merge_val_and_augment.py --dry-run   # 先预览
  python3 merge_val_and_augment.py             # 执行
"""

import argparse
import os
import shutil
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

try:
    import albumentations as A
    HAS_ALBUMENTATIONS = True
except ImportError:
    HAS_ALBUMENTATIONS = False
    print("⚠️  未安装 albumentations，将使用 OpenCV 基础增强")

from tqdm import tqdm


# 类别映射：短名 -> 完整名
CATEGORY_MAP = {
    "C": "Carrot",
    "G": "Ginger",
    "O": "Onion",
    "P": "Potato",
    "R": "Radish",
}

SUPPORTED_EXTS = (".jpg", ".jpeg", ".png")


def iter_image_files(input_dir: str):
    """遍历目录中的图片文件"""
    if not os.path.isdir(input_dir):
        return
    for name in os.listdir(input_dir):
        if name.lower().endswith(SUPPORTED_EXTS):
            yield os.path.join(input_dir, name), name


def write_jpg(path: str, img) -> bool:
    """保存图片为JPEG格式"""
    return bool(cv2.imwrite(path, img, [int(cv2.IMWRITE_JPEG_QUALITY), 95]))


def get_strong_augmentation():
    """冰箱环境强增强流水线"""
    if not HAS_ALBUMENTATIONS:
        return None
    
    return A.Compose([
        A.Resize(64, 64),
        
        # 几何变换 - 更激进
        A.Affine(
            translate_percent={"x": (-0.15, 0.15), "y": (-0.15, 0.15)},
            scale=(0.75, 1.25),
            rotate=(-45, 45),
            border_mode=cv2.BORDER_REFLECT_101,
            fill=0,
            p=0.85,
        ),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.3),
        
        # 冰箱光照环境模拟 - 更强
        A.RandomBrightnessContrast(brightness_limit=0.4, contrast_limit=0.4, p=0.8),
        A.HueSaturationValue(hue_shift_limit=15, sat_shift_limit=25, val_shift_limit=15, p=0.6),
        
        # 噪声与模糊
        A.OneOf([
            A.MotionBlur(blur_limit=5, p=0.3),
            A.GaussianBlur(blur_limit=5, p=0.3),
            A.GaussNoise(std_range=(0.02, 0.10), mean_range=(0.0, 0.0), p=0.4),
        ], p=0.5),
        
        # 遮挡模拟 - 冰箱内常有遮挡
        A.CoarseDropout(
            num_holes_range=(1, 5),
            hole_height_range=(0.05, 0.2),
            hole_width_range=(0.05, 0.2),
            fill=0,
            p=0.5,
        ),
    ])


def augment_strong_cv2(img, target_size=(64, 64)):
    """使用OpenCV进行强增强（无albumentations时的备选）"""
    w, h = target_size
    center = (w / 2.0, h / 2.0)
    
    results = []
    
    # 原图
    results.append(("orig", img.copy()))
    
    # 水平翻转
    results.append(("hflip", cv2.flip(img, 1)))
    
    # 垂直翻转
    results.append(("vflip", cv2.flip(img, 0)))
    
    # 双翻转
    results.append(("hvflip", cv2.flip(cv2.flip(img, 1), 0)))
    
    # 模糊
    results.append(("blur", cv2.GaussianBlur(img, (5, 5), 0)))
    
    # 亮度变化
    results.append(("bright1", cv2.convertScaleAbs(img, alpha=1.3, beta=40)))
    results.append(("bright2", cv2.convertScaleAbs(img, alpha=1.1, beta=20)))
    results.append(("dark1", cv2.convertScaleAbs(img, alpha=0.6, beta=-20)))
    results.append(("dark2", cv2.convertScaleAbs(img, alpha=0.8, beta=-10)))
    
    # 旋转
    for angle in [15, -15, 30, -30, 45, -45]:
        m = cv2.getRotationMatrix2D(center, angle, 1.0)
        rot = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        results.append((f"rot{angle}", rot))
    
    # 组合：翻转+亮度
    results.append(("hflip_bright", cv2.convertScaleAbs(cv2.flip(img, 1), alpha=1.2, beta=30)))
    results.append(("hflip_dark", cv2.convertScaleAbs(cv2.flip(img, 1), alpha=0.7, beta=-10)))
    
    # 组合：旋转+模糊
    m = cv2.getRotationMatrix2D(center, 20, 1.0)
    rot = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    results.append(("rot20_blur", cv2.GaussianBlur(rot, (3, 3), 0)))
    
    return results


def augment_basic_cv2(img, target_size=(64, 64)):
    """使用OpenCV进行基础8倍增强"""
    w, h = target_size
    center = (w / 2.0, h / 2.0)
    
    results = []
    results.append(("orig", img.copy()))
    results.append(("hflip", cv2.flip(img, 1)))
    results.append(("vflip", cv2.flip(img, 0)))
    results.append(("blur", cv2.GaussianBlur(img, (5, 5), 0)))
    results.append(("bright", cv2.convertScaleAbs(img, alpha=1.2, beta=30)))
    results.append(("dark", cv2.convertScaleAbs(img, alpha=0.7, beta=-10)))
    
    m1 = cv2.getRotationMatrix2D(center, 15, 1.0)
    rot1 = cv2.warpAffine(img, m1, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    results.append(("rot15", rot1))
    
    m2 = cv2.getRotationMatrix2D(center, -15, 1.0)
    rot2 = cv2.warpAffine(img, m2, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    results.append(("rot-15", rot2))
    
    return results


def process_real_photos(
    val_short_dirs: dict,
    output_train_root: str,
    multiplier: int = 16,
    run_tag: str = None,
    dry_run: bool = False,
):
    """处理现实拍摄的照片：强增强"""
    if run_tag is None:
        run_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    aug = get_strong_augmentation()
    simple_resize = A.Resize(64, 64) if HAS_ALBUMENTATIONS else None
    
    total_saved = 0
    
    for short_name, full_name in CATEGORY_MAP.items():
        input_dir = val_short_dirs.get(short_name)
        if input_dir is None or not os.path.isdir(input_dir):
            print(f"⚠️  跳过 {short_name}：目录不存在 {input_dir}")
            continue
        
        output_dir = os.path.join(output_train_root, full_name)
        os.makedirs(output_dir, exist_ok=True)
        
        image_files = list(iter_image_files(input_dir))
        if not image_files:
            print(f"⚠️  {short_name} 目录为空")
            continue
        
        print(f"🔥 强增强 {short_name} -> {full_name}: {len(image_files)} 张 × {multiplier} = {len(image_files) * multiplier} 张")
        
        saved = 0
        for path, name in tqdm(image_files, desc=f"强增强 {full_name}"):
            img_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
            if img_bgr is None:
                continue
            
            # 确保尺寸为64x64
            if img_bgr.shape[:2] != (64, 64):
                img_bgr = cv2.resize(img_bgr, (64, 64), interpolation=cv2.INTER_AREA)
            
            base_name = Path(name).stem
            
            if aug is not None:
                # 使用 Albumentations 强增强
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                
                # 1) 原图
                out_path = os.path.join(output_dir, f"real_{full_name}_{run_tag}_{base_name}_orig.jpg")
                if not dry_run:
                    write_jpg(out_path, img_bgr)
                saved += 1
                
                # 2) 增强图
                for i in range(multiplier - 1):
                    aug_rgb = aug(image=img_rgb)["image"]
                    aug_bgr = cv2.cvtColor(aug_rgb, cv2.COLOR_RGB2BGR)
                    out_path = os.path.join(output_dir, f"real_{full_name}_{run_tag}_{base_name}_aug{i+1}.jpg")
                    if not dry_run:
                        write_jpg(out_path, aug_bgr)
                    saved += 1
            else:
                # 使用 OpenCV 基础增强
                for aug_name, aug_img in augment_strong_cv2(img_bgr):
                    out_path = os.path.join(output_dir, f"real_{full_name}_{run_tag}_{base_name}_{aug_name}.jpg")
                    if not dry_run:
                        write_jpg(out_path, aug_img)
                    saved += 1
        
        print(f"  ✅ {full_name}: 生成 {saved} 张")
        total_saved += saved
    
    return total_saved


def process_regular_val(
    val_dirs: dict,
    real_photo_names: dict,
    output_train_root: str,
    multiplier: int = 8,
    run_tag: str = None,
    dry_run: bool = False,
):
    """处理普通验证集图片（排除现实拍摄的）：基础增强"""
    if run_tag is None:
        run_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    total_saved = 0
    
    for full_name in ["Carrot", "Ginger", "Onion", "Potato", "Radish"]:
        input_dir = val_dirs.get(full_name)
        if input_dir is None or not os.path.isdir(input_dir):
            continue
        
        output_dir = os.path.join(output_train_root, full_name)
        os.makedirs(output_dir, exist_ok=True)
        
        # 获取需要排除的文件名
        short_name = full_name[0]
        exclude_names = real_photo_names.get(short_name, set())
        
        image_files = [(p, n) for p, n in iter_image_files(input_dir) if n not in exclude_names]
        
        if not image_files:
            print(f"⚠️  {full_name} 没有需要处理的普通验证集图片")
            continue
        
        print(f"📁 基础增强 {full_name}: {len(image_files)} 张 × {multiplier} = {len(image_files) * multiplier} 张")
        
        saved = 0
        for path, name in tqdm(image_files, desc=f"基础增强 {full_name}"):
            img_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
            if img_bgr is None:
                continue
            
            if img_bgr.shape[:2] != (64, 64):
                img_bgr = cv2.resize(img_bgr, (64, 64), interpolation=cv2.INTER_AREA)
            
            base_name = Path(name).stem
            
            for aug_name, aug_img in augment_basic_cv2(img_bgr):
                out_path = os.path.join(output_dir, f"val_{full_name}_{run_tag}_{base_name}_{aug_name}.jpg")
                if not dry_run:
                    write_jpg(out_path, aug_img)
                saved += 1
        
        print(f"  ✅ {full_name}: 生成 {saved} 张")
        total_saved += saved
    
    return total_saved


def main():
    parser = argparse.ArgumentParser(
        description="合并验证集到训练集，并进行差异化数据增强",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例：
  python3 merge_val_and_augment.py --dry-run    # 预览，不实际写入
  python3 merge_val_and_augment.py              # 执行合并和增强
  python3 merge_val_and_augment.py --real-multiplier 20  # 现实照片20倍增强
        """
    )
    parser.add_argument(
        "--dataset-root",
        default="dataset_64x64",
        help="数据集根目录（默认 dataset_64x64）",
    )
    parser.add_argument(
        "--real-multiplier",
        type=int,
        default=16,
        help="现实拍摄图片的增强倍数（默认 16）",
    )
    parser.add_argument(
        "--val-multiplier",
        type=int,
        default=8,
        help="普通验证集图片的增强倍数（默认 8）",
    )
    parser.add_argument(
        "--run-tag",
        default=None,
        help="文件名标签（默认使用时间戳）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只统计，不实际写入文件",
    )
    
    args = parser.parse_args()
    
    dataset_root = os.path.abspath(args.dataset_root)
    run_tag = args.run_tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    
    print("=" * 60)
    print("验证集合并与差异化增强")
    print("=" * 60)
    print(f"数据集目录: {dataset_root}")
    print(f"现实照片增强倍数: {args.real_multiplier}")
    print(f"普通验证集增强倍数: {args.val_multiplier}")
    print(f"运行标签: {run_tag}")
    print(f"Albumentations: {'✅ 已安装' if HAS_ALBUMENTATIONS else '❌ 未安装，使用OpenCV'}")
    if args.dry_run:
        print("模式: 🔍 预览（不写入文件）")
    print("=" * 60)
    
    # 构建目录路径
    val_short_dirs = {
        short: os.path.join(dataset_root, "val", short)
        for short in CATEGORY_MAP.keys()
    }
    
    val_dirs = {
        full: os.path.join(dataset_root, "val", full)
        for full in CATEGORY_MAP.values()
    }
    
    output_train_root = os.path.join(dataset_root, "train")
    
    # 收集现实拍摄照片的文件名（用于排除）
    real_photo_names = {}
    for short, input_dir in val_short_dirs.items():
        if os.path.isdir(input_dir):
            names = set(n for _, n in iter_image_files(input_dir))
            real_photo_names[short] = names
            print(f"现实照片 val/{short}: {len(names)} 张")
    
    print()
    
    # Step 1: 处理现实拍摄的照片（强增强）
    print("【步骤1】处理现实拍摄照片（强增强）...")
    real_saved = process_real_photos(
        val_short_dirs=val_short_dirs,
        output_train_root=output_train_root,
        multiplier=args.real_multiplier,
        run_tag=run_tag,
        dry_run=args.dry_run,
    )
    
    print()
    
    # Step 2: 处理普通验证集（基础增强）
    print("【步骤2】处理普通验证集（基础增强）...")
    val_saved = process_regular_val(
        val_dirs=val_dirs,
        real_photo_names=real_photo_names,
        output_train_root=output_train_root,
        multiplier=args.val_multiplier,
        run_tag=run_tag,
        dry_run=args.dry_run,
    )
    
    print()
    print("=" * 60)
    print(f"✨ 完成！")
    print(f"   现实照片增强: {real_saved} 张")
    print(f"   普通验证集增强: {val_saved} 张")
    print(f"   总计新增: {real_saved + val_saved} 张")
    if args.dry_run:
        print("   （预览模式，未实际写入）")
    print("=" * 60)


if __name__ == "__main__":
    main()
