#!/usr/bin/env python3
"""
轻量级训练脚本：直接从目录加载图片，避免内存溢出

用法：
  python3 train_from_dir.py --epochs 60 --out-dir simple/model_final
"""

import argparse
import json
from pathlib import Path
from datetime import datetime

import tensorflow as tf
import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description="从目录直接训练（避免OOM）")
    p.add_argument("--train-dir", type=Path, default=Path("dataset_64x64/train"))
    p.add_argument("--test-dir", type=Path, default=Path("dataset_64x64/test"))
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--l2", type=float, default=5e-5)
    p.add_argument("--dropout-rate", type=float, default=0.2)
    p.add_argument("--conv-dropout-rate", type=float, default=0.1)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=Path, default=Path("simple/model_final"))
    return p.parse_args()


def build_model(input_shape, num_classes, dropout_rate, conv_dropout_rate, l2):
    reg = tf.keras.regularizers.l2(l2) if l2 > 0 else None
    
    inputs = tf.keras.Input(shape=input_shape, name="images")
    x = inputs
    
    # Conv Block 1
    x = tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu", kernel_regularizer=reg)(x)
    x = tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu", kernel_regularizer=reg)(x)
    x = tf.keras.layers.MaxPooling2D(2)(x)
    if conv_dropout_rate > 0:
        x = tf.keras.layers.SpatialDropout2D(conv_dropout_rate)(x)
    
    # Conv Block 2
    x = tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu", kernel_regularizer=reg)(x)
    x = tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu", kernel_regularizer=reg)(x)
    x = tf.keras.layers.MaxPooling2D(2)(x)
    if conv_dropout_rate > 0:
        x = tf.keras.layers.SpatialDropout2D(conv_dropout_rate)(x)
    
    # FC
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(128, activation="relu", kernel_regularizer=reg)(x)
    x = tf.keras.layers.Dropout(dropout_rate)(x)
    outputs = tf.keras.layers.Dense(num_classes, kernel_regularizer=reg)(x)
    
    return tf.keras.Model(inputs=inputs, outputs=outputs)


def augment(image, label):
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, 0.08)
    image = tf.image.random_contrast(image, 0.9, 1.1)
    image = tf.clip_by_value(image, 0.0, 1.0)
    return image, label


def main():
    args = parse_args()
    tf.keras.utils.set_random_seed(args.seed)
    
    # GPU memory growth
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except:
            pass
    
    print("=" * 60)
    print("轻量级训练（直接从目录加载）")
    print("=" * 60)
    
    # 使用 image_dataset_from_directory 流式加载
    train_ds = tf.keras.utils.image_dataset_from_directory(
        args.train_dir,
        image_size=(64, 64),
        batch_size=args.batch_size,
        shuffle=True,
        seed=args.seed,
        label_mode="int",
    )
    
    test_ds = tf.keras.utils.image_dataset_from_directory(
        args.test_dir,
        image_size=(64, 64),
        batch_size=args.batch_size,
        shuffle=False,
        label_mode="int",
    )
    
    class_names = train_ds.class_names
    num_classes = len(class_names)
    print(f"类别: {class_names}")
    print(f"训练样本: {sum(1 for _ in train_ds.unbatch())} 张")
    
    # 归一化
    normalization = tf.keras.layers.Rescaling(1./255)
    
    # 训练集：归一化 + 增强
    train_ds = train_ds.map(lambda x, y: (normalization(x), y), num_parallel_calls=tf.data.AUTOTUNE)
    train_ds = train_ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    
    # 测试集：仅归一化
    test_ds = test_ds.map(lambda x, y: (normalization(x), y), num_parallel_calls=tf.data.AUTOTUNE)
    test_ds = test_ds.prefetch(tf.data.AUTOTUNE)
    
    # 构建模型
    model = build_model(
        input_shape=(64, 64, 3),
        num_classes=num_classes,
        dropout_rate=args.dropout_rate,
        conv_dropout_rate=args.conv_dropout_rate,
        l2=args.l2,
    )
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    
    model.summary()
    
    # 回调
    callbacks = [
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
    ]
    
    # 训练
    history = model.fit(
        train_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=1,
    )
    
    # 评估
    print("\n" + "=" * 60)
    print("测试集评估：")
    eval_result = model.evaluate(test_ds, return_dict=True)
    print(f"测试准确率: {eval_result['accuracy']*100:.2f}%")
    print(f"测试损失: {eval_result['loss']:.4f}")
    
    # 保存
    args.out_dir.mkdir(parents=True, exist_ok=True)
    
    model.save(args.out_dir / "saved_model")
    
    # 保存配置
    config = {
        "train_dir": str(args.train_dir),
        "test_dir": str(args.test_dir),
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "l2": args.l2,
        "dropout_rate": args.dropout_rate,
        "conv_dropout_rate": args.conv_dropout_rate,
        "label_smoothing": args.label_smoothing,
        "seed": args.seed,
        "class_names": class_names,
        "test_accuracy": float(eval_result["accuracy"]),
        "test_loss": float(eval_result["loss"]),
        "timestamp": datetime.now().isoformat(),
    }
    (args.out_dir / "args.json").write_text(json.dumps(config, indent=2, ensure_ascii=False))
    
    # 保存标签
    labels = {
        "class_names": class_names,
        "index_to_class_name": {str(i): name for i, name in enumerate(class_names)},
        "input_shape": [64, 64, 3],
        "num_classes": num_classes,
    }
    (args.out_dir / "labels.json").write_text(json.dumps(labels, indent=2, ensure_ascii=False))
    
    # 保存历史
    history_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    (args.out_dir / "history.json").write_text(json.dumps(history_dict, indent=2, ensure_ascii=False))
    
    print(f"\n✅ 模型已保存到: {args.out_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
