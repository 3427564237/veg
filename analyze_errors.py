#!/usr/bin/env python3
"""简单的错误分析脚本"""

import json
import os
from pathlib import Path
import numpy as np
import tensorflow as tf

MODEL_DIR = Path("simple/model_final")
TEST_DIR = Path("dataset_64x64/test")
OUT_DIR = MODEL_DIR / "errors_test"


def main():
    # 加载模型
    model = tf.keras.models.load_model(MODEL_DIR / "saved_model")
    labels = json.loads((MODEL_DIR / "labels.json").read_text())
    class_names = labels["class_names"]
    
    # 加载测试数据
    test_ds = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR,
        image_size=(64, 64),
        batch_size=32,
        shuffle=False,
        label_mode="int",
    )
    
    # 获取文件路径
    file_paths = test_ds.file_paths
    
    # 归一化
    normalization = tf.keras.layers.Rescaling(1./255)
    test_ds_norm = test_ds.map(lambda x, y: (normalization(x), y))
    
    # 预测
    all_preds = []
    all_labels = []
    all_probs = []
    
    for images, labels_batch in test_ds_norm:
        logits = model.predict(images, verbose=0)
        probs = tf.nn.softmax(logits, axis=-1).numpy()
        preds = np.argmax(probs, axis=-1)
        all_preds.extend(preds.tolist())
        all_labels.extend(labels_batch.numpy().tolist())
        all_probs.extend(probs.tolist())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # 统计
    correct = all_preds == all_labels
    accuracy = np.mean(correct)
    
    print("=" * 60)
    print(f"测试集总样本数: {len(all_labels)}")
    print(f"正确数: {np.sum(correct)}")
    print(f"错误数: {np.sum(~correct)}")
    print(f"准确率: {accuracy * 100:.2f}%")
    print("=" * 60)
    
    # 每类统计
    print("\n每类准确率:")
    for i, name in enumerate(class_names):
        mask = all_labels == i
        class_correct = correct[mask]
        class_acc = np.mean(class_correct) if len(class_correct) > 0 else 0
        print(f"  {name}: {np.sum(class_correct)}/{np.sum(mask)} = {class_acc*100:.2f}%")
    
    # 混淆矩阵
    print("\n混淆矩阵 (行=真实, 列=预测):")
    cm = np.zeros((5, 5), dtype=int)
    for t, p in zip(all_labels, all_preds):
        cm[t, p] += 1
    
    print(f"{'':>10}", end="")
    for name in class_names:
        print(f"{name[:6]:>8}", end="")
    print()
    for i, name in enumerate(class_names):
        print(f"{name:>10}", end="")
        for j in range(5):
            print(f"{cm[i,j]:>8}", end="")
        print()
    
    # 错误样本
    errors_idx = np.where(~correct)[0]
    print(f"\n错误样本 ({len(errors_idx)} 个):")
    
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    
    error_details = []
    for idx in errors_idx:
        true_label = class_names[all_labels[idx]]
        pred_label = class_names[all_preds[idx]]
        confidence = all_probs[idx][all_preds[idx]]
        file_path = file_paths[idx]
        error_details.append({
            "file": file_path,
            "true": true_label,
            "pred": pred_label,
            "confidence": float(confidence),
        })
        print(f"  {Path(file_path).name}: 真实={true_label}, 预测={pred_label}, 置信度={confidence:.2%}")
    
    # 保存错误报告
    report = {
        "total": len(all_labels),
        "correct": int(np.sum(correct)),
        "errors": int(np.sum(~correct)),
        "accuracy": float(accuracy),
        "class_accuracy": {
            name: float(np.mean(correct[all_labels == i])) if np.sum(all_labels == i) > 0 else 0
            for i, name in enumerate(class_names)
        },
        "confusion_matrix": cm.tolist(),
        "error_details": error_details,
    }
    
    (OUT_DIR / "error_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\n报告已保存到: {OUT_DIR / 'error_report.json'}")


if __name__ == "__main__":
    main()
