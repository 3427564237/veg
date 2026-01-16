#!/usr/bin/env python3
"""
绘制最终模型训练曲线和混淆矩阵
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 非交互式后端

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

def plot_training_curves():
    """绘制训练曲线"""
    with open('simple/model_final/history.json', 'r') as f:
        history = json.load(f)
    
    epochs = range(1, len(history['loss']) + 1)
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # 1. Loss曲线
    ax1 = axes[0]
    ax1.plot(epochs, history['loss'], 'b-', linewidth=2, label='Training Loss')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training Loss Curve', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # 2. Accuracy曲线
    ax2 = axes[1]
    acc = [a * 100 for a in history['accuracy']]
    ax2.plot(epochs, acc, 'g-', linewidth=2, label='Training Accuracy')
    ax2.axhline(y=99.30, color='r', linestyle='--', linewidth=1.5, label='Test Accuracy (99.30%)')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.set_title('Training Accuracy Curve', fontsize=14, fontweight='bold')
    ax2.set_ylim([85, 100.5])
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    # 3. Learning Rate曲线
    ax3 = axes[2]
    ax3.plot(epochs, history['lr'], 'm-', linewidth=2, label='Learning Rate')
    ax3.set_xlabel('Epoch', fontsize=12)
    ax3.set_ylabel('Learning Rate', fontsize=12)
    ax3.set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
    ax3.set_yscale('log')
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    
    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=150, bbox_inches='tight')
    print('✅ 训练曲线已保存: training_curves.png')


def plot_confusion_matrix():
    """绘制混淆矩阵"""
    with open('simple/model_final/errors_test/error_report.json', 'r') as f:
        report = json.load(f)
    
    cm = np.array(report['confusion_matrix'])
    classes = ['Carrot', 'Ginger', 'Onion', 'Potato', 'Radish']
    classes_cn = ['胡萝卜', '生姜', '洋葱', '土豆', '萝卜']
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # 绘制热力图
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    
    # 设置标签
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=classes,
           yticklabels=classes,
           ylabel='True Label',
           xlabel='Predicted Label')
    
    ax.set_title(f'Confusion Matrix (Test Accuracy: {report["accuracy"]*100:.2f}%)', 
                 fontsize=14, fontweight='bold')
    
    # 旋转x轴标签
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    
    # 在格子中显示数值
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
    print('✅ 混淆矩阵已保存: confusion_matrix.png')


def plot_class_accuracy():
    """绘制各类别准确率柱状图"""
    with open('simple/model_final/errors_test/error_report.json', 'r') as f:
        report = json.load(f)
    
    classes = list(report['class_accuracy'].keys())
    accuracies = [v * 100 for v in report['class_accuracy'].values()]
    
    fig, ax = plt.subplots(figsize=(10, 5))
    
    colors = ['#FF6B6B', '#FFE66D', '#4ECDC4', '#95E1D3', '#A8E6CF']
    bars = ax.bar(classes, accuracies, color=colors, edgecolor='black', linewidth=1.2)
    
    # 在柱子上显示数值
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        ax.annotate(f'{acc:.2f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom',
                    fontsize=12, fontweight='bold')
    
    ax.set_ylabel('Accuracy (%)', fontsize=12)
    ax.set_xlabel('Vegetable Class', fontsize=12)
    ax.set_title('Per-Class Test Accuracy', fontsize=14, fontweight='bold')
    ax.set_ylim([95, 101])
    ax.axhline(y=99.30, color='red', linestyle='--', linewidth=1.5, 
               label=f'Overall: {report["accuracy"]*100:.2f}%')
    ax.legend(loc='lower right')
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('class_accuracy.png', dpi=150, bbox_inches='tight')
    print('✅ 类别准确率已保存: class_accuracy.png')


def plot_summary():
    """绘制综合结果图"""
    with open('simple/model_final/history.json', 'r') as f:
        history = json.load(f)
    with open('simple/model_final/errors_test/error_report.json', 'r') as f:
        report = json.load(f)
    
    fig = plt.figure(figsize=(14, 10))
    
    # 1. 训练Loss和Accuracy (左上)
    ax1 = fig.add_subplot(2, 2, 1)
    epochs = range(1, len(history['loss']) + 1)
    ax1.plot(epochs, history['loss'], 'b-', linewidth=2, label='Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss', color='b')
    ax1.tick_params(axis='y', labelcolor='b')
    ax1_twin = ax1.twinx()
    acc = [a * 100 for a in history['accuracy']]
    ax1_twin.plot(epochs, acc, 'g-', linewidth=2, label='Accuracy')
    ax1_twin.set_ylabel('Accuracy (%)', color='g')
    ax1_twin.tick_params(axis='y', labelcolor='g')
    ax1.set_title('Training Progress', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # 2. 混淆矩阵 (右上)
    ax2 = fig.add_subplot(2, 2, 2)
    cm = np.array(report['confusion_matrix'])
    classes = ['Carrot', 'Ginger', 'Onion', 'Potato', 'Radish']
    im = ax2.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax2, shrink=0.8)
    ax2.set_xticks(np.arange(len(classes)))
    ax2.set_yticks(np.arange(len(classes)))
    ax2.set_xticklabels(classes, rotation=45, ha='right')
    ax2.set_yticklabels(classes)
    ax2.set_xlabel('Predicted')
    ax2.set_ylabel('True')
    ax2.set_title(f'Confusion Matrix (Acc: {report["accuracy"]*100:.2f}%)', fontsize=12, fontweight='bold')
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax2.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=10)
    
    # 3. 各类别准确率 (左下)
    ax3 = fig.add_subplot(2, 2, 3)
    classes_short = ['Carrot', 'Ginger', 'Onion', 'Potato', 'Radish']
    accuracies = [report['class_accuracy'][c] * 100 for c in classes_short]
    colors = ['#FF6B6B', '#FFE66D', '#4ECDC4', '#95E1D3', '#A8E6CF']
    bars = ax3.bar(classes_short, accuracies, color=colors, edgecolor='black')
    for bar, acc in zip(bars, accuracies):
        ax3.annotate(f'{acc:.1f}%', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha='center', fontsize=10, fontweight='bold')
    ax3.set_ylim([95, 101])
    ax3.set_ylabel('Accuracy (%)')
    ax3.set_title('Per-Class Accuracy', fontsize=12, fontweight='bold')
    ax3.axhline(y=99.30, color='red', linestyle='--', label='Overall: 99.30%')
    ax3.legend()
    ax3.grid(axis='y', alpha=0.3)
    
    # 4. 结果摘要 (右下)
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.axis('off')
    summary_text = f"""
    ╔══════════════════════════════════════╗
    ║     Vegetable Classification CNN     ║
    ║          Final Results               ║
    ╠══════════════════════════════════════╣
    ║                                      ║
    ║  Training Samples:     64,056        ║
    ║  Test Samples:            857        ║
    ║                                      ║
    ║  Training Epochs:          60        ║
    ║  Final Train Loss:      0.023        ║
    ║  Final Train Acc:      99.89%        ║
    ║                                      ║
    ║  ┌────────────────────────────┐      ║
    ║  │  TEST ACCURACY: 99.30%    │      ║
    ║  │  Correct: 851 / 857       │      ║
    ║  │  Errors:  6               │      ║
    ║  └────────────────────────────┘      ║
    ║                                      ║
    ║  Improvement: 96.48% → 99.30%        ║
    ║               (+2.82%)               ║
    ║                                      ║
    ╚══════════════════════════════════════╝
    """
    ax4.text(0.5, 0.5, summary_text, transform=ax4.transAxes, fontsize=11,
             verticalalignment='center', horizontalalignment='center',
             fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    plt.suptitle('Deep Learning Vegetable Classification - Training Summary', 
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('training_summary.png', dpi=150, bbox_inches='tight')
    print('✅ 综合结果图已保存: training_summary.png')


if __name__ == '__main__':
    print('🎨 正在生成训练可视化图表...\n')
    
    plot_training_curves()
    plot_confusion_matrix()
    plot_class_accuracy()
    plot_summary()
    
    print('\n📊 所有图表生成完成!')
    print('   - training_curves.png   : 训练曲线(Loss/Accuracy/LR)')
    print('   - confusion_matrix.png  : 混淆矩阵')
    print('   - class_accuracy.png    : 各类别准确率')
    print('   - training_summary.png  : 综合结果图')
