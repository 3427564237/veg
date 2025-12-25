import tensorflow as tf
print("VS Code 容器开发环境已就绪！")

print(f"TensorFlow 版本: {tf.__version__}")

# 验证 GPU
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"✅ 成功！发现 {len(gpus)} 个 GPU 加速器")
else:
    print("❌ 警告：未发现 GPU，请检查挂载路径")