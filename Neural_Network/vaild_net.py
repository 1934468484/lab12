import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tensorflow as tf
import joblib

# 获取项目根目录
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)

# 文件夹路径
models_dir = os.path.join(project_root, 'Neural_Network', 'models')
figures_dir = os.path.join(project_root, 'Neural_Network', 'figures')
metrics_dir = os.path.join(project_root, 'Neural_Network', 'metrics')

os.makedirs(figures_dir, exist_ok=True)

print("=" * 70)
print("神经网络 (MLP) - 验证集评估")
print("=" * 70)

# ========== 1. 加载数据 ==========
print("\n1. 加载验证集...")
val = pd.read_csv(os.path.join(project_root, 'dataSET-valid.csv'))
print(f"验证集大小: {val.shape}")

# ========== 2. One-Hot 编码 ==========
print("\n2. One-Hot 编码...")
categorical_cols = val.select_dtypes(include=['object']).columns.tolist()
val_encoded = pd.get_dummies(val, columns=categorical_cols, drop_first=True)

# ========== 3. 加载模型和标准化器 ==========
print("\n3. 加载模型...")
model = tf.keras.models.load_model(os.path.join(models_dir, 'model_net.keras'))
scaler = joblib.load(os.path.join(models_dir, 'scaler.pkl'))
feature_names = joblib.load(os.path.join(models_dir, 'feature_names_net.pkl'))

print(f"模型加载成功！特征数: {len(feature_names)}")

# ========== 4. 对齐列 ==========
print("\n4. 对齐特征列...")
for col in feature_names:
    if col not in val_encoded.columns:
        val_encoded[col] = 0
val_encoded = val_encoded[feature_names + ['posttest']]

# ========== 5. 准备数据 ==========
X_val = val_encoded.drop('posttest', axis=1)
y_val = val_encoded['posttest']

# 标准化
X_val_scaled = scaler.transform(X_val)

# ========== 6. 预测 ==========
print("\n5. 预测...")
y_pred = model.predict(X_val_scaled).flatten()

# ========== 7. 计算指标 ==========
rmse = np.sqrt(mean_squared_error(y_val, y_pred))
mae = mean_absolute_error(y_val, y_pred)
r2 = r2_score(y_val, y_pred)

print(f"\n验证集结果:")
print(f"  RMSE: {rmse:.4f}")
print(f"  MAE: {mae:.4f}")
print(f"  R²: {r2:.4f}")

# 保存指标
metrics = {
    'rmse': float(rmse),
    'mae': float(mae),
    'r2': float(r2)
}
with open(os.path.join(metrics_dir, 'metrics_valid.json'), 'w') as f:
    json.dump(metrics, f, indent=2)

print(f"\n指标已保存到 {metrics_dir}/metrics_valid.json")

# ========== 8. 生成图片 ==========
print("\n6. 生成图片...")

# 图1: 散点图
plt.figure(figsize=(8, 8))
plt.scatter(y_val, y_pred, alpha=0.3, s=20, c='steelblue')
min_val = min(y_val.min(), y_pred.min())
max_val = max(y_val.max(), y_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
plt.xlabel('True Values')
plt.ylabel('Predictions')
plt.title(f'MLP: Validation Set\nR² = {r2:.4f}, MAE = {mae:.2f}')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'valid_scatter.png'), dpi=150)
plt.close()
print("  ✓ valid_scatter.png")

# 图2: 残差直方图
residuals = y_val - y_pred
plt.figure(figsize=(10, 6))
plt.hist(residuals, bins=50, edgecolor='k', alpha=0.7, color='coral')
plt.xlabel('Residuals')
plt.ylabel('Frequency')
plt.title(f'Residuals Distribution (Validation Set)\nMean = {residuals.mean():.4f}, Std = {residuals.std():.4f}')
plt.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Error')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'valid_residuals.png'), dpi=150)
plt.close()
print("  ✓ valid_residuals.png")

# 图3: 残差 vs 预测值
plt.figure(figsize=(10, 6))
plt.scatter(y_pred, residuals, alpha=0.3, s=20, c='steelblue')
plt.axhline(y=0, color='red', linestyle='--', linewidth=2)
plt.xlabel('Predicted Values')
plt.ylabel('Residuals')
plt.title('Residuals vs Predicted Values (Validation Set)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'valid_residuals_vs_pred.png'), dpi=150)
plt.close()
print("  ✓ valid_residuals_vs_pred.png")

print("\n" + "=" * 70)
print("验证集评估完成!")
print("=" * 70)