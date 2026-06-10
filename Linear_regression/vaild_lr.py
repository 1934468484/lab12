import pandas as pd
import numpy as np
import joblib
import os
import json
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# 切换到项目根目录
os.chdir(os.path.dirname(os.path.dirname(__file__)))

# 图片文件夹
figures_dir = 'Linear_regression/figures'
os.makedirs(figures_dir, exist_ok=True)

print("=" * 50)
print("线性回归 - 验证集评估")
print("=" * 50)

# 1. 读取数据
print("读取验证集...")
val = pd.read_csv('dataSET-valid.csv')
model = joblib.load('Linear_regression/model_lr.pkl')
feature_names = joblib.load('Linear_regression/feature_names_lr.pkl')

# 2. 编码验证集
val_encoded = pd.get_dummies(val, drop_first=True)

# 3. 对齐列
for col in feature_names:
    if col not in val_encoded.columns:
        val_encoded[col] = 0
val_encoded = val_encoded[feature_names + ['posttest']]

# 4. 预测
X_val = val_encoded.drop('posttest', axis=1)
y_val = val_encoded['posttest']
y_pred = model.predict(X_val)

# 5. 指标
mse = mean_squared_error(y_val, y_pred)
mae = mean_absolute_error(y_val, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_val, y_pred)

# 6. 保存指标
metrics = {'MSE': mse, 'MAE': mae, 'RMSE': rmse, 'R2': r2}
with open('Linear_regression/metrics_valid.json', 'w') as f:
    json.dump(metrics, f, indent=2)

print(f"\n验证集评估结果:")
print(f"  MSE: {mse:.4f}")
print(f"  MAE: {mae:.4f}")
print(f"  RMSE: {rmse:.4f}")
print(f"  R²: {r2:.4f}")

# ========== 图片1: 系数条形图 ==========
print("\n生成系数条形图...")

coefs = model.coef_
sorted_idx = np.argsort(np.abs(coefs))[::-1][:15]
sorted_names = [feature_names[i] for i in sorted_idx]
sorted_coefs = coefs[sorted_idx]

plt.figure(figsize=(10, 6))
plt.barh(range(len(sorted_coefs)), sorted_coefs)
plt.yticks(range(len(sorted_coefs)), sorted_names)
plt.xlabel('Coefficient Value')
plt.title('Top 15 Feature Coefficients (Validation Set)')
plt.tight_layout()
plt.savefig(f'{figures_dir}/valid_coefficients.png', dpi=150)
plt.close()
print("  ✓ valid_coefficients.png")

# ========== 图片2: 散点图 ==========
plt.figure(figsize=(8, 8))
plt.scatter(y_val, y_pred, alpha=0.5)
min_val = min(y_val.min(), y_pred.min())
max_val = max(y_val.max(), y_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--')
plt.xlabel('True Values')
plt.ylabel('Predictions')
plt.title('True vs Predicted (Validation Set)')
plt.tight_layout()
plt.savefig(f'{figures_dir}/valid_scatter.png', dpi=150)
plt.close()
print("  ✓ valid_scatter.png")

# ========== 图片3: 残差直方图 ==========
residuals = y_val - y_pred
plt.figure(figsize=(8, 6))
plt.hist(residuals, bins=50, edgecolor='k', alpha=0.7)
plt.xlabel('Residuals')
plt.ylabel('Frequency')
plt.title('Residuals Distribution (Validation Set)')
plt.tight_layout()
plt.savefig(f'{figures_dir}/valid_residuals.png', dpi=150)
plt.close()
print("  ✓ valid_residuals.png")

print(f"\n图片已保存到 {figures_dir}/")