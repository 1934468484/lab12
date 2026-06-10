import pandas as pd
import numpy as np
import joblib
import os
import json
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

os.chdir(os.path.dirname(os.path.dirname(__file__)))

figures_dir = 'XGBoost/figures'
os.makedirs(figures_dir, exist_ok=True)

# 读取数据
val = pd.read_csv('dataSET-valid.csv')
model = joblib.load('XGBoost/model_xgb.pkl')
feature_names = joblib.load('XGBoost/feature_names_xgb.pkl')

# 验证集也需要 One-Hot 编码（与训练集保持一致）
val = pd.get_dummies(val, drop_first=True)

# 对齐列（确保验证集有训练集的所有特征）
for col in feature_names:
    if col not in val.columns:
        val[col] = 0
val = val[feature_names + ['posttest']]

# 预测
X_val = val.drop('posttest', axis=1)
y_val = val['posttest']
y_pred = model.predict(X_val)

# 指标
r2 = r2_score(y_val, y_pred)
mae = mean_absolute_error(y_val, y_pred)
mse = mean_squared_error(y_val, y_pred)
rmse = np.sqrt(mse)

# 保存指标
metrics = {'MSE': mse, 'MAE': mae, 'RMSE': rmse, 'R2': r2}
with open('XGBoost/metrics_valid.json', 'w') as f:
    json.dump(metrics, f, indent=2)

print(f"验证集 R²: {r2:.4f}, MAE: {mae:.4f}")

# 图片1: 散点图
plt.figure(figsize=(8, 8))
plt.scatter(y_val, y_pred, alpha=0.5)
plt.plot([y_val.min(), y_val.max()], [y_val.min(), y_val.max()], 'r--')
plt.xlabel('True Values')
plt.ylabel('Predictions')
plt.title('True vs Predicted (Validation Set)')
plt.tight_layout()
plt.savefig(f'{figures_dir}/valid_scatter.png', dpi=150)
plt.close()
print("✓ valid_scatter.png")

# 图片2: 残差直方图
residuals = y_val - y_pred
plt.figure(figsize=(8, 6))
plt.hist(residuals, bins=50, edgecolor='k', alpha=0.7)
plt.xlabel('Residuals')
plt.ylabel('Frequency')
plt.title('Residuals Distribution (Validation Set)')
plt.tight_layout()
plt.savefig(f'{figures_dir}/valid_residuals.png', dpi=150)
plt.close()
print("✓ valid_residuals.png")

print(f"图片已保存到 {figures_dir}/")