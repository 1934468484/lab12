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
test = pd.read_csv('dataSET-TEST.csv')
model = joblib.load('XGBoost/model_xgb.pkl')
feature_names = joblib.load('XGBoost/feature_names_xgb.pkl')

# 测试集也需要 One-Hot 编码（与训练集保持一致）
test = pd.get_dummies(test, drop_first=True)

# 对齐列（确保测试集有训练集的所有特征）
for col in feature_names:
    if col not in test.columns:
        test[col] = 0
test = test[feature_names + ['posttest']]

# 预测
X_test = test.drop('posttest', axis=1)
y_test = test['posttest']
y_pred = model.predict(X_test)

# 指标
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

# 保存指标
metrics = {'MSE': mse, 'MAE': mae, 'RMSE': rmse, 'R2': r2}
with open('XGBoost/metrics_test.json', 'w') as f:
    json.dump(metrics, f, indent=2)

print(f"测试集 R²: {r2:.4f}, MAE: {mae:.4f}")

# 图片1: 特征重要性（测试集也显示）
importance = model.feature_importances_
sorted_idx = np.argsort(importance)[::-1]
sorted_names = [feature_names[i] for i in sorted_idx]
sorted_importance = importance[sorted_idx]

fig_height = max(6, len(sorted_importance) * 0.4)
plt.figure(figsize=(10, fig_height))
plt.barh(range(len(sorted_importance)), sorted_importance)
plt.yticks(range(len(sorted_importance)), sorted_names)
plt.xlabel('Feature Importance')
plt.title(f'Feature Importance (XGBoost) - {len(sorted_importance)} features')
plt.tight_layout()
plt.savefig(f'{figures_dir}/test_feature_importance.png', dpi=150)
plt.close()
print("✓ test_feature_importance.png")

# 图片2: 散点图
plt.figure(figsize=(8, 8))
plt.scatter(y_test, y_pred, alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel('True Values')
plt.ylabel('Predictions')
plt.title('True vs Predicted (Test Set)')
plt.tight_layout()
plt.savefig(f'{figures_dir}/test_scatter.png', dpi=150)
plt.close()
print("✓ test_scatter.png")

# 图片3: 残差直方图
residuals = y_test - y_pred
plt.figure(figsize=(8, 6))
plt.hist(residuals, bins=50, edgecolor='k', alpha=0.7)
plt.xlabel('Residuals')
plt.ylabel('Frequency')
plt.title('Residuals Distribution (Test Set)')
plt.tight_layout()
plt.savefig(f'{figures_dir}/test_residuals.png', dpi=150)
plt.close()
print("✓ test_residuals.png")

print(f"图片已保存到 {figures_dir}/")