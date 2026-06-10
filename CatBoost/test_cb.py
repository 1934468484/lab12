import pandas as pd
import numpy as np
import joblib
import os
import json
import matplotlib.pyplot as plt
from catboost import CatBoostRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

os.chdir(os.path.dirname(os.path.dirname(__file__)))

figures_dir = 'CatBoost/figures'
os.makedirs(figures_dir, exist_ok=True)

# 读取数据
test = pd.read_csv('dataSET-TEST.csv')
model = CatBoostRegressor()
model.load_model('CatBoost/model_cb.cbm')
feature_names = joblib.load('CatBoost/feature_names_cb.pkl')

# 确保列顺序一致
X_test = test[feature_names]
y_test = test['posttest']

# 预测
y_pred = model.predict(X_test)

# 指标
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

# 保存指标
metrics = {'MSE': mse, 'MAE': mae, 'RMSE': rmse, 'R2': r2}
with open('CatBoost/metrics_test.json', 'w') as f:
    json.dump(metrics, f, indent=2)

print(f"测试集 R²: {r2:.4f}, MAE: {mae:.4f}")

# ========== 图片1: 特征重要性（显示全部特征）==========
importance = model.get_feature_importance()

# 按重要性排序（取全部）
sorted_idx = np.argsort(importance)[::-1]
sorted_names = [feature_names[i] for i in sorted_idx]
sorted_importance = importance[sorted_idx]

# 动态调整图片高度
fig_height = max(6, len(sorted_importance) * 0.4)
plt.figure(figsize=(10, fig_height))
plt.barh(range(len(sorted_importance)), sorted_importance)
plt.yticks(range(len(sorted_importance)), sorted_names)
plt.xlabel('Feature Importance')
plt.title(f'Feature Importance (CatBoost) - {len(sorted_importance)} features')
plt.tight_layout()
plt.savefig(f'{figures_dir}/test_feature_importance.png', dpi=150)
plt.close()

# ========== 图片2: 散点图 ==========
plt.figure(figsize=(8, 8))
plt.scatter(y_test, y_pred, alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel('True Values')
plt.ylabel('Predictions')
plt.title('True vs Predicted (Test Set)')
plt.tight_layout()
plt.savefig(f'{figures_dir}/test_scatter.png', dpi=150)
plt.close()

# ========== 图片3: 残差直方图 ==========
residuals = y_test - y_pred
plt.figure(figsize=(8, 6))
plt.hist(residuals, bins=50, edgecolor='k', alpha=0.7)
plt.xlabel('Residuals')
plt.ylabel('Frequency')
plt.title('Residuals Distribution (Test Set)')
plt.tight_layout()
plt.savefig(f'{figures_dir}/test_residuals.png', dpi=150)
plt.close()

print(f"图片已保存到 {figures_dir}/")
print(f"特征重要性图包含 {len(sorted_importance)} 个特征")