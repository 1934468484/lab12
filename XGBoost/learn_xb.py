import pandas as pd
import numpy as np
import joblib
import os
import json
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

os.chdir(os.path.dirname(os.path.dirname(__file__)))

# 创建图片文件夹
figures_dir = 'XGBoost/figures'
os.makedirs(figures_dir, exist_ok=True)

# 1. 读取训练集
print("读取训练集...")
train = pd.read_csv('dataSET-learn.csv')
print(f"训练集大小: {train.shape}")

# 2. One-Hot编码（XGBoost 必须！）
print("One-Hot编码...")
train = pd.get_dummies(train, drop_first=True)
print(f"编码后特征数: {train.shape[1] - 1}")

# 3. 分离特征和目标
X = train.drop('posttest', axis=1)
y = train['posttest']

# 4. 训练 XGBoost 模型
print("训练 XGBoost 模型...")
model = xgb.XGBRegressor(
    n_estimators=100,      # 树的数量
    learning_rate=0.1,     # 学习率
    max_depth=5,           # 树的最大深度
    random_state=42
)
model.fit(X, y)

# 5. 预测和评估
y_pred = model.predict(X)
r2 = r2_score(y, y_pred)
mae = mean_absolute_error(y, y_pred)
mse = mean_squared_error(y, y_pred)
rmse = np.sqrt(mse)

# 6. 保存指标
metrics = {'MSE': mse, 'MAE': mae, 'RMSE': rmse, 'R2': r2}
with open('XGBoost/metrics_learn.json', 'w') as f:
    json.dump(metrics, f, indent=2)

print(f"\n训练集 R²: {r2:.4f}, MAE: {mae:.4f}")

# 7. 保存模型和特征列名
joblib.dump(model, 'XGBoost/model_xgb.pkl')
joblib.dump(X.columns.tolist(), 'XGBoost/feature_names_xgb.pkl')

print(f"特征数: {X.shape[1]}\n")

# ========== 图片1: 特征重要性 ==========
importance = model.feature_importances_

# 按重要性排序（显示全部）
sorted_idx = np.argsort(importance)[::-1]
sorted_names = [X.columns[i] for i in sorted_idx]
sorted_importance = importance[sorted_idx]

fig_height = max(6, len(sorted_importance) * 0.4)
plt.figure(figsize=(10, fig_height))
plt.barh(range(len(sorted_importance)), sorted_importance)
plt.yticks(range(len(sorted_importance)), sorted_names)
plt.xlabel('Feature Importance')
plt.title(f'Feature Importance (XGBoost) - {len(sorted_importance)} features')
plt.tight_layout()
plt.savefig(f'{figures_dir}/learn_feature_importance.png', dpi=150)
plt.close()
print("✓ learn_feature_importance.png")

# ========== 图片2: 散点图 ==========
plt.figure(figsize=(8, 8))
plt.scatter(y, y_pred, alpha=0.3)
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--')
plt.xlabel('True Values')
plt.ylabel('Predictions')
plt.title('True vs Predicted (Training Set)')
plt.tight_layout()
plt.savefig(f'{figures_dir}/learn_scatter.png', dpi=150)
plt.close()
print("✓ learn_scatter.png")

# ========== 图片3: 残差直方图 ==========
residuals = y - y_pred
plt.figure(figsize=(8, 6))
plt.hist(residuals, bins=50, edgecolor='k', alpha=0.7)
plt.xlabel('Residuals')
plt.ylabel('Frequency')
plt.title('Residuals Distribution (Training Set)')
plt.tight_layout()
plt.savefig(f'{figures_dir}/learn_residuals.png', dpi=150)
plt.close()
print("✓ learn_residuals.png")

print(f"\n所有图片已保存到 {figures_dir}/")