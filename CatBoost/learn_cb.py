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
train = pd.read_csv('dataSET-learn.csv')
print(f"训练集大小: {train.shape}")

# 指定分类特征
cat_features = ['school_level', 'school_setting', 'school_type', 
                'teaching_method', 'gender', 'lunch', 'class_size']

# 分离特征和目标
X = train.drop('posttest', axis=1)
y = train['posttest']

# 训练模型
model = CatBoostRegressor(
    cat_features=cat_features,
    iterations=500,
    learning_rate=0.1,
    depth=6,
    verbose=False,
    random_seed=42
)
model.fit(X, y)

# 预测和评估
y_pred = model.predict(X)
r2 = r2_score(y, y_pred)
mae = mean_absolute_error(y, y_pred)
mse = mean_squared_error(y, y_pred)
rmse = np.sqrt(mse)

# 保存指标
metrics = {'MSE': mse, 'MAE': mae, 'RMSE': rmse, 'R2': r2}
with open('CatBoost/metrics_learn.json', 'w') as f:
    json.dump(metrics, f, indent=2)

print(f"训练集 R²: {r2:.4f}, MAE: {mae:.4f}")

# 保存模型和特征信息
model.save_model('CatBoost/model_cb.cbm')
joblib.dump(cat_features, 'CatBoost/cat_features.pkl')
joblib.dump(X.columns.tolist(), 'CatBoost/feature_names_cb.pkl')

# ========== 图片1: 特征重要性==========
importance = model.get_feature_importance()

# 按重要性排序
sorted_idx = np.argsort(importance)[::-1]
sorted_names = [X.columns[i] for i in sorted_idx]
sorted_importance = importance[sorted_idx]

# 动态调整图片高度
fig_height = max(6, len(sorted_importance) * 0.4)
plt.figure(figsize=(10, fig_height))
plt.barh(range(len(sorted_importance)), sorted_importance)
plt.yticks(range(len(sorted_importance)), sorted_names)
plt.xlabel('Feature Importance')
plt.title(f'Feature Importance (CatBoost) - {len(sorted_importance)} features')
plt.tight_layout()
plt.savefig(f'{figures_dir}/learn_feature_importance.png', dpi=150)
plt.close()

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

print(f"图片已保存到 {figures_dir}/")
print(f"特征重要性图包含 {len(sorted_importance)} 个特征")