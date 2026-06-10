import pandas as pd
import numpy as np
import joblib
import os
import json
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# 切换到项目根目录
os.chdir(os.path.dirname(os.path.dirname(__file__)))

# 创建图片文件夹
figures_dir = 'Linear_regression/figures'
os.makedirs(figures_dir, exist_ok=True)

# 1. 读取训练集
print("=" * 50)
print("线性回归 - 训练")
print("=" * 50)

print("读取训练集...")
train = pd.read_csv('dataSET-learn.csv')
print(f"训练集大小: {train.shape}")

# 2. One-Hot编码
print("One-Hot编码...")
train = pd.get_dummies(train, drop_first=True)
print(f"编码后特征数: {train.shape[1] - 1}")

# 3. 分离特征和目标
X = train.drop('posttest', axis=1)
y = train['posttest']

# 4. 训练模型
print("训练线性回归模型...")
model = LinearRegression()
model.fit(X, y)

# 5. 训练集预测和评估
y_pred = model.predict(X)

mse = mean_squared_error(y, y_pred)
mae = mean_absolute_error(y, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y, y_pred)

# 6. 保存指标
metrics = {'MSE': mse, 'MAE': mae, 'RMSE': rmse, 'R2': r2}
with open('Linear_regression/metrics_learn.json', 'w') as f:
    json.dump(metrics, f, indent=2)

print(f"\n训练集评估结果:")
print(f"  MSE: {mse:.4f}")
print(f"  MAE: {mae:.4f}")
print(f"  RMSE: {rmse:.4f}")
print(f"  R²: {r2:.4f}")

# 7. 保存模型和特征列名
joblib.dump(model, 'Linear_regression/model_lr.pkl')
joblib.dump(X.columns.tolist(), 'Linear_regression/feature_names_lr.pkl')

print(f"\n训练完成!")
print(f"特征数: {X.shape[1]}")
print(f"截距: {model.intercept_:.4f}")

# ========== 图片1: 系数条形图（特征权重）==========
print("\n生成系数条形图...")

feature_names = X.columns.tolist()
coefs = model.coef_

# 取系数绝对值最大的前15个
sorted_idx = np.argsort(np.abs(coefs))[::-1][:15]
sorted_names = [feature_names[i] for i in sorted_idx]
sorted_coefs = coefs[sorted_idx]

plt.figure(figsize=(10, 6))
plt.barh(range(len(sorted_coefs)), sorted_coefs)
plt.yticks(range(len(sorted_coefs)), sorted_names)
plt.xlabel('Coefficient Value')
plt.title('Top 15 Feature Coefficients')
plt.tight_layout()
plt.savefig(f'{figures_dir}/learn_coefficients.png', dpi=150)
plt.close()
print("  ✓ learn_coefficients.png")

# ========== 图片2: 散点图 ==========
plt.figure(figsize=(8, 8))
plt.scatter(y, y_pred, alpha=0.3)
min_val = min(y.min(), y_pred.min())
max_val = max(y.max(), y_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--')
plt.xlabel('True Values')
plt.ylabel('Predictions')
plt.title('True vs Predicted ')
plt.tight_layout()
plt.savefig(f'{figures_dir}/learn_scatter.png', dpi=150)
plt.close()
print("  ✓ learn_scatter.png")

# ========== 图片3: 残差直方图 ==========
residuals = y - y_pred
plt.figure(figsize=(8, 6))
plt.hist(residuals, bins=50, edgecolor='k', alpha=0.7)
plt.xlabel('Residuals')
plt.ylabel('Frequency')
plt.title('Residuals Distribution')
plt.tight_layout()
plt.savefig(f'{figures_dir}/learn_residuals.png', dpi=150)
plt.close()
print("  ✓ learn_residuals.png")

print(f"\n图片已保存到 {figures_dir}/")
print("  - learn_coefficients.png")
print("  - learn_scatter.png")
print("  - learn_residuals.png")