import pandas as pd
import numpy as np
import joblib
import os
import json
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# 切换到项目根目录
os.chdir(os.path.dirname(os.path.dirname(__file__)))

# 创建图片文件夹
figures_dir = 'Decision_Tree/figures'
os.makedirs(figures_dir, exist_ok=True)

# 1. 读取训练集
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

# 4. 训练决策树模型
print("训练决策树模型...")
model = DecisionTreeRegressor(max_depth=10, min_samples_split=5, random_state=42)
model.fit(X, y)

# 5. 训练集预测和评估
y_pred = model.predict(X)

mse = mean_squared_error(y, y_pred)
mae = mean_absolute_error(y, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y, y_pred)

# 6. 保存指标
metrics = {'MSE': mse, 'MAE': mae, 'RMSE': rmse, 'R2': r2}
with open('Decision_Tree/metrics_learn.json', 'w') as f:
    json.dump(metrics, f, indent=2)

print(f"\n训练集评估结果:")
print(f"  MSE: {mse:.4f}")
print(f"  MAE: {mae:.4f}")
print(f"  RMSE: {rmse:.4f}")
print(f"  R²: {r2:.4f}")

# 7. 保存模型和特征列名
joblib.dump(model, 'Decision_Tree/model_dt.pkl')
joblib.dump(X.columns.tolist(), 'Decision_Tree/feature_names_dt.pkl')

print(f"\n训练完成!")
print(f"特征数: {X.shape[1]}")
used_features = np.sum(model.feature_importances_ > 0)
print(f"模型中使用的特征数: {used_features} / {X.shape[1]}")

# ========== 图片1: 决策树结构图 ==========
print("\n生成决策树结构图...")
plt.figure(figsize=(20, 12))
plot_tree(model, 
          max_depth=3,
          feature_names=X.columns,
          filled=True,
          rounded=True,
          fontsize=8)
plt.title('Decision Tree Structure (First 3 Levels)', fontsize=16)
plt.tight_layout()
plt.savefig(f'{figures_dir}/learn_tree_structure.png', dpi=150)
plt.close()
print("  ✓ learn_tree_structure.png")

# ========== 图片2: 特征重要性条形图 ==========
print("\n生成特征重要性图...")
feature_names = X.columns.tolist()
importance = model.feature_importances_

# 按重要性排序（取全部，因为只有14个）
sorted_idx = np.argsort(importance)[::-1]
sorted_names = [feature_names[i] for i in sorted_idx]
sorted_importance = importance[sorted_idx]

plt.figure(figsize=(10, max(6, len(sorted_importance) * 0.4)))
plt.barh(range(len(sorted_importance)), sorted_importance, align='center')
plt.yticks(range(len(sorted_importance)), sorted_names)
plt.xlabel('Feature Importance')
plt.title(f'Feature Importance in Decision Tree ({len(sorted_importance)} features)')
plt.tight_layout()
plt.savefig(f'{figures_dir}/learn_feature_importance.png', dpi=150)
plt.close()
print("  ✓ learn_feature_importance.png")

# ========== 图片3: 预测值 vs 真实值散点图 ==========
print("\n生成散点图...")
plt.figure(figsize=(8, 8))
plt.scatter(y, y_pred, alpha=0.3, edgecolors='k', linewidth=0.5)
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
plt.xlabel('True Values')
plt.ylabel('Predictions')
plt.title('True vs Predicted Values (Training Set)')
plt.tight_layout()
plt.savefig(f'{figures_dir}/learn_scatter.png', dpi=150)
plt.close()
print("  ✓ learn_scatter.png")

# ========== 图片4: 残差分布直方图 ==========
print("\n生成残差直方图...")
residuals = y - y_pred
plt.figure(figsize=(8, 6))
plt.hist(residuals, bins=50, edgecolor='k', alpha=0.7)
plt.xlabel('Residuals')
plt.ylabel('Frequency')
plt.title('Distribution of Residuals (Training Set)')
plt.tight_layout()
plt.savefig(f'{figures_dir}/learn_residuals.png', dpi=150)
plt.close()
print("  ✓ learn_residuals.png")

print(f"\n所有图片已保存到 {figures_dir}/")
print("  - learn_tree_structure.png (决策树结构图)")
print("  - learn_feature_importance.png (特征重要性)")
print("  - learn_scatter.png (散点图)")
print("  - learn_residuals.png (残差直方图)")