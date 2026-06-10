import pandas as pd
import json
import os
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ========== 所有文件保存在 Comparison 文件夹 ==========
comparison_dir = 'Comparison'
os.makedirs(comparison_dir, exist_ok=True)

# ========== 使用验证集 (valid) 选择最佳模型 ==========
models = {
    'Linear Regression': 'Linear_regression/metrics_valid.json',
    'Decision Tree': 'Decision_Tree/metrics_valid.json',
    'CatBoost': 'CatBoost/metrics_valid.json',
    'XGBoost': 'XGBoost/metrics_valid.json',
    'Neural Network': 'Neural_Network/metrics/metrics_valid.json'
}

print("=" * 70)
print("Task 9: Model Performance Summary (Validation Set)")
print("任务9: 模型性能汇总表（验证集 - 用于选择最佳模型）")
print("=" * 70)

# Read metrics from all models
results = []
missing = []

for name, path in models.items():
    if os.path.exists(path):
        with open(path, 'r') as f:
            metrics = json.load(f)
            # 兼容不同的键名
            mse = metrics.get('MSE', metrics.get('val_mse', metrics.get('mse', 0)))
            mae = metrics.get('MAE', metrics.get('val_mae', metrics.get('mae', 0)))
            rmse = metrics.get('RMSE', metrics.get('val_rmse', metrics.get('rmse', 0)))
            r2 = metrics.get('R2', metrics.get('val_r2', metrics.get('r2', 0)))
            
            results.append({
                'Model': name,
                'MSE': round(mse, 4),
                'MAE': round(mae, 4),
                'RMSE': round(rmse, 4),
                'R2': round(r2, 4)
            })
    else:
        missing.append(name)
        print(f"Warning / 警告: {path} not found / 不存在")

if missing:
    print(f"\nMissing metric files for / 缺失指标文件的模型: {missing}")
    print("Please run valid.py for all models first / 请先运行所有模型的 valid.py")

# Create summary table and sort by R2
df = pd.DataFrame(results)
df = df.sort_values('R2', ascending=False)

print("\n" + "=" * 70)
print("Summary Table (Validation Set) / 汇总表（验证集）")
print("=" * 70)
print(df.to_string(index=False))
print("=" * 70)

# Save summary table
df.to_csv(f'{comparison_dir}/model_comparison_valid.csv', index=False)
print(f"\nSummary table saved to / 汇总表已保存到 {comparison_dir}/model_comparison_valid.csv")

# Save as Excel
try:
    df.to_excel(f'{comparison_dir}/model_comparison_valid.xlsx', index=False)
    print(f"Summary table saved to / 汇总表已保存到 {comparison_dir}/model_comparison_valid.xlsx")
except:
    print("Tip: Install openpyxl for Excel export: pip install openpyxl")

# ========== Find best and worst models ==========
best = df.iloc[0]
worst = df.iloc[-1]

print("\n" + "=" * 70)
print("Conclusion / 结论（基于验证集）")
print("=" * 70)
print(f"Best Model / 最佳模型: {best['Model']}")
print(f"  - R2: {best['R2']:.4f} (highest / 最高)")
print(f"  - MAE: {best['MAE']:.4f} (lowest / 最低)")
print(f"  - MSE: {best['MSE']:.4f}")

print(f"\nWorst Model / 最差模型: {worst['Model']}")
print(f"  - R2: {worst['R2']:.4f} (lowest / 最低)")

# Save conclusion to file
with open(f'{comparison_dir}/conclusion.txt', 'w', encoding='utf-8') as f:
    f.write("=" * 70 + "\n")
    f.write("Model Performance Conclusion (Validation Set) / 模型性能结论（验证集）\n")
    f.write("=" * 70 + "\n\n")
    f.write(f"Best Model / 最佳模型: {best['Model']}\n")
    f.write(f"  - R2: {best['R2']:.4f} (highest / 最高)\n")
    f.write(f"  - MAE: {best['MAE']:.4f} (lowest / 最低)\n")
    f.write(f"  - RMSE: {best['RMSE']:.4f}\n")
    f.write(f"  - MSE: {best['MSE']:.4f}\n\n")
    f.write(f"Worst Model / 最差模型: {worst['Model']}\n")
    f.write(f"  - R2: {worst['R2']:.4f} (lowest / 最低)\n\n")
    f.write("Model Ranking (by R2) / 模型排名（按 R2）:\n")
    for i, (idx, row) in enumerate(df.iterrows(), 1):
        f.write(f"  {i}. {row['Model']}: R2 = {row['R2']:.4f}\n")

print(f"\nConclusion saved to / 结论已保存到 {comparison_dir}/conclusion.txt")

# ========== Analysis ==========
print("\n" + "=" * 70)
print("Analysis / 原因分析")
print("=" * 70)

for i, (idx, row) in enumerate(df.iterrows(), 1):
    print(f"\n{i}. {row['Model']} (R2 = {row['R2']:.4f})")

    if row['Model'] == 'CatBoost':
        print("   Advantages / 优势:")
        print("      - Native support for categorical features (no One-Hot needed)")
        print("        原生支持分类特征（不需要 One-Hot 编码）")
        print("      - Automatic handling of missing values / 自动处理缺失值")
        print("      - Symmetric tree structure prevents overfitting")
        print("        对称树结构防止过拟合")
        print("      - Excellent performance on tabular data / 对表格数据表现优异")

    elif row['Model'] == 'XGBoost':
        print("   Advantages / 优势:")
        print("      - Optimized gradient boosting implementation")
        print("        优化的梯度提升实现")
        print("      - Built-in regularization prevents overfitting")
        print("        内置正则化防止过拟合")
        print("      - Parallel processing for fast training")
        print("        并行计算，训练速度快")

    elif row['Model'] == 'Neural Network':
        print("   Advantages / 优势:")
        print("      - Can learn complex non-linear relationships")
        print("        可以学习复杂的非线性关系")
        print("      - Multiple hidden layers for feature extraction")
        print("        多层隐藏层提取特征")
        print("   Disadvantages / 劣势:")
        print("      - Requires more data for good performance")
        print("        需要更多数据才能发挥优势")
        print("      - Longer training time / 训练时间较长")

    elif row['Model'] == 'Decision Tree':
        print("   Advantages / 优势:")
        print("      - Simple and interpretable / 简单可解释")
        print("      - Can visualize tree structure / 可以可视化树结构")
        print("   Disadvantages / 劣势:")
        print("      - Prone to overfitting / 容易过拟合")
        print("      - Lower generalization than ensemble models")
        print("        泛化能力不如集成模型")

    elif row['Model'] == 'Linear Regression':
        print("   Advantages / 优势:")
        print("      - Simplest model, highly interpretable")
        print("        最简单的模型，可解释性强")
        print("      - Very fast training / 训练速度极快")
        print("   Disadvantages / 劣势:")
        print("      - Assumes linear relationship / 假设数据是线性的")
        print("      - Cannot capture non-linear patterns")
        print("        无法捕捉非线性关系")

# Save analysis to file
with open(f'{comparison_dir}/analysis.txt', 'w', encoding='utf-8') as f:
    f.write("=" * 70 + "\n")
    f.write("Model Analysis (Validation Set) / 模型分析（验证集）\n")
    f.write("=" * 70 + "\n\n")
    for i, (idx, row) in enumerate(df.iterrows(), 1):
        f.write(f"{i}. {row['Model']} (R2 = {row['R2']:.4f})\n")
        if row['Model'] == 'CatBoost':
            f.write("   Advantages: Native categorical features, automatic handling, prevents overfitting\n")
            f.write("   优势: 原生分类特征，自动处理，防止过拟合\n")
        elif row['Model'] == 'XGBoost':
            f.write("   Advantages: Optimized gradient boosting, regularization, parallel processing\n")
            f.write("   优势: 优化梯度提升，正则化，并行计算\n")
        elif row['Model'] == 'Neural Network':
            f.write("   Advantages: Non-linear learning\n   优势: 非线性学习\n")
            f.write("   Disadvantages: Needs large data\n   劣势: 需要大量数据\n")
        elif row['Model'] == 'Decision Tree':
            f.write("   Advantages: Simple and interpretable\n   优势: 简单可解释\n")
            f.write("   Disadvantages: Prone to overfitting\n   劣势: 容易过拟合\n")
        elif row['Model'] == 'Linear Regression':
            f.write("   Advantages: Simplest, highly interpretable\n   优势: 最简单，可解释性强\n")
            f.write("   Disadvantages: Linear only\n   劣势: 只能学习线性关系\n")
        f.write("\n")

print(f"\nAnalysis saved to / 分析已保存到 {comparison_dir}/analysis.txt")

# ========== Final Summary ==========
print("\n" + "=" * 70)
print("Final Summary / 最终总结")
print("=" * 70)
print(f"""
Based on validation set evaluation results / 根据验证集评估结果:

1. Best model / 最佳模型: {best['Model']} with R2 = {best['R2']:.4f}
   This model explains {best['R2']*100:.1f}% of the variance in posttest scores.
   该模型能解释 {best['R2']*100:.1f}% 的成绩变化。

2. Model ranking (by R2) / 模型排名（按 R2）:
{df[['Model', 'R2']].to_string(index=False)}

3. Recommendation / 推荐: Use {best['Model']} as the final prediction model.
   使用 {best['Model']} 作为最终预测模型。

4. Next step / 下一步: Evaluate {best['Model']} on test set.
   在测试集上评估 {best['Model']}。
""")

# Save final summary
with open(f'{comparison_dir}/final_summary.txt', 'w', encoding='utf-8') as f:
    f.write("=" * 70 + "\n")
    f.write("Final Summary (Validation Set) / 最终总结（验证集）\n")
    f.write("=" * 70 + "\n\n")
    f.write(f"1. Best model / 最佳模型: {best['Model']} with R2 = {best['R2']:.4f}\n")
    f.write(f"   This model explains {best['R2']*100:.1f}% of the variance.\n")
    f.write(f"   该模型能解释 {best['R2']*100:.1f}% 的成绩变化。\n\n")
    f.write("2. Model ranking (by R2) / 模型排名（按 R2）:\n")
    for i, (idx, row) in enumerate(df.iterrows(), 1):
        f.write(f"   {i}. {row['Model']}: R2 = {row['R2']:.4f}\n")
    f.write(f"\n3. Recommendation / 推荐: Use {best['Model']} as the final prediction model.\n")
    f.write(f"   使用 {best['Model']} 作为最终预测模型。\n")

print(f"Final summary saved to / 最终总结已保存到 {comparison_dir}/final_summary.txt")

# ========== Visualization ==========
figures_dir = f'{comparison_dir}/figures'
os.makedirs(figures_dir, exist_ok=True)

# Figure 1: R2 Comparison Bar Chart
plt.figure(figsize=(10, 6))
colors = ['#2ecc71' if i == 0 else '#3498db' for i in range(len(df))]
bars = plt.barh(df['Model'], df['R2'], color=colors)
plt.xlabel('R2 Score (Higher is Better)', fontsize=12)
plt.title('Model Performance Comparison - R2 Score ', fontsize=14)
for bar, val in zip(bars, df['R2']):
    plt.text(val + 0.01, bar.get_y() + bar.get_height()/2, 
             f'{val:.4f}', va='center', fontsize=10)
plt.tight_layout()
plt.savefig(f'{figures_dir}/comparison_r2.png', dpi=150)
plt.close()

# Figure 2: MAE Comparison Bar Chart
plt.figure(figsize=(10, 6))
colors = ['#2ecc71' if i == 0 else '#e74c3c' for i in range(len(df))]
bars = plt.barh(df['Model'], df['MAE'], color=colors)
plt.xlabel('MAE (Lower is Better)', fontsize=12)
plt.title('Model Performance Comparison - MAE', fontsize=14)
for bar, val in zip(bars, df['MAE']):
    plt.text(val + 0.1, bar.get_y() + bar.get_height()/2, 
             f'{val:.4f}', va='center', fontsize=10)
plt.tight_layout()
plt.savefig(f'{figures_dir}/comparison_mae.png', dpi=150)
plt.close()

print(f"\nComparison charts saved to / 对比图已保存到 {figures_dir}/")
print("  - comparison_r2.png (R2 comparison / R2 对比)")
print("  - comparison_mae.png (MAE comparison / MAE 对比)")

print("\n" + "=" * 70)
print("Task 9 Complete! / 任务9完成!")
print("=" * 70)
print(f"\nAll outputs saved to {comparison_dir}/")