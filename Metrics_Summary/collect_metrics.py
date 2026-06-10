import os
import json
import pandas as pd

# 获取当前脚本所在目录
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)

# 模型配置：名称 -> 指标文件路径模板（相对于项目根目录）
models = {
    'Linear Regression': {
        'learn': 'Linear_regression/metrics_learn.json',
        'valid': 'Linear_regression/metrics_valid.json',
        'test': 'Linear_regression/metrics_test.json'
    },
    'Decision Tree': {
        'learn': 'Decision_Tree/metrics_learn.json',
        'valid': 'Decision_Tree/metrics_valid.json',
        'test': 'Decision_Tree/metrics_test.json'
    },
    'CatBoost': {
        'learn': 'CatBoost/metrics_learn.json',
        'valid': 'CatBoost/metrics_valid.json',
        'test': 'CatBoost/metrics_test.json'
    },
    'XGBoost': {
        'learn': 'XGBoost/metrics_learn.json',
        'valid': 'XGBoost/metrics_valid.json',
        'test': 'XGBoost/metrics_test.json'
    },
    'Neural Network': {
        'learn': 'Neural_Network/metrics/metrics_learn.json',
        'valid': 'Neural_Network/metrics/metrics_valid.json',
        'test': 'Neural_Network/metrics/metrics_test.json'
    }
}

# 指标键名映射（兼容不同命名）
key_mapping = {
    'R2': ['R2', 'val_r2', 'r2', 'train_r2'],
    'MAE': ['MAE', 'val_mae', 'mae', 'train_mae'],
    'RMSE': ['RMSE', 'val_rmse', 'rmse', 'train_rmse']
}

def get_metric(metrics_dict, metric_name):
    """从指标字典中获取指定指标的值"""
    for k in key_mapping[metric_name]:
        if k in metrics_dict:
            return metrics_dict[k]
    return None

def load_metrics(file_path):
    """加载指标文件，返回指标字典"""
    full_path = os.path.join(project_root, file_path)
    if os.path.exists(full_path):
        try:
            with open(full_path, 'r') as f:
                return json.load(f)
        except:
            print(f"  警告: 无法读取 {full_path}")
    else:
        print(f"  警告: 文件不存在 {full_path}")
    return None

# 输出目录（当前脚本所在目录）
output_dir = script_dir

print("=" * 70)
print("按模型汇总指标 (learn / valid / test)")
print(f"输出目录: {output_dir}")
print("=" * 70)

# 存储所有模型的所有指标（用于生成总表）
all_data = []

for model_name, paths in models.items():
    print(f"\n📊 {model_name}")
    
    # 加载三个数据集的指标
    learn_metrics = load_metrics(paths['learn'])
    valid_metrics = load_metrics(paths['valid'])
    test_metrics = load_metrics(paths['test'])
    
    # 提取指标
    learn_r2 = get_metric(learn_metrics, 'R2') if learn_metrics else None
    learn_mae = get_metric(learn_metrics, 'MAE') if learn_metrics else None
    learn_rmse = get_metric(learn_metrics, 'RMSE') if learn_metrics else None
    
    valid_r2 = get_metric(valid_metrics, 'R2') if valid_metrics else None
    valid_mae = get_metric(valid_metrics, 'MAE') if valid_metrics else None
    valid_rmse = get_metric(valid_metrics, 'RMSE') if valid_metrics else None
    
    test_r2 = get_metric(test_metrics, 'R2') if test_metrics else None
    test_mae = get_metric(test_metrics, 'MAE') if test_metrics else None
    test_rmse = get_metric(test_metrics, 'RMSE') if test_metrics else None
    
    # 创建该模型的汇总表
    df_model = pd.DataFrame({
        'Dataset': ['Learn (Train)', 'Valid (Validation)', 'Test'],
        'R²': [learn_r2, valid_r2, test_r2],
        'MAE': [learn_mae, valid_mae, test_mae],
        'RMSE': [learn_rmse, valid_rmse, test_rmse]
    })
    
    # 四舍五入保留4位小数
    for col in ['R²', 'MAE', 'RMSE']:
        df_model[col] = df_model[col].apply(lambda x: round(x, 4) if x is not None else None)
    
    # 保存为 CSV
    csv_path = os.path.join(output_dir, f'{model_name.replace(" ", "_")}_summary.csv')
    df_model.to_csv(csv_path, index=False, encoding='utf-8-sig')
    
    # 打印
    print(df_model.to_string(index=False))
    print(f"   ✅ 已保存: {csv_path}")
    
    # 收集用于总表
    all_data.append({
        'Model': model_name,
        'Learn_R²': learn_r2,
        'Learn_MAE': learn_mae,
        'Learn_RMSE': learn_rmse,
        'Valid_R²': valid_r2,
        'Valid_MAE': valid_mae,
        'Valid_RMSE': valid_rmse,
        'Test_R²': test_r2,
        'Test_MAE': test_mae,
        'Test_RMSE': test_rmse
    })

# 生成总表（所有模型横向对比）
print("\n" + "=" * 70)
print("所有模型对比总表（验证集指标用于选择最佳模型）")
print("=" * 70)

df_all = pd.DataFrame(all_data)
df_all = df_all.sort_values('Valid_R²', ascending=False)

# 保留关键列用于总表
df_summary = df_all[['Model', 'Valid_R²', 'Valid_MAE', 'Valid_RMSE', 'Test_R²', 'Test_MAE', 'Test_RMSE']].copy()
for col in ['Valid_R²', 'Valid_MAE', 'Valid_RMSE', 'Test_R²', 'Test_MAE', 'Test_RMSE']:
    df_summary[col] = df_summary[col].apply(lambda x: round(x, 4) if x is not None else None)

print(df_summary.to_string(index=False))

# 保存总表
total_csv = os.path.join(output_dir, 'all_models_comparison.csv')
df_summary.to_csv(total_csv, index=False, encoding='utf-8-sig')

# 保存 Excel 格式（如果有 openpyxl）
try:
    total_excel = os.path.join(output_dir, 'all_models_comparison.xlsx')
    df_summary.to_excel(total_excel, index=False)
    print(f"\n✅ 总表已保存: {total_excel}")
except:
    print(f"\n✅ 总表已保存: {total_csv}")

print(f"\n所有文件已保存到: {output_dir}/")