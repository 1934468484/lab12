import pandas as pd
from sklearn.model_selection import train_test_split

# 导入数据
df = pd.read_csv('test_scores.csv')
# 删除学生id
df = df.drop('student_id', axis=1)
# 删除原本的班级
df = df.drop('classroom', axis=1)
# ========== 学校分组 ==========
# 计算每个学校的平均成绩
school_avg = df.groupby('school')['posttest'].mean().sort_values()
# 学校分成5组
def school_level(school):
    avg = school_avg[school]
    if avg < 70:
        return 'low'
    elif avg < 75:
        return 'medium_low'
    elif avg < 80:
        return 'medium'
    elif avg < 85:
        return 'medium_high'
    else:
        return 'high'

df['school_level'] = df['school'].apply(school_level)
df = df.drop('school', axis=1)  # 删除原始学校列

print(f"学校分组情况: {df['school_level'].unique()}")
print(f"各分组学生数:\n{df['school_level'].value_counts()}")

# 划分数据集
train, temp = train_test_split(df, test_size=0.4, random_state=42)
val, test = train_test_split(temp, test_size=0.5, random_state=42)

# 保存
train.to_csv('dataSET-learn.csv', index=False)
val.to_csv('dataSET-valid.csv', index=False)
test.to_csv('dataSET-TEST.csv', index=False)

print(f"训练集: {len(train)}条, 验证集: {len(val)}条, 测试集: {len(test)}条")
print(f"最终特征: {train.columns.tolist()}")