import subprocess

# 获取DAG文本
result = subprocess.run(['dvc', 'dag'], capture_output=True, text=True)
print(result.stdout)

# 保存到文件
with open('dvc_graph.txt', 'w') as f:
    f.write(result.stdout)