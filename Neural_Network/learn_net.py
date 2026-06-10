import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import joblib

# 获取项目根目录
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)

# 创建必要的文件夹
models_dir = os.path.join(project_root, 'Neural_Network', 'models')
metrics_dir = os.path.join(project_root, 'Neural_Network', 'metrics')
figures_dir = os.path.join(project_root, 'Neural_Network', 'figures')
logs_dir = os.path.join(project_root, 'Neural_Network', 'logs')

os.makedirs(models_dir, exist_ok=True)
os.makedirs(metrics_dir, exist_ok=True)
os.makedirs(figures_dir, exist_ok=True)
os.makedirs(logs_dir, exist_ok=True)

print("=" * 70)
print("神经网络 (MLP) - 训练开始 (TensorFlow/Keras)")
print("=" * 70)

# ========== 1. 加载数据 ==========
print("\n1. 加载数据...")
train = pd.read_csv(os.path.join(project_root, 'dataSET-learn.csv'))
print(f"训练集大小: {train.shape}")

# ========== 2. One-Hot 编码 ==========
print("\n2. One-Hot 编码...")
categorical_cols = train.select_dtypes(include=['object']).columns.tolist()
print(f"分类特征: {categorical_cols}")

train_encoded = pd.get_dummies(train, columns=categorical_cols, drop_first=True)
print(f"编码后特征数: {train_encoded.shape[1] - 1}")

# ========== 3. 分离特征和目标 ==========
X = train_encoded.drop('posttest', axis=1)
y = train_encoded['posttest']
feature_names = X.columns.tolist()

print(f"特征数: {X.shape[1]}")
print(f"样本数: {X.shape[0]}")

# ========== 4. 标准化 ==========
print("\n3. 标准化特征...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 保存 scaler 和特征名
joblib.dump(scaler, os.path.join(models_dir, 'scaler.pkl'))
joblib.dump(feature_names, os.path.join(models_dir, 'feature_names_net.pkl'))

# ========== 5. 划分训练/验证集 ==========
X_train, X_val, y_train, y_val = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)
print(f"训练集样本数: {X_train.shape[0]}")
print(f"验证集样本数: {X_val.shape[0]}")

# ========== 6. 构建模型 ==========
print("\n4. 构建神经网络模型...")

model = keras.Sequential(name="MLP_NeuralNetwork")

# 输入层 + 隐藏层1
model.add(layers.Input(shape=(X_train.shape[1],)))
model.add(layers.Dense(128, activation='relu', name='Layer_1'))
model.add(layers.BatchNormalization(name='BN_1'))
model.add(layers.Dropout(0.3, name='Dropout_1'))

# 隐藏层2
model.add(layers.Dense(64, activation='relu', name='Layer_2'))
model.add(layers.BatchNormalization(name='BN_2'))
model.add(layers.Dropout(0.2, name='Dropout_2'))

# 隐藏层3
model.add(layers.Dense(32, activation='relu', name='Layer_3'))
model.add(layers.BatchNormalization(name='BN_3'))
model.add(layers.Dropout(0.2, name='Dropout_3'))

# 输出层
model.add(layers.Dense(1, name='Output'))

# 编译模型
optimizer = keras.optimizers.Adam(learning_rate=0.001)
model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])

model.summary()

# ========== 7. 自定义回调：记录权重和偏置直方图 ==========
class HistogramCallback(keras.callbacks.Callback):
    def __init__(self, log_dir):
        super().__init__()
        self.log_dir = log_dir
        self.writer = None

    def on_train_begin(self, logs=None):
        self.writer = tf.summary.create_file_writer(self.log_dir)

    def on_epoch_end(self, epoch, logs=None):
        if self.writer is None:
            return
        with self.writer.as_default():
            for layer in self.model.layers:
                if isinstance(layer, keras.layers.Dense):
                    weights = layer.get_weights()
                    if len(weights) >= 1:
                        tf.summary.histogram(f'{layer.name}/weights', weights[0], step=epoch)
                    if len(weights) >= 2:
                        tf.summary.histogram(f'{layer.name}/bias', weights[1], step=epoch)
        self.writer.flush()

# 设置日志目录
log_dir = os.path.join(logs_dir, 'fit')
hist_callback = HistogramCallback(log_dir)

# 回调函数
early_stop_cb = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=30,
    restore_best_weights=True,
    verbose=1
)

reduce_lr_cb = keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=15,
    verbose=1
)

callbacks = [hist_callback, early_stop_cb, reduce_lr_cb]

# ========== 8. 训练模型 ==========
print("\n5. 训练模型...")
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=150,
    batch_size=32,
    callbacks=callbacks,
    verbose=1
)

# ========== 9. 保存模型 ==========
print("\n6. 保存模型...")
model.save(os.path.join(models_dir, 'model_net.keras'))

# ========== 10. 评估模型 ==========
print("\n7. 评估模型...")
y_train_pred = model.predict(X_train).flatten()
y_val_pred = model.predict(X_val).flatten()

train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
train_mae = mean_absolute_error(y_train, y_train_pred)
train_r2 = r2_score(y_train, y_train_pred)

val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
val_mae = mean_absolute_error(y_val, y_val_pred)
val_r2 = r2_score(y_val, y_val_pred)

print(f"\n训练集结果:")
print(f"  RMSE: {train_rmse:.4f}")
print(f"  MAE: {train_mae:.4f}")
print(f"  R²: {train_r2:.4f}")

print(f"\n验证集结果:")
print(f"  RMSE: {val_rmse:.4f}")
print(f"  MAE: {val_mae:.4f}")
print(f"  R²: {val_r2:.4f}")

# 保存指标
metrics = {
    'train_rmse': float(train_rmse),
    'train_mae': float(train_mae),
    'train_r2': float(train_r2),
    'val_rmse': float(val_rmse),
    'val_mae': float(val_mae),
    'val_r2': float(val_r2)
}
with open(os.path.join(metrics_dir, 'metrics_learn.json'), 'w') as f:
    json.dump(metrics, f, indent=2)

# ========== 11. 可视化 ==========
print("\n8. 生成图片...")

# 图1: 学习曲线（Loss）
plt.figure(figsize=(10, 5))
plt.plot(history.history['loss'], linewidth=2, label='Training Loss', color='blue')
plt.plot(history.history['val_loss'], linewidth=2, label='Validation Loss', color='orange')
plt.xlabel('Epoch')
plt.ylabel('Loss (MSE)')
plt.title('MLP Learning Curves (Loss) - Training vs Validation')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'learn_learning_curve_loss.png'), dpi=150)
plt.close()
print("  ✓ learn_learning_curve_loss.png")

# 图2: 学习曲线（MAE）
plt.figure(figsize=(10, 5))
plt.plot(history.history['mae'], linewidth=2, label='Training MAE', color='blue')
plt.plot(history.history['val_mae'], linewidth=2, label='Validation MAE', color='orange')
plt.xlabel('Epoch')
plt.ylabel('MAE')
plt.title('MLP Learning Curves (MAE) - Training vs Validation')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'learn_learning_curve_mae.png'), dpi=150)
plt.close()
print("  ✓ learn_learning_curve_mae.png")

# 图3: 散点图（验证集）
plt.figure(figsize=(8, 8))
plt.scatter(y_val, y_val_pred, alpha=0.3, s=20, c='steelblue')
min_val = min(y_val.min(), y_val_pred.min())
max_val = max(y_val.max(), y_val_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
plt.xlabel('True Values')
plt.ylabel('Predictions')
plt.title(f'MLP: Validation Set\nR² = {val_r2:.4f}, MAE = {val_mae:.2f}')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'learn_scatter.png'), dpi=150)
plt.close()
print("  ✓ learn_scatter.png")

# 图4: 残差直方图
residuals = y_val - y_val_pred
plt.figure(figsize=(10, 6))
plt.hist(residuals, bins=50, edgecolor='k', alpha=0.7, color='coral')
plt.xlabel('Residuals')
plt.ylabel('Frequency')
plt.title(f'Residuals Distribution (Validation Set)\nMean = {residuals.mean():.4f}, Std = {residuals.std():.4f}')
plt.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Error')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'learn_residuals.png'), dpi=150)
plt.close()
print("  ✓ learn_residuals.png")

# 图5: 残差 vs 预测值
plt.figure(figsize=(10, 6))
plt.scatter(y_val_pred, residuals, alpha=0.3, s=20, c='steelblue')
plt.axhline(y=0, color='red', linestyle='--', linewidth=2)
plt.xlabel('Predicted Values')
plt.ylabel('Residuals')
plt.title('Residuals vs Predicted Values (Validation Set)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'learn_residuals_vs_pred.png'), dpi=150)
plt.close()
print("  ✓ learn_residuals_vs_pred.png")

# ========== 添加：每层静态权重直方图 ==========
print("\n9. 生成每层权重直方图...")

# 获取每一层的权重
for i, layer in enumerate(model.layers):
    # 只对 Dense 层（全连接层）提取权重
    if isinstance(layer, tf.keras.layers.Dense):
        weights = layer.get_weights()
        if len(weights) >= 1:
            # 权重矩阵
            weight_values = weights[0].flatten()
            
            plt.figure(figsize=(10, 6))
            plt.hist(weight_values, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
            plt.xlabel('Weight Values', fontsize=12)
            plt.ylabel('Frequency', fontsize=12)
            plt.title(f'{layer.name} - Weights Distribution', fontsize=14)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(figures_dir, f'learn_weights_{layer.name}.png'), dpi=150)
            plt.close()
            print(f"  ✓ learn_weights_{layer.name}.png")
            
            # 生成偏置直方图
            if len(weights) >= 2:
                bias_values = weights[1].flatten()
                plt.figure(figsize=(10, 6))
                plt.hist(bias_values, bins=30, edgecolor='black', alpha=0.7, color='coral')
                plt.xlabel('Bias Values', fontsize=12)
                plt.ylabel('Frequency', fontsize=12)
                plt.title(f'{layer.name} - Biases Distribution', fontsize=14)
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
                plt.savefig(os.path.join(figures_dir, f'learn_biases_{layer.name}.png'), dpi=150)
                plt.close()
                print(f"  ✓ learn_biases_{layer.name}.png")
# ========== 12. 最终输出 ==========
print("\n" + "=" * 70)
print("训练完成!")
print("=" * 70)
print(f"\n验证集结果:")
print(f"  R²: {val_r2:.4f}")
print(f"  MAE: {val_mae:.4f}")
print(f"  RMSE: {val_rmse:.4f}")
