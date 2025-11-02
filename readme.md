# 氢原子钟遥测数据异常检测系统 - 快速入门指南

## 系统概述

这是一个用于卫星氢原子钟遥测数据异常检测的完整机器学习流水线。系统使用自编码器(Autoencoder)重构方法检测时序数据中的隐性异常。

## 核心特点

1. **模块化设计**：每个步骤独立，便于调试和优化
2. **多种模型**：支持TCN、LSTM、GRU三种深度学习模型
3. **灵活配置**：所有参数可在config.py中统一配置
4. **完整可视化**：自动生成多种分析图表
5. **中英文支持**：数据处理支持GB2312编码，图表使用英文

## 文件结构

```
hydrogen-clock-anomaly-detection/
│
├── config.py                 # 配置文件（所有参数都在这里）
├── data_loader.py           # 数据加载模块
├── preprocessor.py          # 预处理模块（平滑、插值）
├── feature_engineer.py      # 特征工程模块
├── model.py                 # 模型定义（TCN/LSTM/GRU）
├── trainer.py               # 模型训练模块
├── anomaly_detector.py      # 异常检测模块
├── visualizer.py            # 可视化模块
├── main_pipeline.py         # 主执行流水线
├── demo.py                  # 演示脚本（无需真实数据）
├── requirements.txt         # 依赖包列表
└── README.md               # 详细文档（英文）
│
├── data/                    # 数据目录
│   ├── train/              # 训练数据（正常数据）
│   └── test/               # 测试数据（可能含异常）
│
└── outputs/                # 输出目录
    ├── figures/            # 生成的图表
    ├── models/             # 训练好的模型
    ├── processed_data/     # 处理后的数据
    └── pipeline.log        # 运行日志
```

## 快速开始

### 1. 安装依赖

```bash
pip install torch numpy pandas scipy scikit-learn matplotlib tqdm joblib --break-system-packages
```

或使用requirements.txt：

```bash
pip install -r requirements.txt --break-system-packages
```

### 2. 准备数据

将你的CSV文件放入`data/train/`目录：

```
data/train/
├── m7_0X11_20231024133944.csv
├── m7_0X12_20231024133946.csv
├── m8_0X11_20231024135858.csv
└── ...
```

### 3. 运行演示（无需真实数据）

先运行演示脚本测试系统：

```bash
python demo.py
```

这会生成合成数据并运行完整流程，帮助你理解系统工作原理。

### 4. 处理真实数据

使用真实卫星数据运行完整流程：

```bash
python main_pipeline.py --satellite m7 --model LSTM --epochs 50
```

参数说明：
- `--satellite`: 卫星编号（m7, m8, m9, m10, m11, m12, m15, m16, m21, m22, m25）
- `--model`: 模型类型（TCN, LSTM, GRU）
- `--epochs`: 训练轮数（默认100）

## 配置说明

在`config.py`中可以调整的主要参数：

### 数据处理配置
```python
TARGET_SAMPLING_RATE = 16           # 重采样率（秒）
SMOOTHING_WINDOWS = [5, 10, 20, 50] # 平滑窗口大小
DEFAULT_SMOOTHING_WINDOW = 20       # 默认平滑窗口
```

### 特征工程配置
```python
FEATURE_WINDOWS = [10, 30, 60, 120, 240]  # 统计特征窗口
COMPUTE_DERIVATIVES = True                 # 是否计算导数特征
```

### 模型配置
```python
MODEL_TYPE = 'LSTM'        # 模型类型：'TCN', 'LSTM', 'GRU'
SEQUENCE_LENGTH = 100      # 输入序列长度
```

### 训练配置
```python
TRAINING_CONFIG = {
    'batch_size': 64,
    'epochs': 100,
    'learning_rate': 0.001,
    'early_stopping_patience': 15
}
```

### 异常检测配置
```python
THRESHOLD_METHOD = 'percentile'  # 阈值方法：'percentile', 'iqr', 'zscore'
THRESHOLD_PERCENTILE = 95        # 百分位数阈值
```

## 分步执行

如果需要单独执行某个步骤或调试：

### 步骤1：加载数据

```python
from data_loader import TelemetryDataLoader

loader = TelemetryDataLoader('data/train')
df = loader.load_by_satellite('m7')
```

### 步骤2：预处理

```python
from preprocessor import TimeSeriesPreprocessor

preprocessor = TimeSeriesPreprocessor()
result = preprocessor.preprocess_pipeline(df, apply_smoothing=True)
df_processed = result['processed']
```

### 步骤3：特征提取

```python
from feature_engineer import FeatureEngineer

engineer = FeatureEngineer()
df_features, feature_cols = engineer.create_feature_matrix(
    df_processed, 
    channels=['Second Harmonic Amplitude-M017PV002']
)
```

### 步骤4：训练模型

```python
from model import create_model
from trainer import ModelTrainer
import numpy as np

# 准备数据
data = df_features[feature_cols].values
data = np.nan_to_num(data)

# 归一化
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
data_norm = scaler.fit_transform(data)

# 创建模型
model = create_model('LSTM', input_dim=data_norm.shape[1], config={})

# 训练
trainer = ModelTrainer(model, device='cuda')
train_loader, val_loader = trainer.prepare_data(data_norm)
history = trainer.train(train_loader, val_loader, epochs=50, model_type='LSTM')
```

### 步骤5：检测异常

```python
from anomaly_detector import AnomalyDetector

detector = AnomalyDetector(model, device='cuda')
report = detector.compute_anomaly_report(
    data_norm, 
    df_features['timestamp'],
    model_type='LSTM'
)
```

### 步骤6：可视化

```python
from visualizer import Visualizer

viz = Visualizer()
viz.plot_anomaly_detection(
    df_features['timestamp'],
    df_features['Second Harmonic Amplitude-M017PV002'],
    report['smoothed_scores'],
    report['threshold'],
    report['anomalies'],
    'Second Harmonic Amplitude',
    filename='anomaly_detection.png'
)
```

## 输出文件

运行后会生成以下文件：

### 处理后的数据
- `outputs/processed_data/{卫星}_processed.csv` - 预处理后的数据
- `outputs/processed_data/{卫星}_features.csv` - 特征矩阵

### 模型文件
- `outputs/models/{卫星}_{模型}_model.pth` - 训练好的模型
- `outputs/models/{卫星}_scaler.pkl` - 归一化参数
- `outputs/models/{卫星}_training_history.json` - 训练历史

### 分析报告
- `outputs/{卫星}_anomaly_report.json` - 异常检测报告

### 可视化图表
- `outputs/figures/{卫星}_smoothing_comparison.png` - 平滑效果对比
- `outputs/figures/{卫星}_training_history.png` - 训练曲线
- `outputs/figures/{卫星}_score_distribution.png` - 异常分数分布
- `outputs/figures/{卫星}_{通道}_anomaly_detection.png` - 各通道异常检测结果
- `outputs/figures/{卫星}_multi_channel_anomalies.png` - 多通道异常总览

## 方法论

### 为什么使用这个方法？

1. **处理噪声**：原始数据噪声大，直接重构效果差。先平滑去噪，保留趋势。
2. **捕捉长期趋势**：使用多个窗口的统计特征，可以捕捉不同时间尺度的模式。
3. **少样本学习**：只有一个异常案例，使用无监督方法训练正常模式。
4. **隐空间表示**：在特征空间中，正常卫星应该聚集在一起，异常会偏离。

### 检测原理

1. 用正常数据训练自编码器
2. 模型学会重构正常模式
3. 异常数据的重构误差会更大
4. 通过阈值识别异常

## 常见问题

### 1. 显存不足

- 减小`SEQUENCE_LENGTH`或`batch_size`
- 使用更小的模型（GRU而非LSTM）
- 设置`USE_GPU = False`使用CPU

### 2. 检测出太多/太少异常

- 调整`THRESHOLD_PERCENTILE`（越高越严格）
- 尝试不同的`THRESHOLD_METHOD`
- 增大`ANOMALY_SCORE_SMOOTHING_WINDOW`减少误报

### 3. 训练效果不好

- 增加`epochs`
- 调整`learning_rate`
- 尝试不同的`MODEL_TYPE`
- 检查特征中是否有NaN值

### 4. 处理速度慢

- 启用GPU：`USE_GPU = True`
- 减少特征窗口数量
- 减小batch_size

## 调试技巧

1. **查看日志**：所有运行信息保存在`outputs/pipeline.log`
2. **可视化中间结果**：每个模块都有独立的可视化功能
3. **分步执行**：先单独测试每个模块，确认正常后再运行完整流程
4. **使用演示脚本**：`demo.py`使用合成数据，可快速验证系统功能

## 进阶使用

### 自定义特征

在`feature_engineer.py`中添加新的特征函数：

```python
def compute_custom_feature(self, signal, window):
    # 你的特征计算逻辑
    return custom_values
```

### 自定义模型

在`model.py`中添加新模型：

```python
class CustomAutoencoder(nn.Module):
    def __init__(self, input_dim, ...):
        # 你的模型架构
        pass
```

### 修改阈值策略

在`anomaly_detector.py`中实现新的阈值方法：

```python
def compute_threshold(self, scores, method='custom'):
    if method == 'custom':
        # 你的阈值计算逻辑
        threshold = ...
        return threshold
```

## 结果解读

### 异常分数含义

- **低分数**（接近0）：与训练数据模式相似，正常
- **高分数**（远超阈值）：与训练数据模式差异大，可能异常
- **阈值**：基于正常数据统计特性确定的分界线

### 异常段判断

系统会识别连续的异常时段，每个异常段包含：
- 起始/结束时间
- 持续时长（点数和小时）
- 在这些时段查看原始数据，分析异常原因

## 技术支持

遇到问题时：
1. 查看`outputs/pipeline.log`
2. 运行`demo.py`验证系统功能
3. 检查数据格式是否符合要求
4. 调整config.py中的参数

## 致谢

本系统基于深度学习和时序分析技术开发，用于卫星氢原子钟遥测数据的异常检测研究。