"""
Enhanced Demo Script with Comprehensive Visualization
This script generates synthetic telemetry data and visualizes each processing step
"""
import time

import numpy as np
import pandas as pd
import torch
from pathlib import Path
import logging
import argparse
import sys
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from matplotlib.gridspec import GridSpec

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

from config import *
from model import create_model
from trainer import EnhancedModelTrainer
from anomaly_detector import AnomalyDetector
from visualizer import Visualizer
from preprocessor import TimeSeriesPreprocessor
from typing import Optional, Tuple


def print_banner(text: str, char: str = '='):
    """Print a banner"""
    print(f"\n{char*80}")
    print(f"  {text}")
    print(f"{char*80}\n")


def visualize_preprocessing(df_raw, df_processed, channel_cols, save_dir, verbose=True):
    """
    可视化预处理步骤：原始数据 vs 平滑数据，数据缺失情况
    """
    if verbose:
        print(f"\n   📊 Creating preprocessing visualizations...")
    
    save_dir = Path(save_dir)
    
    # 1. 原始数据 vs 平滑数据对比（选择第一个channel）
    fig, axes = plt.subplots(3, 1, figsize=(16, 10))
    
    channel = channel_cols[0]
    
    # 找到原始数据中的这个channel
    if channel in df_raw.columns:
        # 子图1: 原始数据
        ax1 = axes[0]
        ax1.plot(df_raw['timestamp'], df_raw[channel], 
                color='#2E86AB', alpha=0.6, linewidth=0.8, label='Raw Data')
        ax1.set_ylabel(f'{channel}\n(Raw)', fontsize=10, fontweight='bold')
        ax1.set_title('Step 1: Raw Data with Gaps', fontsize=12, fontweight='bold')
        ax1.legend(loc='upper right')
        ax1.grid(True, alpha=0.3)
        
        # 子图2: 平滑后数据
        ax2 = axes[1]
        smoothed_cols = [col for col in df_processed.columns if col.startswith(channel) and '_smooth_' in col]
        if smoothed_cols:
            for i, smooth_col in enumerate(smoothed_cols):
                window = smooth_col.split('_smooth_')[-1]
                ax2.plot(df_processed['timestamp'], df_processed[smooth_col],
                        alpha=0.7, linewidth=1, label=f'Smoothed (window={window})')
            ax2.set_ylabel(f'{channel}\n(Smoothed)', fontsize=10, fontweight='bold')
            ax2.set_title('Step 2: Smoothed Data (Multiple Windows)', fontsize=12, fontweight='bold')
            ax2.legend(loc='upper right')
            ax2.grid(True, alpha=0.3)
        
        # 子图3: 对比图（原始 vs 最平滑）
        ax3 = axes[2]
        # 对齐时间戳进行对比
        merged = pd.merge(df_raw[['timestamp', channel]], 
                         df_processed[['timestamp', smoothed_cols[-1] if smoothed_cols else channel]], 
                         on='timestamp', how='inner')
        ax3.plot(merged['timestamp'], merged[channel], 
                color='#2E86AB', alpha=0.5, linewidth=0.8, label='Raw')
        if smoothed_cols:
            ax3.plot(merged['timestamp'], merged[smoothed_cols[-1]], 
                    color='#F18F01', alpha=0.8, linewidth=1.5, label='Smoothed (Final)')
        ax3.set_ylabel(f'{channel}\n(Comparison)', fontsize=10, fontweight='bold')
        ax3.set_xlabel('Time', fontsize=11, fontweight='bold')
        ax3.set_title('Step 3: Raw vs Smoothed Comparison', fontsize=12, fontweight='bold')
        ax3.legend(loc='upper right')
        ax3.grid(True, alpha=0.3)
    
    # 格式化x轴
    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d %H:%M'))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    fig.suptitle('Preprocessing Visualization: Smoothing Effect', 
                fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    save_path = save_dir / 'step2_preprocessing_smoothing.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    if verbose:
        print(f"      ✓ Saved: {save_path.name}")
    
    # 2. 数据缺失可视化
    fig, axes = plt.subplots(2, 1, figsize=(16, 8))
    
    # 计算时间间隔
    df_raw_sorted = df_raw.sort_values('timestamp')
    time_diffs = df_raw_sorted['timestamp'].diff().dt.total_seconds()
    expected_interval = 16  # seconds
    
    # 子图1: 时间间隔分布
    ax1 = axes[0]
    ax1.hist(time_diffs.dropna(), bins=50, color='#2E86AB', alpha=0.7, edgecolor='black')
    ax1.axvline(x=expected_interval, color='#F18F01', linestyle='--', linewidth=2, label=f'Expected ({expected_interval}s)')
    ax1.set_xlabel('Time Interval (seconds)', fontsize=11)
    ax1.set_ylabel('Frequency', fontsize=11)
    ax1.set_title('Time Interval Distribution (Gaps Detection)', fontsize=12, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 子图2: 间隙位置
    ax2 = axes[1]
    gap_threshold = expected_interval * 1.5
    gaps = time_diffs > gap_threshold
    gap_indices = np.where(gaps)[0]
    
    ax2.plot(df_raw_sorted['timestamp'].values, np.ones(len(df_raw_sorted)), 
            'o', markersize=2, color='#2E86AB', alpha=0.3, label='Data Points')
    
    for idx in gap_indices:
        ax2.axvspan(df_raw_sorted['timestamp'].iloc[idx-1], 
                   df_raw_sorted['timestamp'].iloc[idx],
                   alpha=0.3, color='#A23B72', label='Gap' if idx == gap_indices[0] else '')
    
    ax2.set_xlabel('Time', fontsize=11)
    ax2.set_ylabel('Data Availability', fontsize=11)
    ax2.set_title(f'Data Gaps Visualization ({len(gap_indices)} gaps detected)', 
                 fontsize=12, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d %H:%M'))
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    plt.tight_layout()
    save_path = save_dir / 'step2_preprocessing_gaps.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    if verbose:
        print(f"      ✓ Saved: {save_path.name}")
    
    logger.info(f"Created preprocessing visualizations")


def visualize_features(df_features, feature_cols, channel_cols, save_dir, verbose=True):
    """
    可视化特征工程：特征分布、相关性等
    """
    if verbose:
        print(f"\n   📊 Creating feature engineering visualizations...")
    
    save_dir = Path(save_dir)
    
    # 1. 特征分布（选择一些代表性特征）
    # 为每个channel选择均值、标准差、最大值特征
    sample_features = []
    for channel in channel_cols:
        for suffix in ['_mean_', '_std_', '_max_']:
            for col in feature_cols:
                if channel in col and suffix in col:
                    sample_features.append(col)
                    break
    
    sample_features = sample_features[:12]  # 最多12个特征
    
    if sample_features:
        n_features = len(sample_features)
        n_cols = 4
        n_rows = (n_features + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 3*n_rows))
        axes = axes.flatten() if n_rows > 1 else [axes] if n_cols == 1 else axes
        
        for idx, feature in enumerate(sample_features):
            ax = axes[idx]
            data = df_features[feature].dropna()
            
            ax.hist(data, bins=30, color='#2E86AB', alpha=0.7, edgecolor='black')
            ax.set_title(feature.replace('_smooth_', '\n').replace('Channel_', 'Ch'), 
                        fontsize=9)
            ax.set_xlabel('Value', fontsize=8)
            ax.set_ylabel('Frequency', fontsize=8)
            ax.grid(True, alpha=0.3)
            ax.tick_params(labelsize=8)
        
        # 隐藏多余的子图
        for idx in range(len(sample_features), len(axes)):
            axes[idx].axis('off')
        
        fig.suptitle('Feature Distributions (Sample Features)', 
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        save_path = save_dir / 'step3_feature_distributions.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        if verbose:
            print(f"      ✓ Saved: {save_path.name}")
    
    # 2. 特征统计汇总
    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(3, 2, figure=fig)
    
    # 按特征类型分组
    feature_types = {
        'Mean': [f for f in feature_cols if '_mean_' in f],
        'Std': [f for f in feature_cols if '_std_' in f],
        'Min': [f for f in feature_cols if '_min_' in f],
        'Max': [f for f in feature_cols if '_max_' in f],
        'Range': [f for f in feature_cols if '_range_' in f],
        'Median': [f for f in feature_cols if '_median_' in f]
    }
    
    # 子图1: 不同窗口大小的特征统计
    ax1 = fig.add_subplot(gs[0, :])
    window_stats = {}
    for feature in feature_cols:
        if '_mean_' in feature:
            window = feature.split('_')[-1]
            # Extract numeric part from strings like "10" or "w10"
            import re
            window_match = re.search(r'\d+', window)
            if window_match:
                window_num = window_match.group()
                if window_num not in window_stats:
                    window_stats[window_num] = []
                window_stats[window_num].append(df_features[feature].mean())
    
    if window_stats:
        windows = sorted(window_stats.keys(), key=lambda x: int(x))
        means = [np.mean(window_stats[w]) for w in windows]
        stds = [np.std(window_stats[w]) for w in windows]
        
        x = np.arange(len(windows))
        ax1.bar(x, means, yerr=stds, color='#2E86AB', alpha=0.7, 
               capsize=5, edgecolor='black', linewidth=1.5)
        ax1.set_xticks(x)
        ax1.set_xticklabels([f'Window {w}' for w in windows])
        ax1.set_ylabel('Average Feature Value', fontsize=11)
        ax1.set_title('Feature Statistics by Window Size', fontsize=12, fontweight='bold')
        ax1.grid(True, alpha=0.3, axis='y')
    
    # 子图2-7: 不同特征类型的分布
    positions = [(1, 0), (1, 1), (2, 0), (2, 1)]
    feature_type_list = list(feature_types.items())[:4]  # 取前4种类型
    
    for idx, (ftype, flist) in enumerate(feature_type_list):
        if not flist:
            continue
        ax = fig.add_subplot(gs[positions[idx]])
        
        # 计算这些特征的平均值
        values = [df_features[f].mean() for f in flist[:10]]  # 最多10个
        
        ax.barh(range(len(values)), values, color='#F18F01', alpha=0.7, edgecolor='black')
        ax.set_yticks(range(len(values)))
        ax.set_yticklabels([f.split('_')[-2][:15] for f in flist[:10]], fontsize=8)
        ax.set_xlabel('Average Value', fontsize=10)
        ax.set_title(f'{ftype} Features', fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
    
    fig.suptitle('Feature Engineering Summary', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    save_path = save_dir / 'step3_feature_summary.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    if verbose:
        print(f"      ✓ Saved: {save_path.name}")
    
    # 3. 特征相关性矩阵（选择部分特征）
    correlation_features = sample_features[:8] if len(sample_features) >= 8 else sample_features
    if correlation_features:
        corr_matrix = df_features[correlation_features].corr()
        
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # 使用seaborn绘制热图
        im = ax.imshow(corr_matrix, cmap='RdBu_r', aspect='auto', vmin=-1, vmax=1)
        
        # 设置刻度
        ax.set_xticks(np.arange(len(correlation_features)))
        ax.set_yticks(np.arange(len(correlation_features)))
        ax.set_xticklabels([f.replace('_smooth_', '\n').replace('Channel_', 'Ch')[:25] 
                           for f in correlation_features], fontsize=8, rotation=45, ha='right')
        ax.set_yticklabels([f.replace('_smooth_', '\n').replace('Channel_', 'Ch')[:25] 
                           for f in correlation_features], fontsize=8)
        
        # 添加数值标签
        for i in range(len(correlation_features)):
            for j in range(len(correlation_features)):
                text = ax.text(j, i, f'{corr_matrix.iloc[i, j]:.2f}',
                             ha="center", va="center", color="black", fontsize=8)
        
        # 添加颜色条
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Correlation Coefficient', fontsize=11)
        
        ax.set_title('Feature Correlation Matrix (Sample Features)', 
                    fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        save_path = save_dir / 'step3_feature_correlation.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        if verbose:
            print(f"      ✓ Saved: {save_path.name}")
    
    logger.info(f"Created feature engineering visualizations")


def visualize_data_preparation(data_raw, data_normalized, save_dir, verbose=True):
    """
    可视化数据准备：归一化前后对比
    """
    if verbose:
        print(f"\n   📊 Creating data preparation visualizations...")
    
    save_dir = Path(save_dir)
    
    # 1. 归一化前后对比
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    
    # 选择几个特征进行可视化
    n_features_to_show = min(4, data_raw.shape[1])
    feature_indices = np.linspace(0, data_raw.shape[1]-1, n_features_to_show, dtype=int)
    
    for idx, feat_idx in enumerate(feature_indices):
        row = idx // 2
        col = idx % 2
        ax = axes[row, col]
        
        # 绘制直方图对比
        ax.hist(data_raw[:, feat_idx], bins=30, alpha=0.5, color='#2E86AB', 
               label='Before Normalization', edgecolor='black')
        ax.hist(data_normalized[:, feat_idx], bins=30, alpha=0.5, color='#F18F01', 
               label='After Normalization', edgecolor='black')
        
        ax.set_xlabel('Value', fontsize=10)
        ax.set_ylabel('Frequency', fontsize=10)
        ax.set_title(f'Feature {feat_idx+1}', fontsize=11, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
    
    fig.suptitle('Data Normalization: Before vs After', 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    save_path = save_dir / 'step4_normalization.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    if verbose:
        print(f"      ✓ Saved: {save_path.name}")
    
    # 2. 整体数据分布统计
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # 子图1: 归一化前的分布
    ax1 = axes[0]
    # 计算每个特征的统计量
    means_before = data_raw.mean(axis=0)
    stds_before = data_raw.std(axis=0)
    
    ax1.scatter(range(len(means_before)), means_before, alpha=0.6, color='#2E86AB', s=20)
    ax1.fill_between(range(len(means_before)), 
                     means_before - stds_before, 
                     means_before + stds_before,
                     alpha=0.2, color='#2E86AB')
    ax1.set_xlabel('Feature Index', fontsize=11)
    ax1.set_ylabel('Value', fontsize=11)
    ax1.set_title('Before Normalization (Mean ± Std)', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # 子图2: 归一化后的分布
    ax2 = axes[1]
    means_after = data_normalized.mean(axis=0)
    stds_after = data_normalized.std(axis=0)
    
    ax2.scatter(range(len(means_after)), means_after, alpha=0.6, color='#F18F01', s=20)
    ax2.fill_between(range(len(means_after)), 
                     means_after - stds_after, 
                     means_after + stds_after,
                     alpha=0.2, color='#F18F01')
    ax2.axhline(y=0, color='black', linestyle='--', linewidth=1)
    ax2.set_xlabel('Feature Index', fontsize=11)
    ax2.set_ylabel('Value', fontsize=11)
    ax2.set_title('After Normalization (Mean ± Std)', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    fig.suptitle('Feature-wise Statistics Comparison', 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    save_path = save_dir / 'step4_statistics.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    if verbose:
        print(f"      ✓ Saved: {save_path.name}")
    
    logger.info(f"Created data preparation visualizations")


def generate_training_data(n_samples: int = 8000,
                           n_channels: int = 3,
                           gap_probability: float = 0.15,
                           max_gap_size: int = 50,
                           save_dir: Path = None,
                           verbose: bool = True,
                           segment_len_mean: Optional[int] = 500,
                           segment_len_jitter: int = 80,
                           gap_len_range: Tuple[int, int] = (100, 300)) -> pd.DataFrame:
    """
    生成纯正常数据用于训练

    Args:
        n_samples: 样本数量
        n_channels: 通道数
        其他参数与generate_synthetic_telemetry相同

    Returns:
        纯正常数据的DataFrame
    """
    if verbose:
        print_banner("📊 GENERATING TRAINING DATA (NORMAL ONLY)", '─')
        print(f"Configuration:")
        print(f"   Samples:           {n_samples:,}")
        print(f"   Channels:          {n_channels}")
        print(f"   Type:              NORMAL DATA ONLY (no anomalies)")

    logger.info(f"Generating {n_samples} samples of NORMAL training data...")

    # 生成时间戳
    timestamps = pd.date_range(start='2023-01-01', periods=n_samples, freq='16s')

    # 初始化dataframe
    df = pd.DataFrame({
        'timestamp': timestamps,
        'satellite_id': 'train',
        'channel_id': 0,
        'delay_flag': False,
        'parse_status': 0
    })

    # 生成正常信号
    t = np.linspace(0, 100, n_samples)

    for i in range(n_channels):
        if verbose and i == 0:
            print(f"\n   Generating channels...")

        # 正常模式: 缓慢漂移 + 噪声
        trend = -0.001 * t
        seasonal = 0.0000005 * np.sin(2 * np.pi * t / 1000)
        short_term = 0.0000002 * np.sin(2 * np.pi * t / 100)
        noise = np.random.randn(n_samples) * 0.05

        signal = 2.0 + trend + seasonal + short_term + noise

        channel_name = f'Channel_{i + 1}'
        df[channel_name] = signal

        if verbose:
            print(f"      ✓ {channel_name}: [{signal.min():.3f}, {signal.max():.3f}]")

    if verbose:
        print(f"\n   ✓ Generated {len(df):,} normal samples")

    # 引入数据缺口
    if segment_len_mean is not None:
        if verbose:
            print(f"\n   Introducing data gaps (segment-wise)...")

        N = len(df)
        indices_to_keep = []
        i = 0
        rng = np.random.default_rng()

        low_gap, high_gap = gap_len_range
        if low_gap < 1:
            low_gap = 1
        if high_gap < low_gap:
            high_gap = low_gap

        while i < N:
            keep_len = int(rng.normal(loc=segment_len_mean, scale=max(1, segment_len_jitter)))
            if keep_len < 1:
                keep_len = 1
            end_keep = min(i + keep_len, N)
            indices_to_keep.extend(range(i, end_keep))

            i = end_keep
            if i >= N:
                break
            gap_len = int(rng.integers(low=low_gap, high=high_gap + 1))
            i = min(i + gap_len, N)

        df = df.iloc[indices_to_keep].reset_index(drop=True)

        n_removed = N - len(df)
        if verbose:
            print(f"      ✓ Removed {n_removed:,} samples ({n_removed / N * 100:.2f}%)")
            print(f"      ✓ Remaining samples: {len(df):,}")

    # 保存训练数据
    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        csv_path = save_dir / 'train_normal_data.csv'
        df.to_csv(csv_path, index=False)
        if verbose:
            print(f"\n   💾 Saved training data to: {csv_path}")
        logger.info(f"Saved training data to {csv_path}")

    if verbose:
        print(f"\n   ✓ Final training dataset: {len(df):,} samples")
        print(f"   ✓ Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

    return df


def generate_test_data(n_samples: int = 3000,
                       n_channels: int = 3,
                       anomaly_start_pct: float = 0.3,
                       anomaly_type: str = 'decline',
                       gap_probability: float = 0.15,
                       max_gap_size: int = 50,
                       save_dir: Path = None,
                       verbose: bool = True,
                       segment_len_mean: Optional[int] = 500,
                       segment_len_jitter: int = 80,
                       gap_len_range: Tuple[int, int] = (100, 300)) -> pd.DataFrame:
    """
    生成测试数据(包含异常)

    Args:
        n_samples: 样本数量
        n_channels: 通道数
        anomaly_start_pct: 异常开始位置(百分比)
        anomaly_type: 异常类型
        其他参数与generate_synthetic_telemetry相同

    Returns:
        包含异常的测试数据DataFrame
    """
    anomaly_start = int(n_samples * anomaly_start_pct)

    if verbose:
        print_banner("📊 GENERATING TEST DATA (WITH ANOMALIES)", '─')
        print(f"Configuration:")
        print(f"   Samples:           {n_samples:,}")
        print(f"   Channels:          {n_channels}")
        print(f"   Anomaly start:     {anomaly_start:,} ({anomaly_start_pct:.0%})")
        print(f"   Anomaly type:      {anomaly_type}")

    logger.info(f"Generating {n_samples} samples of test data with {anomaly_type} anomalies...")

    # 生成时间戳(接续训练数据的时间)
    # 假设训练数据最后时间是2023-01-01 + 8000*16s
    train_end_time = pd.Timestamp('2023-01-01') + pd.Timedelta(seconds=8000 * 16)
    timestamps = pd.date_range(start=train_end_time, periods=n_samples, freq='16s')

    # 初始化dataframe
    df = pd.DataFrame({
        'timestamp': timestamps,
        'satellite_id': 'test',
        'channel_id': 0,
        'delay_flag': False,
        'parse_status': 0
    })

    # 生成信号
    t = np.linspace(0, 100, n_samples)

    for i in range(n_channels):
        if verbose and i == 0:
            print(f"\n   Generating channels...")

        # 正常模式
        trend = -0.001 * t
        seasonal = 0.0000005 * np.sin(2 * np.pi * t / 1000)
        short_term = 0.0000002 * np.sin(2 * np.pi * t / 100)
        noise = np.random.randn(n_samples) * 0.05

        signal = 2.0 + trend + seasonal + short_term + noise

        # 添加异常
        if anomaly_start < n_samples:
            anomaly_section = t[anomaly_start:] - t[anomaly_start]

            if anomaly_type == 'decline':
                anomaly_trend = -0.05 * anomaly_section
                signal[anomaly_start:] += anomaly_trend

            elif anomaly_type == 'spike':
                spike_period = 300
                for j in range(anomaly_start, n_samples, spike_period):
                    spike_width = 50
                    signal[j:min(j + spike_width, n_samples)] += 0.3

            elif anomaly_type == 'drift':
                signal[anomaly_start:] += 0.5

            elif anomaly_type == 'mixed':
                anomaly_trend = -0.01 * anomaly_section
                signal[anomaly_start:] += anomaly_trend

                spike_period = 300
                for j in range(anomaly_start, n_samples, spike_period):
                    spike_width = 30
                    signal[j:min(j + spike_width, n_samples)] += 0.2

        channel_name = f'Channel_{i + 1}'
        df[channel_name] = signal

        if verbose:
            print(f"      ✓ {channel_name}: [{signal.min():.3f}, {signal.max():.3f}]")

    if verbose:
        print(f"\n   ✓ Generated {len(df):,} samples (normal + anomalous)")

    # 引入数据缺口(与训练数据相同方式)
    if segment_len_mean is not None:
        if verbose:
            print(f"\n   Introducing data gaps (segment-wise)...")

        N = len(df)
        indices_to_keep = []
        i = 0
        rng = np.random.default_rng()

        low_gap, high_gap = gap_len_range
        if low_gap < 1:
            low_gap = 1
        if high_gap < low_gap:
            high_gap = low_gap

        while i < N:
            keep_len = int(rng.normal(loc=segment_len_mean, scale=max(1, segment_len_jitter)))
            if keep_len < 1:
                keep_len = 1
            end_keep = min(i + keep_len, N)
            indices_to_keep.extend(range(i, end_keep))

            i = end_keep
            if i >= N:
                break
            gap_len = int(rng.integers(low=low_gap, high=high_gap + 1))
            i = min(i + gap_len, N)

        df = df.iloc[indices_to_keep].reset_index(drop=True)

        n_removed = N - len(df)
        if verbose:
            print(f"      ✓ Removed {n_removed:,} samples ({n_removed / N * 100:.2f}%)")
            print(f"      ✓ Remaining samples: {len(df):,}")

    # 保存测试数据
    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        csv_path = save_dir / f'test_{anomaly_type}_data.csv'
        df.to_csv(csv_path, index=False)
        if verbose:
            print(f"\n   💾 Saved test data to: {csv_path}")
        logger.info(f"Saved test data to {csv_path}")

    if verbose:
        print(f"\n   ✓ Final test dataset: {len(df):,} samples")
        print(f"   ✓ Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
        print(f"   ✓ Anomaly injected at sample {anomaly_start:,}")

    return df

def generate_synthetic_telemetry(n_samples: int = 10000, 
                                 n_channels: int = 5,
                                 anomaly_start: int = 8000,
                                 anomaly_type: str = 'decline',
                                 gap_probability: float = 0.05,
                                 max_gap_size: int = 20,
                                 save_dir: Path = None,
                                 verbose: bool = True,
                                 # ==== 新增：按段生成参数（设置后启用“按段生成”逻辑） ====
                                 segment_len_mean: Optional[int] = None,     # 例如 500；为 None 时使用旧逻辑
                                 segment_len_jitter: int = 50,                # 段长抖动（标准差）
                                 gap_len_range: Tuple[int, int] = (5, 80)     # 段间 gap 长度范围（含端点）
                                 ) -> pd.DataFrame:
    """
    Generate synthetic telemetry data similar to hydrogen clock measurements
    with realistic data gaps.

    两种造缺口方式：
    1) 旧逻辑（默认，向后兼容）：
       - 基于 gap_probability 逐点触发缺口，缺口长度 [1, max_gap_size] 均匀随机。
       - 设置：segment_len_mean=None（默认）时启用。

    2) 新逻辑（按段生成，推荐）：
       - 连续“保留段”长度 ~ N(segment_len_mean, segment_len_jitter)，下限为1；
       - 段与段之间插入“缺口段”，长度在 gap_len_range 内均匀随机；
       - 设置：segment_len_mean=500（或其它正整数）即启用。

    参数
    ----
    n_samples : 总样本点数（无缺口的原始连续序列长度）
    n_channels : 通道数
    anomaly_start : 异常起点（索引）
    anomaly_type : 异常类型 ('decline' | 'spike' | 'drift' | 'mixed')
    gap_probability, max_gap_size : 仅用于旧逻辑
    save_dir : 若提供，则保存 CSV 到该目录
    verbose : 是否打印日志
    segment_len_mean : 按段生成的目标段长（设置后启用新逻辑）
    segment_len_jitter : 段长的标准差（正态抖动）
    gap_len_range : 段间缺口长度的均匀随机范围（含端点）

    返回
    ----
    df : 带 timestamp 与各通道数据（包含缺口后） 的 DataFrame
    """
    if verbose:
        print_banner("📊 GENERATING SYNTHETIC DATA", '─')
        print(f"Configuration:")
        print(f"   Samples:           {n_samples:,}")
        print(f"   Channels:          {n_channels}")
        print(f"   Anomaly start:     {anomaly_start:,}")
        print(f"   Anomaly type:      {anomaly_type}")
        if segment_len_mean is None:
            print(f"   Gap mode:          pointwise (prob={gap_probability:.2%}, max_gap={max_gap_size})")
        else:
            print(f"   Gap mode:          segment-wise")
            print(f"     segment ~        {segment_len_mean} ± {segment_len_jitter} points")
            print(f"     gap range:       {gap_len_range[0]}–{gap_len_range[1]} points")

    logger.info(f"Generating {n_samples} samples of synthetic telemetry data...")

    # Generate timestamps (16 second intervals like real data)
    timestamps = pd.date_range(start='2023-01-01', periods=n_samples, freq='16s')

    # Initialize dataframe
    df = pd.DataFrame({
        'timestamp': timestamps,
        'satellite_id': 'demo',
        'channel_id': 0,
        'delay_flag': False,
        'parse_status': 0
    })

    # Generate synthetic signals for each channel
    t = np.linspace(0, 100, n_samples)

    for i in range(n_channels):
        if verbose and i == 0:
            print(f"\n   Generating channels...")

        # Normal pattern: slow drift + noise
        trend = -0.001 * t                            # Slow declining trend
        seasonal = 0.0000005 * np.sin(2 * np.pi * t / 1000)  # Long period oscillation
        short_term = 0.0000002 * np.sin(2 * np.pi * t / 100) # Short period variation
        noise = np.random.randn(n_samples) * 0.05             # White noise

        signal = 2.0 + trend + seasonal + short_term + noise  # Base value around 2.0

        # Add anomaly based on type
        if anomaly_start < n_samples:
            anomaly_section = t[anomaly_start:] - t[anomaly_start]

            if anomaly_type == 'decline':
                anomaly_trend = -0.05 * anomaly_section
                signal[anomaly_start:] += anomaly_trend

            elif anomaly_type == 'spike':
                spike_period = 300
                for j in range(anomaly_start, n_samples, spike_period):
                    spike_width = 50
                    signal[j:min(j+spike_width, n_samples)] += 0.3

            elif anomaly_type == 'drift':
                signal[anomaly_start:] += 0.5

            elif anomaly_type == 'mixed':
                anomaly_trend = -0.01 * anomaly_section
                signal[anomaly_start:] += anomaly_trend

                spike_period = 300
                for j in range(anomaly_start, n_samples, spike_period):
                    spike_width = 30
                    signal[j:min(j+spike_width, n_samples)] += 0.2

        # Add channel to dataframe
        channel_name = f'Channel_{i+1}'
        df[channel_name] = signal

        if verbose:
            print(f"      ✓ {channel_name}: [{signal.min():.3f}, {signal.max():.3f}]")

    if verbose:
        print(f"\n   ✓ Generated {len(df):,} continuous samples")

    # ----------------------------------------------------------------------
    # Introduce data gaps
    # ----------------------------------------------------------------------
    if segment_len_mean is None:
        # ===== 旧逻辑：逐点掷硬币删点 =====
        if gap_probability > 0:
            if verbose:
                print(f"\n   Introducing data gaps (pointwise)...")

            indices_to_keep = []
            i = 0
            while i < len(df):
                if np.random.random() < gap_probability:
                    gap_size = np.random.randint(1, max_gap_size + 1)
                    i += gap_size                 # 跳过 gap_size 个点（删除）
                else:
                    indices_to_keep.append(i)     # 保留当前点
                    i += 1

            df_with_gaps = df.iloc[indices_to_keep].reset_index(drop=True)

            n_removed = len(df) - len(df_with_gaps)
            removal_rate = n_removed / len(df) * 100

            if verbose:
                print(f"      ✓ Removed {n_removed:,} samples ({removal_rate:.2f}%)")
                print(f"      ✓ Remaining samples: {len(df_with_gaps):,}")

            logger.info(f"Introduced gaps (pointwise): removed {n_removed} samples ({removal_rate:.2f}%)")
            df = df_with_gaps
    else:
        # ===== 新逻辑：按段生成（保留段 ~ N(mean, jitter)，段间插 gaps） =====
        if verbose:
            print(f"\n   Introducing data gaps (segment-wise)...")

        N = len(df)
        indices_to_keep = []
        i = 0
        rng = np.random.default_rng()

        # 合法性修正
        low_gap, high_gap = gap_len_range
        if low_gap < 1:
            low_gap = 1
        if high_gap < low_gap:
            high_gap = low_gap

        while i < N:
            # 1) 采样一个“保留段”长度（正态分布，标准差=segment_len_jitter），至少1
            keep_len = int(rng.normal(loc=segment_len_mean, scale=max(1, segment_len_jitter)))
            if keep_len < 1:
                keep_len = 1
            end_keep = min(i + keep_len, N)
            indices_to_keep.extend(range(i, end_keep))

            # 2) 插入一个“缺口段”，跳过这些点
            i = end_keep
            if i >= N:
                break
            gap_len = int(rng.integers(low=low_gap, high=high_gap + 1))
            i = min(i + gap_len, N)

        df_with_gaps = df.iloc[indices_to_keep].reset_index(drop=True)

        n_removed = len(df) - len(df_with_gaps)
        removal_rate = n_removed / len(df) * 100

        if verbose:
            print(f"      ✓ Removed {n_removed:,} samples ({removal_rate:.2f}%)")
            print(f"      ✓ Remaining samples: {len(df_with_gaps):,}")

            # 统计连续段长度分布（基于 indices_to_keep 相邻差值是否为 1）
            diffs = np.diff(np.array(indices_to_keep)) if len(indices_to_keep) > 1 else np.array([])
            segments = []
            run = 1
            for d in diffs:
                if d == 1:
                    run += 1
                else:
                    segments.append(run)
                    run = 1
            if len(indices_to_keep) > 0:
                segments.append(run)

            if segments:
                print(f"      ✓ Segment stats: mean={np.mean(segments):.1f}, "
                      f"median={np.median(segments):.1f}, min={np.min(segments)}, max={np.max(segments)}")

        logger.info(f"Introduced gaps (segment-wise): removed {n_removed} samples ({removal_rate:.2f}%)")
        df = df_with_gaps

    # Save raw data with gaps to CSV
    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        csv_path = save_dir / 'demo_synthetic_raw_data.csv'
        df.to_csv(csv_path, index=False)
        if verbose:
            print(f"\n   💾 Saved raw data (with gaps) to: {csv_path}")
        logger.info(f"Saved raw synthetic data to {csv_path}")

    if verbose:
        print(f"\n   ✓ Final dataset: {len(df):,} samples")
        print(f"   ✓ Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
        print(f"   ✓ Anomaly injected at original sample {anomaly_start:,}")

    logger.info(f"Generated data with {anomaly_type} anomaly; "
                f"gap mode={'segment-wise' if segment_len_mean is not None else 'pointwise'}")

    return df


def plot_complete_analysis(timestamps: pd.Series,
                           signals: dict,
                           anomaly_scores: np.ndarray,
                           threshold: float,
                           anomalies: np.ndarray,
                           save_path: Path,
                           verbose: bool = True):
    """
    Plot all channels and anomaly scores in a single figure
    Handles NaN values (gap markers) and excluded regions properly
    """
    if verbose:
        print(f"\n   Creating comprehensive analysis plot...")

    n_channels = len(signals)
    n_plots = n_channels + 1

    fig, axes = plt.subplots(n_plots, 1, figsize=(16, 3 * n_plots), sharex=True)

    if n_plots == 1:
        axes = [axes]

    # Plot each channel
    for idx, (channel_name, signal) in enumerate(signals.items()):
        ax = axes[idx]

        # Plot signal (NaN will automatically create breaks in the line)
        ax.plot(timestamps, signal, color='#2E86AB', alpha=0.7, linewidth=0.8, label='Signal')

        # Highlight detected anomalies (exclude -1 which are excluded regions)
        anomaly_mask = anomalies == 1
        if np.any(anomaly_mask):
            # Create continuous anomaly regions
            in_segment = False
            for i in range(len(timestamps)):
                if anomaly_mask[i] and not in_segment:
                    segment_start = i
                    in_segment = True
                elif (not anomaly_mask[i] or i == len(timestamps) - 1) and in_segment:
                    segment_end = i
                    # Only shade if not NaN
                    if not np.isnan(signal[segment_start:segment_end]).all():
                        ax.axvspan(timestamps.iloc[segment_start],
                                   timestamps.iloc[min(segment_end, len(timestamps) - 1)],
                                   alpha=0.2, color='#A23B72',
                                   label='Detected Anomaly' if segment_start == np.where(anomaly_mask)[0][0] else '')
                    in_segment = False

        # Highlight excluded regions (boundary regions and gaps)
        excluded_mask = anomalies == -1
        if np.any(excluded_mask):
            in_excluded = False
            for i in range(len(timestamps)):
                if excluded_mask[i] and not in_excluded:
                    excluded_start = i
                    in_excluded = True
                elif (not excluded_mask[i] or i == len(timestamps) - 1) and in_excluded:
                    excluded_end = i
                    ax.axvspan(timestamps.iloc[excluded_start],
                               timestamps.iloc[min(excluded_end, len(timestamps) - 1)],
                               alpha=0.15, color='gray',
                               label='Excluded (Boundary/Gap)' if excluded_start == np.where(excluded_mask)[0][
                                   0] else '')
                    in_excluded = False

        ax.set_ylabel(channel_name, fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3)

        if idx == 0:
            ax.legend(loc='upper right', fontsize=9)

        # Set y limits using nanmin and nanmax to ignore NaN values
        valid_signal = signal[~np.isnan(signal)]
        if len(valid_signal) > 0:
            y_range = valid_signal.max() - valid_signal.min()
            if y_range > 0:
                ax.set_ylim(valid_signal.min() - 0.1 * y_range,
                            valid_signal.max() + 0.1 * y_range)

    # Plot anomaly scores
    ax_score = axes[-1]

    # Plot scores (NaN will automatically create breaks)
    ax_score.plot(timestamps, anomaly_scores, color='#2E86AB',
                  alpha=0.8, linewidth=1.2, label='Anomaly Score')

    # Threshold line
    ax_score.axhline(y=threshold, color='#F18F01', linestyle='--',
                     linewidth=2, label=f'Threshold ({threshold:.4f})')

    # Fill detected anomalies
    if np.any(anomaly_mask):
        # Only fill where scores are not NaN
        valid_anomalies = anomaly_mask & ~np.isnan(anomaly_scores)
        ax_score.fill_between(timestamps, 0, anomaly_scores,
                              where=valid_anomalies, color='#A23B72',
                              alpha=0.3, label='Detected Anomaly')

    # Fill excluded regions
    if np.any(excluded_mask):
        # Use transform to fill full height regardless of y-axis limits
        ax_score.fill_between(timestamps, 0, 1,
                              where=excluded_mask, color='lightgray',
                              alpha=0.3, label='Excluded (Boundary/Gap)',
                              transform=ax_score.get_xaxis_transform())

    ax_score.set_ylabel('Anomaly Score', fontsize=11, fontweight='bold')
    ax_score.set_xlabel('Time', fontsize=12, fontweight='bold')
    ax_score.legend(loc='upper right', fontsize=9)
    ax_score.grid(True, alpha=0.3)

    # Set y limits for score plot
    valid_scores = anomaly_scores[~np.isnan(anomaly_scores)]
    if len(valid_scores) > 0:
        score_max = max(valid_scores.max(), threshold * 1.2)
        ax_score.set_ylim(-0.1, score_max * 1.1)

    # Format x-axis for all subplots
    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d %H:%M'))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

    fig.suptitle('Complete Anomaly Detection Analysis',
                 fontsize=16, fontweight='bold', y=0.995)

    plt.tight_layout()

    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    if verbose:
        print(f"   ✓ Saved comprehensive plot to: {save_path}")

    plt.close()

    logger.info(f"Saved comprehensive analysis plot to {save_path}")


def visualize_segments(df, segment_boundaries, save_path, verbose=True):
    """可视化segment分割情况"""
    if verbose:
        print(f"\n   📊 Creating segment visualization...")

    fig, ax = plt.subplots(figsize=(16, 4))

    # 绘制时间轴
    ax.plot(df['timestamp'], np.ones(len(df)), 'o', markersize=1,
            color='#2E86AB', alpha=0.5, label='Data Points')

    # 标记segment边界
    boundaries = [0] + segment_boundaries + [len(df)]
    colors = plt.cm.Set3(np.linspace(0, 1, len(boundaries) - 1))

    for i in range(len(boundaries) - 1):
        start_idx = boundaries[i]
        end_idx = boundaries[i + 1]
        ax.axvspan(df['timestamp'].iloc[start_idx],
                   df['timestamp'].iloc[end_idx - 1],
                   alpha=0.3, color=colors[i],
                   label=f'Segment {i + 1} ({end_idx - start_idx} points)')

    ax.set_xlabel('Time', fontsize=11, fontweight='bold')
    ax.set_ylabel('Segments', fontsize=11, fontweight='bold')
    ax.set_title('Data Segmentation (Training sequences won\'t cross these boundaries)',
                 fontsize=12, fontweight='bold')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)

    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d %H:%M'))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    if verbose:
        print(f"      ✓ Saved: {save_path.name}")


def run_demo(n_train_samples: int = 8000,
             n_test_samples: int = 3000,
             n_channels: int = 3,
             test_anomaly_start_pct: float = 0.3,
             test_anomaly_type: str = 'decline',
             gap_probability: float = 0.15,
             max_gap_size: int = 50,
             epochs: int = 20,
             batch_size: int = 64,
             seq_length: int = 100,
             model_type: str = 'LSTM',
             verbose: bool = True):
    """
    运行完整演示 - 训练集和测试集分离版本

    Args:
        n_train_samples: 训练样本数(纯正常数据)
        n_test_samples: 测试样本数(包含异常)
        n_channels: 通道数
        test_anomaly_start_pct: 测试集中异常开始位置(百分比)
        test_anomaly_type: 测试集异常类型
        其他参数同之前
    """
    start_time = datetime.now()

    if verbose:
        print_banner("🚀 ANOMALY DETECTION DEMO - TRAIN/TEST SEPARATED", '=')
        print("This demo will:")
        print("  1. Generate TRAINING data (pure normal)")
        print("  2. Generate TEST data (with anomalies)")
        print("  3. Preprocess both datasets")
        print("  4. Extract features")
        print("  5. Train model on TRAINING data only")
        print("  6. Detect anomalies on TEST data only")
        print("  7. Create visualizations")
        print("=" * 80)

    # 创建目录
    demo_dir = OUTPUT_DIR / "demo_separated"
    demo_data_dir = demo_dir / "data"
    demo_figure_dir = demo_dir / "figures"
    demo_model_dir = demo_dir / "models"

    for dir_path in [demo_dir, demo_data_dir, demo_figure_dir, demo_model_dir]:
        dir_path.mkdir(parents=True, exist_ok=True)

    channel_cols = [f'Channel_{i + 1}' for i in range(n_channels)]

    # ========================================================================
    # STEP 1: 生成训练数据(纯正常)
    # ========================================================================
    if verbose:
        print_banner("STEP 1: GENERATING TRAINING DATA (NORMAL)", '─')

    logger.info("STEP 1: GENERATING TRAINING DATA")

    df_train_raw = generate_training_data(
        n_samples=n_train_samples,
        n_channels=n_channels,
        segment_len_mean=500,
        segment_len_jitter=80,
        gap_len_range=(100, 300),
        save_dir=demo_data_dir,
        verbose=verbose
    )

    # ========================================================================
    # STEP 2: 生成测试数据(包含异常)
    # ========================================================================
    if verbose:
        print_banner("STEP 2: GENERATING TEST DATA (WITH ANOMALIES)", '─')

    logger.info("STEP 2: GENERATING TEST DATA")

    df_test_raw = generate_test_data(
        n_samples=n_test_samples,
        n_channels=n_channels,
        anomaly_start_pct=test_anomaly_start_pct,
        anomaly_type=test_anomaly_type,
        segment_len_mean=500,
        segment_len_jitter=80,
        gap_len_range=(100, 300),
        save_dir=demo_data_dir,
        verbose=verbose
    )

    # ========================================================================
    # STEP 3: 预处理训练数据
    # ========================================================================
    if verbose:
        print_banner("STEP 3: PREPROCESSING TRAINING DATA", '─')

    logger.info("STEP 3: PREPROCESSING TRAINING DATA")

    preprocessor = TimeSeriesPreprocessor()

    df_train_channels = df_train_raw[['timestamp', 'satellite_id'] + channel_cols].copy()

    train_preprocess_result = preprocessor.preprocess_pipeline(
        df_train_channels,
        apply_smoothing=True,
        apply_resampling=False,
        split_gaps=True,
        insert_gap_markers=False  # 训练时不需要gap markers
    )

    df_train_processed = train_preprocess_result['processed']

    if verbose:
        print(f"\n✓ Training data preprocessing completed:")
        print(f"   Original points:  {len(df_train_channels):,}")
        print(f"   Processed points: {len(df_train_processed):,}")
        print(f"   Segments:         {train_preprocess_result['metadata']['num_segments']}")

    # ========================================================================
    # STEP 4: 预处理测试数据
    # ========================================================================
    if verbose:
        print_banner("STEP 4: PREPROCESSING TEST DATA", '─')

    logger.info("STEP 4: PREPROCESSING TEST DATA")

    df_test_channels = df_test_raw[['timestamp', 'satellite_id'] + channel_cols].copy()

    test_preprocess_result = preprocessor.preprocess_pipeline(
        df_test_channels,
        apply_smoothing=True,
        apply_resampling=False,
        split_gaps=True,
        insert_gap_markers=True  # 测试时需要gap markers用于可视化
    )

    df_test_processed = test_preprocess_result['processed']

    if verbose:
        print(f"\n✓ Test data preprocessing completed:")
        print(f"   Original points:  {len(df_test_channels):,}")
        print(f"   Processed points: {len(df_test_processed):,}")
        print(f"   Segments:         {test_preprocess_result['metadata']['num_segments']}")

    # ========================================================================
    # STEP 5: 特征工程 - 训练数据
    # ========================================================================
    if verbose:
        print_banner("STEP 5: FEATURE ENGINEERING - TRAINING DATA", '─')

    logger.info("STEP 5: FEATURE ENGINEERING - TRAINING DATA")

    from feature_engineer import FeatureEngineer

    engineer = FeatureEngineer(windows=[10, 30, 60])

    smoothed_channels = []
    for channel in channel_cols:
        if channel in df_train_processed.columns:
            smoothed_col = f'{channel}_smooth_{SMOOTHING_WINDOWS[-1]}'
            if smoothed_col in df_train_processed.columns:
                smoothed_channels.append(smoothed_col)
            else:
                smoothed_channels.append(channel)

    if verbose:
        print(f"Extracting features from training data...")

    df_train_features, feature_cols = engineer.create_feature_matrix(
        df_train_processed,
        smoothed_channels,
        include_cross_features=False
    )

    if verbose:
        print(f"\n✓ Training features created:")
        print(f"   Shape: {df_train_features.shape}")
        print(f"   Features: {len(feature_cols)}")

    # ========================================================================
    # STEP 6: 特征工程 - 测试数据
    # ========================================================================
    if verbose:
        print_banner("STEP 6: FEATURE ENGINEERING - TEST DATA", '─')

    logger.info("STEP 6: FEATURE ENGINEERING - TEST DATA")

    smoothed_channels_test = []
    for channel in channel_cols:
        if channel in df_test_processed.columns:
            smoothed_col = f'{channel}_smooth_{SMOOTHING_WINDOWS[-1]}'
            if smoothed_col in df_test_processed.columns:
                smoothed_channels_test.append(smoothed_col)
            else:
                smoothed_channels_test.append(channel)

    if verbose:
        print(f"Extracting features from test data...")

    df_test_features, _ = engineer.create_feature_matrix(
        df_test_processed,
        smoothed_channels_test,
        include_cross_features=False
    )

    if verbose:
        print(f"\n✓ Test features created:")
        print(f"   Shape: {df_test_features.shape}")
        print(f"   Features: {len(feature_cols)}")

    # ========================================================================
    # STEP 7: 数据准备
    # ========================================================================
    if verbose:
        print_banner("STEP 7: DATA PREPARATION", '─')

    logger.info("STEP 7: DATA PREPARATION")

    # 训练数据
    train_data = df_train_features[feature_cols].values
    train_gap_mask = np.any(np.isnan(train_data), axis=1)
    train_data = np.nan_to_num(train_data, nan=0.0, posinf=1e10, neginf=-1e10)

    # 测试数据
    test_data = df_test_features[feature_cols].values
    test_gap_mask = np.any(np.isnan(test_data), axis=1)
    test_data = np.nan_to_num(test_data, nan=0.0, posinf=1e10, neginf=-1e10)

    if verbose:
        print(f"Data preparation:")
        print(f"   Training data: {train_data.shape}")
        print(f"   Test data:     {test_data.shape}")
        print(f"   Training gaps: {train_gap_mask.sum():,}")
        print(f"   Test gaps:     {test_gap_mask.sum():,}")

    # 使用训练数据拟合scaler
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    train_data_normalized = scaler.fit_transform(train_data)
    test_data_normalized = scaler.transform(test_data)  # 使用训练数据的scaler

    if verbose:
        print(f"\n✓ Data normalized:")
        print(f"   Train range: [{train_data_normalized.min():.3f}, {train_data_normalized.max():.3f}]")
        print(f"   Test range:  [{test_data_normalized.min():.3f}, {test_data_normalized.max():.3f}]")

    # ========================================================================
    # STEP 8: 模型训练(仅使用训练数据)
    # ========================================================================
    if verbose:
        print_banner("STEP 8: TRAINING MODEL (ON TRAINING DATA ONLY)", '─')

    logger.info("STEP 8: TRAINING MODEL")

    device = 'cuda' if torch.cuda.is_available() and USE_GPU else 'cpu'

    if verbose:
        print(f"Model configuration:")
        print(f"   Type: {model_type}")
        print(f"   Device: {device}")
        print(f"   Training on: {len(train_data_normalized):,} normal samples")

    model = create_model(
        model_type,
        train_data_normalized.shape[1],
        TCN_CONFIG if model_type == 'TCN' else LSTM_CONFIG
    )

    trainer = EnhancedModelTrainer(model, device, verbose=verbose)

    # 准备训练数据(80/20 train/val split)
    train_loader, val_loader = trainer.prepare_data(
        train_data_normalized,
        seq_length=seq_length,
        batch_size=batch_size,
        segment_boundaries=train_preprocess_result.get('segment_boundaries', None)
    )

    # 训练
    history = trainer.train(
        train_loader,
        val_loader,
        epochs=epochs,
        model_type=model_type,
        save_path=demo_model_dir / f'{model_type}_model.pth'
    )

    logger.info(f"Training completed. Best val loss: {history['best_val_loss']:.6f}")

    # ========================================================================
    # STEP 9: 异常检测(仅在测试数据上)
    # ========================================================================
    if verbose:
        print_banner("STEP 9: ANOMALY DETECTION (ON TEST DATA ONLY)", '─')

    logger.info("STEP 9: ANOMALY DETECTION ON TEST DATA")

    detector = AnomalyDetector(model, device, verbose=verbose)

    # 创建测试数据的valid mask
    test_valid_mask = np.ones(len(test_data_normalized), dtype=bool)
    test_valid_mask = test_valid_mask & (~test_gap_mask)

    if 'boundary_region' in df_test_features.columns:
        boundary_mask = df_test_features['boundary_region'].values
        test_valid_mask = test_valid_mask & (~boundary_mask)
        if verbose:
            print(f"⚠️  Excluding {boundary_mask.sum():,} boundary points from test data")

    test_valid_indices = np.where(test_valid_mask)[0]
    test_data_for_detection = test_data_normalized[test_valid_mask]
    test_timestamps_for_detection = df_test_features['timestamp'].iloc[test_valid_indices]

    if verbose:
        print(f"\n✓ Test data prepared for detection:")
        print(f"   Total test points:     {len(test_data_normalized):,}")
        print(f"   Valid points:          {len(test_data_for_detection):,}")
        print(f"   Excluded points:       {len(test_data_normalized) - len(test_data_for_detection):,}")

    # 计算异常报告
    test_report = detector.compute_anomaly_report(
        test_data_for_detection,
        test_timestamps_for_detection,
        seq_length=seq_length,
        model_type=model_type,
        batch_size=batch_size
    )

    # 映射回完整测试数据
    full_test_anomalies = np.zeros(len(test_data_normalized), dtype=int)
    full_test_anomalies[test_valid_indices] = test_report['anomalies']
    full_test_anomalies[~test_valid_mask] = -1  # 标记为excluded

    full_test_scores = np.zeros(len(test_data_normalized))
    full_test_scores[test_valid_indices] = test_report['smoothed_scores']
    full_test_scores[~test_valid_mask] = np.nan

    test_report['anomalies'] = full_test_anomalies
    test_report['smoothed_scores'] = full_test_scores
    test_report['raw_scores'] = full_test_scores.copy()

    # ========================================================================
    # STEP 10: 可视化结果
    # ========================================================================
    if verbose:
        print_banner("STEP 10: VISUALIZING RESULTS", '─')

    logger.info("STEP 10: CREATING VISUALIZATIONS")

    viz = Visualizer(demo_figure_dir)

    # ====== 新增: 训练数据可视化 ======
    if verbose:
        print(f"\n📊 Visualizing TRAINING data (normal baseline)...")

    # 1. 训练数据平滑处理对比图
    if verbose:
        print(f"\n   Creating smoothing comparison plots...")

    visualize_preprocessing(
        df_train_raw,
        df_train_processed,
        channel_cols,
        demo_figure_dir,
        verbose=verbose
    )

    # 1. 训练数据时序图 - 多通道
    train_signals_processed = {}
    for channel in channel_cols:
        smoothed_col = f'{channel}_smooth_{SMOOTHING_WINDOWS[-1]}'
        col_to_plot = smoothed_col if smoothed_col in df_train_features.columns else channel
        if col_to_plot in df_train_features.columns:
            train_signals_processed[channel] = df_train_features[col_to_plot].values

    if train_signals_processed:
        # 多通道时序图
        viz.plot_time_series(
            df_train_features['timestamp'],
            train_signals_processed,
            title="Training Data - Normal Baseline (All Channels)",
            filename="train_normal_timeseries.png",
            figsize=(16, 3 * len(train_signals_processed))
        )
        if verbose:
            print(f"   ✓ Training time series (all channels)")

    # 2. 训练数据 - 各通道详细图(原始 vs 平滑)
    for channel in channel_cols:
        smoothed_col = f'{channel}_smooth_{SMOOTHING_WINDOWS[-1]}'
        col_to_plot = smoothed_col if smoothed_col in df_train_features.columns else channel

        if col_to_plot in df_train_features.columns:
            # 获取原始信号
            merged_data = pd.merge(
                df_train_features[['timestamp', col_to_plot]],
                df_train_raw[['timestamp', channel]],
                on='timestamp',
                how='left'
            )

            if channel in merged_data.columns:
                raw_signal = merged_data[channel].values
                smoothed_signal = merged_data[col_to_plot].values

                # 创建训练数据的原始vs平滑对比图
                fig, axes = plt.subplots(2, 1, figsize=(16, 8))

                # 子图1: 原始信号
                axes[0].plot(df_train_features['timestamp'], raw_signal,
                             color='#95a5a6', alpha=0.6, linewidth=0.6, label='Raw Signal')
                axes[0].set_ylabel(f'{channel}\n(Raw)', fontsize=11, fontweight='bold')
                axes[0].set_title(f'Training Data: {channel} - Raw Signal',
                                  fontsize=13, fontweight='bold')
                axes[0].legend(loc='upper right', fontsize=9)
                axes[0].grid(True, alpha=0.3)

                # 子图2: 平滑信号
                axes[1].plot(df_train_features['timestamp'], smoothed_signal,
                             color=COLOR_NORMAL, alpha=0.8, linewidth=1.2, label='Smoothed Signal')
                axes[1].set_ylabel(f'{channel}\n(Smoothed)', fontsize=11, fontweight='bold')
                axes[1].set_xlabel('Time', fontsize=11, fontweight='bold')
                axes[1].set_title(f'Training Data: {channel} - Smoothed Signal',
                                  fontsize=13, fontweight='bold')
                axes[1].legend(loc='upper right', fontsize=9)
                axes[1].grid(True, alpha=0.3)

                # 格式化x轴
                for ax in axes:
                    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d %H:%M'))
                    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

                plt.tight_layout()
                save_path = demo_figure_dir / f"train_{channel}_raw_vs_smoothed.png"
                plt.savefig(save_path, dpi=FIGURE_DPI, bbox_inches='tight')
                plt.close()

    if verbose:
        print(f"   ✓ Training data detailed plots ({len(channel_cols)} channels)")

    # 3. 训练数据统计特性可视化
    fig, axes = plt.subplots(len(channel_cols), 1, figsize=(16, 4 * len(channel_cols)))
    if len(channel_cols) == 1:
        axes = [axes]

    for idx, channel in enumerate(channel_cols):
        smoothed_col = f'{channel}_smooth_{SMOOTHING_WINDOWS[-1]}'
        col_to_plot = smoothed_col if smoothed_col in df_train_features.columns else channel

        if col_to_plot in df_train_features.columns:
            signal = df_train_features[col_to_plot].values
            timestamps = df_train_features['timestamp']

            ax = axes[idx]

            # 绘制信号
            ax.plot(timestamps, signal, color=COLOR_NORMAL, alpha=0.7, linewidth=0.8)

            # 添加统计信息
            mean = np.nanmean(signal)
            std = np.nanstd(signal)
            ax.axhline(y=mean, color='red', linestyle='--', linewidth=1.5,
                       label=f'Mean: {mean:.4f}')
            ax.axhline(y=mean + std, color='orange', linestyle=':', linewidth=1,
                       label=f'Mean ± Std: [{mean - std:.4f}, {mean + std:.4f}]')
            ax.axhline(y=mean - std, color='orange', linestyle=':', linewidth=1)

            # 填充std范围
            ax.fill_between(timestamps, mean - std, mean + std,
                            alpha=0.2, color='orange')

            ax.set_ylabel(channel, fontsize=11, fontweight='bold')
            ax.set_title(f'Training Data Statistics: {channel}',
                         fontsize=12, fontweight='bold')
            ax.legend(loc='upper right', fontsize=9)
            ax.grid(True, alpha=0.3)
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d %H:%M'))
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

    axes[-1].set_xlabel('Time', fontsize=12, fontweight='bold')

    plt.tight_layout()
    save_path = demo_figure_dir / "train_statistics_overview.png"
    plt.savefig(save_path, dpi=FIGURE_DPI, bbox_inches='tight')
    plt.close()

    if verbose:
        print(f"   ✓ Training data statistics overview")

    # ====== 原有的训练历史可视化 ======
    if verbose:
        print(f"\n📈 Visualizing MODEL training history...")

    # 1. 训练历史
    viz.plot_training_history(
        history['train_losses'],
        history['val_losses'],
        filename="training_history.png"
    )
    if verbose:
        print(f"   ✓ Training history")

    # ====== 测试数据可视化 ======
    if verbose:
        print(f"\n🔍 Visualizing TEST results (anomaly detection)...")

    # 2. 测试集分数分布
    valid_test_scores = full_test_scores[~np.isnan(full_test_scores)]
    viz.plot_score_distribution(
        valid_test_scores,
        test_report['threshold'],
        filename="test_score_distribution.png"
    )
    if verbose:
        print(f"   ✓ Test score distribution")

    # 3. 各通道的异常检测结果
    for channel in channel_cols:
        smoothed_col = f'{channel}_smooth_{SMOOTHING_WINDOWS[-1]}'
        col_to_plot = smoothed_col if smoothed_col in df_test_features.columns else channel

        if col_to_plot in df_test_features.columns:
            # 获取原始和平滑信号
            merged_data = pd.merge(
                df_test_features[['timestamp', col_to_plot]],
                df_test_raw[['timestamp', channel]],
                on='timestamp',
                how='left'
            )

            raw_signal = merged_data[channel].values if channel in merged_data.columns else None
            boundary_mask = df_test_features[
                'boundary_region'].values if 'boundary_region' in df_test_features.columns else None

            # 绘制异常检测图
            viz.plot_anomaly_detection(
                df_test_features['timestamp'],
                df_test_features[col_to_plot].values,
                full_test_scores,
                test_report['threshold'],
                full_test_anomalies,
                f"{channel} (TEST)",
                filename=f"test_{channel}_anomaly_detection.png",
                raw_signal=raw_signal,
                boundary_mask=boundary_mask
            )

            # 绘制详细残差图
            if raw_signal is not None:
                viz.plot_anomaly_detection_with_residual(
                    df_test_features['timestamp'],
                    df_test_features[col_to_plot].values,
                    raw_signal,
                    full_test_scores,
                    test_report['threshold'],
                    full_test_anomalies,
                    f"{channel} (TEST)",
                    filename=f"test_{channel}_detailed_residual.png"
                )

    if verbose:
        print(f"   ✓ Individual channel anomaly detection ({len(channel_cols)} channels)")

    # 4. 测试集多通道视图
    test_signals_processed = {}
    for channel in channel_cols:
        smoothed_col = f'{channel}_smooth_{SMOOTHING_WINDOWS[-1]}'
        col_to_plot = smoothed_col if smoothed_col in df_test_features.columns else channel
        if col_to_plot in df_test_features.columns:
            test_signals_processed[channel] = df_test_features[col_to_plot].values

    if test_signals_processed:
        viz.plot_multi_channel_anomalies(
            df_test_features['timestamp'],
            test_signals_processed,
            full_test_anomalies,
            filename="test_multi_channel_anomalies.png"
        )
        if verbose:
            print(f"   ✓ Multi-channel anomaly view")

    # 5. 完整分析图
    plot_complete_analysis(
        df_test_features['timestamp'],
        test_signals_processed,
        full_test_scores,
        test_report['threshold'],
        full_test_anomalies,
        demo_figure_dir / "test_complete_analysis.png",
        verbose=verbose
    )
    if verbose:
        print(f"   ✓ Complete analysis plot")

    # ====== 新增: 训练vs测试对比图 ======
    if verbose:
        print(f"\n📊 Creating TRAIN vs TEST comparison...")

    # 为每个通道创建训练vs测试对比图
    for channel in channel_cols:
        smoothed_col = f'{channel}_smooth_{SMOOTHING_WINDOWS[-1]}'

        # 获取训练数据
        train_col = smoothed_col if smoothed_col in df_train_features.columns else channel
        test_col = smoothed_col if smoothed_col in df_test_features.columns else channel

        if train_col in df_train_features.columns and test_col in df_test_features.columns:
            fig, axes = plt.subplots(3, 1, figsize=(16, 12))

            # 子图1: 训练数据(正常)
            axes[0].plot(df_train_features['timestamp'],
                         df_train_features[train_col].values,
                         color=COLOR_NORMAL, alpha=0.8, linewidth=0.8, label='Training (Normal)')
            axes[0].set_ylabel(f'{channel}\n(Training)', fontsize=11, fontweight='bold')
            axes[0].set_title(f'{channel} - Training Data (Normal Baseline)',
                              fontsize=13, fontweight='bold')
            axes[0].legend(loc='upper right', fontsize=10)
            axes[0].grid(True, alpha=0.3)

            # 子图2: 测试数据(含异常)
            axes[1].plot(df_test_features['timestamp'],
                         df_test_features[test_col].values,
                         color=COLOR_NORMAL, alpha=0.8, linewidth=0.8, label='Test Data')

            # 标记异常区域
            anomaly_mask = full_test_anomalies == 1
            if np.any(anomaly_mask):
                axes[1].scatter(df_test_features['timestamp'][anomaly_mask],
                                df_test_features[test_col].values[anomaly_mask],
                                color=COLOR_ANOMALY, s=15, alpha=0.6,
                                label='Detected Anomalies', zorder=5)

            axes[1].set_ylabel(f'{channel}\n(Test)', fontsize=11, fontweight='bold')
            axes[1].set_title(f'{channel} - Test Data (With {test_anomaly_type.capitalize()} Anomaly)',
                              fontsize=13, fontweight='bold')
            axes[1].legend(loc='upper right', fontsize=10)
            axes[1].grid(True, alpha=0.3)

            # 子图3: 异常分数
            axes[2].plot(df_test_features['timestamp'], full_test_scores,
                         color=COLOR_NORMAL, alpha=0.8, linewidth=1, label='Anomaly Score')
            axes[2].axhline(y=test_report['threshold'], color=COLOR_THRESHOLD,
                            linestyle='--', linewidth=2,
                            label=f'Threshold ({test_report["threshold"]:.4f})')

            if np.any(anomaly_mask):
                valid_anomalies = anomaly_mask & (~np.isnan(full_test_scores))
                axes[2].fill_between(df_test_features['timestamp'], 0, full_test_scores,
                                     where=valid_anomalies, color=COLOR_ANOMALY,
                                     alpha=0.3, label='Detected Anomaly')

            axes[2].set_ylabel('Anomaly Score', fontsize=11, fontweight='bold')
            axes[2].set_xlabel('Time', fontsize=12, fontweight='bold')
            axes[2].set_title('Anomaly Detection Score', fontsize=13, fontweight='bold')
            axes[2].legend(loc='upper right', fontsize=10)
            axes[2].grid(True, alpha=0.3)

            # 格式化x轴
            for ax in axes:
                ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d %H:%M'))
                plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

            plt.tight_layout()
            save_path = demo_figure_dir / f"comparison_{channel}_train_vs_test.png"
            plt.savefig(save_path, dpi=FIGURE_DPI, bbox_inches='tight')
            plt.close()

    if verbose:
        print(f"   ✓ Train vs Test comparison ({len(channel_cols)} channels)")

    if verbose:
        print_banner("✅ DEMO COMPLETED SUCCESSFULLY", '=')
        print(f"📊 Data Summary:")
        print(f"   Training samples (normal):  {len(df_train_raw):,} → {len(df_train_processed):,} (after gaps)")
        print(f"   Test samples (w/ anomaly):  {len(df_test_raw):,} → {len(df_test_processed):,} (after gaps)")
        print(f"   Channels:                   {n_channels}")
        print(f"   Features:                   {len(feature_cols)}")
        print(f"\n🤖 Model Training:")
        print(f"   Model type:                 {model_type}")
        print(f"   Training epochs:            {history['final_epoch']}/{epochs}")
        print(f"   Best val loss:              {history['best_val_loss']:.6f}")
        print(f"   Trained on:                 NORMAL DATA ONLY")
        print(f"\n🔍 Anomaly Detection (Test Set):")
        print(f"   Test anomaly type:          {test_anomaly_type}")
        print(f"   Threshold:                  {test_report['threshold']:.6f}")
        print(f"   Detected anomalies:         {np.sum(full_test_anomalies == 1):,}")
        print(
            f"   Detection rate:             {np.sum(full_test_anomalies == 1) / np.sum(test_valid_mask) * 100:.2f}%")
        print(f"   Anomaly segments:           {len(test_report['segments'])}")
        print(f"\n💾 Outputs:")
        print(f"   Data:    {demo_data_dir}")
        print(f"   Models:  {demo_model_dir}")
        print(f"   Figures: {demo_figure_dir}")
        print(f"\n📈 Visualization files created:")
        print(f"\n   TRAINING DATA (Normal Baseline):")
        print(f"   • train_normal_timeseries.png          (所有通道时序)")
        print(f"   • train_statistics_overview.png        (统计特性)")
        print(f"   • train_{{channel}}_raw_vs_smoothed.png (原始vs平滑)")
        print(f"\n   MODEL TRAINING:")
        print(f"   • training_history.png                 (训练历史)")
        print(f"\n   TEST DATA (Anomaly Detection):")
        print(f"   • test_complete_analysis.png           (完整分析)")
        print(f"   • test_multi_channel_anomalies.png     (多通道异常)")
        print(f"   • test_score_distribution.png          (分数分布)")
        print(f"   • test_{{channel}}_anomaly_detection.png")
        print(f"   • test_{{channel}}_detailed_residual.png")
        print(f"\n   COMPARISON:")
        print(f"   • comparison_{{channel}}_train_vs_test.png (训练vs测试对比)")
        print("=" * 80 + "\n")

        return {
            'train_data': {
                'raw': df_train_raw,
                'processed': df_train_processed,
                'features': df_train_features
            },
            'test_data': {
                'raw': df_test_raw,
                'processed': df_test_processed,
                'features': df_test_features
            },
            'model': model,
            'history': history,
            'test_report': test_report,
            'feature_cols': feature_cols
        }


def run_demo_multi_test(n_train_samples: int = 8000,
                        n_test_samples: int = 3000,
                        n_channels: int = 3,
                        test_anomaly_start_pct: float = 0.3,
                        gap_probability: float = 0.15,
                        max_gap_size: int = 50,
                        epochs: int = 20,
                        batch_size: int = 64,
                        seq_length: int = 100,
                        model_type: str = 'LSTM',
                        verbose: bool = True,
                        inference_only: bool = False,
                        model_path: str = None):
    """
    运行完整演示 - 训练集和多个测试集分离版本

    测试集包括：
    1. 纯正常数据（对照组）
    2. decline异常（缓慢下降）
    3. spike异常（周期性尖峰）
    4. drift异常（突然漂移）
    5. mixed异常（混合异常）
    """
    start_time = datetime.now()

    if verbose:
        print_banner("🚀 ANOMALY DETECTION DEMO - MULTIPLE TEST SETS", '=')
        print("This demo will:")
        print("  1. Generate TRAINING data (pure normal)")
        print("  2. Generate MULTIPLE TEST datasets:")
        print("     - Normal (control)")
        print("     - Decline anomaly")
        print("     - Spike anomaly")
        print("     - Drift anomaly")
        print("     - Mixed anomaly")
        print("  3. Train model on TRAINING data only")
        print("  4. Evaluate on EACH test set separately")
        print("  5. Compare results across all test sets")
        print("=" * 80)

    # 创建目录
    demo_dir = OUTPUT_DIR / "demo_multi_test"
    demo_data_dir = demo_dir / "data"
    demo_figure_dir = demo_dir / "figures"
    demo_model_dir = demo_dir / "models"
    demo_results_dir = demo_dir / "results"

    for dir_path in [demo_dir, demo_data_dir, demo_figure_dir, demo_model_dir, demo_results_dir]:
        dir_path.mkdir(parents=True, exist_ok=True)

    channel_cols = [f'Channel_{i + 1}' for i in range(n_channels)]

    # ========================================================================
    # 推理模式 vs 训练模式分支
    # ========================================================================
    if inference_only:
        # ============ 推理模式: 跳过训练相关步骤 ============
        if verbose:
            print_banner("LOADING PRE-TRAINED MODEL", '─')
        
        # 验证模型路径
        if model_path is None:
            default_model_path = demo_model_dir / f'{model_type}_model.pth'
            if not default_model_path.exists():
                raise ValueError(f"No model found at {default_model_path}. Please specify --model-path or train a model first.")
            model_path = default_model_path
        else:
            model_path = Path(model_path)
            if not model_path.exists():
                raise ValueError(f"Model not found at {model_path}")
        
        if verbose:
            print(f"Loading model from: {model_path}")
        
        # 加载训练数据的scaler (假设已保存)
        scaler_path = demo_model_dir / 'scaler.pkl'
        if scaler_path.exists():
            import pickle
            with open(scaler_path, 'rb') as f:
                scaler = pickle.load(f)
            if verbose:
                print(f"Loaded scaler from: {scaler_path}")
        else:
            if verbose:
                print(f"⚠️  Warning: Scaler not found at {scaler_path}")
                print(f"   Generating training data to fit scaler...")
            
            # 生成训练数据只为了拟合scaler
            df_train_raw = generate_training_data(
                n_samples=n_train_samples,
                n_channels=n_channels,
                segment_len_mean=500,
                segment_len_jitter=80,
                gap_len_range=(100, 300),
                save_dir=None,  # 不保存
                verbose=False
            )
            
            preprocessor = TimeSeriesPreprocessor()
            df_train_channels = df_train_raw[['timestamp', 'satellite_id'] + channel_cols].copy()
            train_preprocess_result = preprocessor.preprocess_pipeline(
                df_train_channels,
                apply_smoothing=True,
                apply_resampling=False,
                split_gaps=True,
                insert_gap_markers=False
            )
            df_train_processed = train_preprocess_result['processed']
            
            from feature_engineer import FeatureEngineer
            engineer = FeatureEngineer(windows=[10, 30, 60])
            
            smoothed_channels = []
            for channel in channel_cols:
                if channel in df_train_processed.columns:
                    smoothed_col = f'{channel}_smooth_{SMOOTHING_WINDOWS[-1]}'
                    if smoothed_col in df_train_processed.columns:
                        smoothed_channels.append(smoothed_col)
            
            df_train_features, feature_cols = engineer.create_feature_matrix(
                df_train_processed,
                smoothed_channels,
                include_cross_features=False
            )
            
            train_data = df_train_features[feature_cols].values
            train_data = np.nan_to_num(train_data, nan=0.0, posinf=1e10, neginf=-1e10)
            
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            scaler.fit(train_data)

            import pickle
            # 保存scaler供下次使用
            with open(scaler_path, 'wb') as f:
                pickle.dump(scaler, f)
            if verbose:
                print(f"   ✓ Fitted and saved scaler to: {scaler_path}")
        
        # 加载模型
        device = 'cuda' if torch.cuda.is_available() and USE_GPU else 'cpu'
        
        # 需要知道feature数量来创建模型
        # 从scaler获取
        n_features = scaler.n_features_in_
        
        model = create_model(
            model_type,
            n_features,
            TCN_CONFIG if model_type == 'TCN' else LSTM_CONFIG
        )
        
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.to(device)
        model.eval()
        
        if verbose:
            print(f"✓ Model loaded successfully")
            print(f"   Device: {device}")
            print(f"   Features: {n_features}")
        
        # 为后续步骤准备必要对象
        preprocessor = TimeSeriesPreprocessor()
        from feature_engineer import FeatureEngineer
        engineer = FeatureEngineer(windows=[10, 30, 60])
        
        # feature_cols需要从某处获取,这里重新生成一个小样本来获取
        if verbose:
            print(f"\n   Determining feature columns...")
        
        # 快速生成小样本获取feature_cols
        temp_df = pd.DataFrame({
            'timestamp': pd.date_range('2023-01-01', periods=100, freq='16s'),
            'satellite_id': 'temp'
        })
        for channel in channel_cols:
            temp_df[channel] = np.random.randn(100)
        
        temp_result = preprocessor.preprocess_pipeline(
            temp_df[['timestamp', 'satellite_id'] + channel_cols],
            apply_smoothing=True,
            apply_resampling=False,
            split_gaps=False,
            insert_gap_markers=False
        )
        
        smoothed_channels = []
        for channel in channel_cols:
            smoothed_col = f'{channel}_smooth_{SMOOTHING_WINDOWS[-1]}'
            if smoothed_col in temp_result['processed'].columns:
                smoothed_channels.append(smoothed_col)
        
        _, feature_cols = engineer.create_feature_matrix(
            temp_result['processed'],
            smoothed_channels,
            include_cross_features=False
        )
        
        if verbose:
            print(f"   ✓ Feature columns determined: {len(feature_cols)} features")
        
        history = None  # 推理模式没有训练历史
        
    else:
        # ============ 训练模式: 完整流程 ============
        # STEP 1: 生成训练数据
        if verbose:
            print_banner("STEP 1: GENERATING TRAINING DATA (NORMAL)", '─')
        
        logger.info("STEP 1: GENERATING TRAINING DATA")
        
        df_train_raw = generate_training_data(
            n_samples=n_train_samples,
            n_channels=n_channels,
            segment_len_mean=500,
            segment_len_jitter=80,
            gap_len_range=(100, 300),
            save_dir=demo_data_dir,
            verbose=verbose
        )
        
        # STEP 3-6: 预处理和特征工程
        if verbose:
            print_banner("STEP 3: PREPROCESSING TRAINING DATA", '─')
        
        preprocessor = TimeSeriesPreprocessor()
        df_train_channels = df_train_raw[['timestamp', 'satellite_id'] + channel_cols].copy()
        
        train_preprocess_result = preprocessor.preprocess_pipeline(
            df_train_channels,
            apply_smoothing=True,
            apply_resampling=False,
            split_gaps=True,
            insert_gap_markers=False
        )
        
        df_train_processed = train_preprocess_result['processed']
        
        if verbose:
            print(f"\n✓ Training data preprocessing completed:")
            print(f"   Processed points: {len(df_train_processed):,}")
        
        # 特征工程
        if verbose:
            print_banner("STEP 4: FEATURE ENGINEERING - TRAINING DATA", '─')
        
        from feature_engineer import FeatureEngineer
        engineer = FeatureEngineer(windows=[10, 30, 60])
        
        smoothed_channels = []
        for channel in channel_cols:
            if channel in df_train_processed.columns:
                smoothed_col = f'{channel}_smooth_{SMOOTHING_WINDOWS[-1]}'
                if smoothed_col in df_train_processed.columns:
                    smoothed_channels.append(smoothed_col)
        
        df_train_features, feature_cols = engineer.create_feature_matrix(
            df_train_processed,
            smoothed_channels,
            include_cross_features=False
        )
        
        if verbose:
            print(f"\n✓ Training features: {df_train_features.shape}")
        
        # 数据准备
        train_data = df_train_features[feature_cols].values
        train_gap_mask = np.any(np.isnan(train_data), axis=1)
        train_data = np.nan_to_num(train_data, nan=0.0, posinf=1e10, neginf=-1e10)
        
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        train_data_normalized = scaler.fit_transform(train_data)
        
        # 保存scaler
        import pickle
        scaler_path = demo_model_dir / 'scaler.pkl'
        with open(scaler_path, 'wb') as f:
            pickle.dump(scaler, f)
        if verbose:
            print(f"   Saved scaler to: {scaler_path}")
        
        # STEP 5: 模型训练
        if verbose:
            print_banner("STEP 5: TRAINING MODEL", '─')
        
        device = 'cuda' if torch.cuda.is_available() and USE_GPU else 'cpu'
        
        model = create_model(
            model_type,
            train_data_normalized.shape[1],
            TCN_CONFIG if model_type == 'TCN' else LSTM_CONFIG
        )
        
        trainer = EnhancedModelTrainer(model, device, verbose=verbose)
        
        train_loader, val_loader = trainer.prepare_data(
            train_data_normalized,
            seq_length=seq_length,
            batch_size=batch_size,
            segment_boundaries=train_preprocess_result.get('segment_boundaries', None)
        )
        
        history = trainer.train(
            train_loader,
            val_loader,
            epochs=epochs,
            model_type=model_type,
            save_path=demo_model_dir / f'{model_type}_model.pth'
        )

    # ========================================================================
    # STEP 2: 生成多个测试数据集
    # ========================================================================
    if verbose:
        print_banner("STEP 2: GENERATING MULTIPLE TEST DATASETS", '─')

    logger.info("STEP 2: GENERATING MULTIPLE TEST DATASETS")

    # 定义所有测试场景
    test_scenarios = [
        {'name': 'normal', 'type': 'normal', 'desc': 'Pure Normal (Control)'},
        {'name': 'decline', 'type': 'decline', 'desc': 'Decline Anomaly'},
        {'name': 'spike', 'type': 'spike', 'desc': 'Spike Anomaly'},
        {'name': 'drift', 'type': 'drift', 'desc': 'Drift Anomaly'},
        {'name': 'mixed', 'type': 'mixed', 'desc': 'Mixed Anomaly'}
    ]

    test_datasets = {}

    for scenario in test_scenarios:
        if verbose:
            print(f"\n{'─' * 80}")
            print(f"Generating: {scenario['desc']}")
            print(f"{'─' * 80}")

        if scenario['type'] == 'normal':
            # 生成纯正常测试数据（作为对照组）
            df_test = generate_test_data(
                n_samples=n_test_samples,
                n_channels=n_channels,
                anomaly_start_pct=1.0,  # 异常在最后，实际不会出现
                anomaly_type='decline',
                segment_len_mean=500,
                segment_len_jitter=80,
                gap_len_range=(100, 300),
                save_dir=demo_data_dir,
                verbose=False
            )
            # 重命名文件
            old_path = demo_data_dir / 'test_decline_data.csv'
            new_path = demo_data_dir / 'test_normal_data.csv'
            if old_path.exists():
                old_path.rename(new_path)
        else:
            df_test = generate_test_data(
                n_samples=n_test_samples,
                n_channels=n_channels,
                anomaly_start_pct=test_anomaly_start_pct,
                anomaly_type=scenario['type'],
                segment_len_mean=500,
                segment_len_jitter=80,
                gap_len_range=(100, 300),
                save_dir=demo_data_dir,
                verbose=False
            )

        test_datasets[scenario['name']] = {
            'raw': df_test,
            'type': scenario['type'],
            'desc': scenario['desc']
        }

        if verbose:
            print(f"✓ {scenario['desc']}: {len(df_test):,} samples")

    if verbose:
        print(f"\n✓ Generated {len(test_scenarios)} test datasets")

    # ========================================================================
    # STEP 3-6: 预处理和特征工程（训练数据）
    # ========================================================================
    if verbose:
        print_banner("STEP 3: PREPROCESSING TRAINING DATA", '─')

    preprocessor = TimeSeriesPreprocessor()
    df_train_channels = df_train_raw[['timestamp', 'satellite_id'] + channel_cols].copy()

    train_preprocess_result = preprocessor.preprocess_pipeline(
        df_train_channels,
        apply_smoothing=True,
        apply_resampling=False,
        split_gaps=True,
        insert_gap_markers=False
    )

    df_train_processed = train_preprocess_result['processed']

    if verbose:
        print(f"\n✓ Training data preprocessing completed:")
        print(f"   Processed points: {len(df_train_processed):,}")

    # 特征工程
    if verbose:
        print_banner("STEP 4: FEATURE ENGINEERING - TRAINING DATA", '─')

    from feature_engineer import FeatureEngineer
    engineer = FeatureEngineer(windows=[10, 30, 60])

    smoothed_channels = []
    for channel in channel_cols:
        if channel in df_train_processed.columns:
            smoothed_col = f'{channel}_smooth_{SMOOTHING_WINDOWS[-1]}'
            if smoothed_col in df_train_processed.columns:
                smoothed_channels.append(smoothed_col)

    df_train_features, feature_cols = engineer.create_feature_matrix(
        df_train_processed,
        smoothed_channels,
        include_cross_features=False
    )

    if verbose:
        print(f"\n✓ Training features: {df_train_features.shape}")

    # 数据准备
    train_data = df_train_features[feature_cols].values
    train_gap_mask = np.any(np.isnan(train_data), axis=1)
    train_data = np.nan_to_num(train_data, nan=0.0, posinf=1e10, neginf=-1e10)

    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    train_data_normalized = scaler.fit_transform(train_data)

    # ========================================================================
    # STEP 5: 模型训练
    # ========================================================================
    if verbose:
        print_banner("STEP 5: TRAINING MODEL", '─')

    device = 'cuda' if torch.cuda.is_available() and USE_GPU else 'cpu'

    model = create_model(
        model_type,
        train_data_normalized.shape[1],
        TCN_CONFIG if model_type == 'TCN' else LSTM_CONFIG
    )

    trainer = EnhancedModelTrainer(model, device, verbose=verbose)

    train_loader, val_loader = trainer.prepare_data(
        train_data_normalized,
        seq_length=seq_length,
        batch_size=batch_size,
        segment_boundaries=train_preprocess_result.get('segment_boundaries', None)
    )

    history = trainer.train(
        train_loader,
        val_loader,
        epochs=epochs,
        model_type=model_type,
        save_path=demo_model_dir / f'{model_type}_model.pth'
    )

    # ========================================================================
    # STEP 6: 对每个测试集进行评估
    # ========================================================================
    if verbose:
        print_banner("STEP 6: EVALUATING ON MULTIPLE TEST SETS", '=')

    detector = AnomalyDetector(model, device, verbose=verbose)
    viz = Visualizer(demo_figure_dir)

    # 存储所有测试结果
    all_test_results = {}

    for scenario in test_scenarios:
        scenario_name = scenario['name']
        scenario_desc = scenario['desc']

        if verbose:
            print(f"\n{'=' * 80}")
            print(f"📊 EVALUATING: {scenario_desc}")
            print(f"{'=' * 80}")

        logger.info(f"Evaluating on {scenario_desc}")

        # 获取测试数据
        df_test_raw = test_datasets[scenario_name]['raw']

        # 预处理
        if verbose:
            print(f"\n   Preprocessing {scenario_name} test data...")

        df_test_channels = df_test_raw[['timestamp', 'satellite_id'] + channel_cols].copy()

        test_preprocess_result = preprocessor.preprocess_pipeline(
            df_test_channels,
            apply_smoothing=True,
            apply_resampling=False,
            split_gaps=True,
            insert_gap_markers=True
        )

        df_test_processed = test_preprocess_result['processed']

        # 特征工程
        smoothed_channels_test = []
        for channel in channel_cols:
            if channel in df_test_processed.columns:
                smoothed_col = f'{channel}_smooth_{SMOOTHING_WINDOWS[-1]}'
                if smoothed_col in df_test_processed.columns:
                    smoothed_channels_test.append(smoothed_col)

        df_test_features, _ = engineer.create_feature_matrix(
            df_test_processed,
            smoothed_channels_test,
            include_cross_features=False
        )

        # 数据准备
        test_data = df_test_features[feature_cols].values
        test_gap_mask = np.any(np.isnan(test_data), axis=1)
        test_data = np.nan_to_num(test_data, nan=0.0, posinf=1e10, neginf=-1e10)
        test_data_normalized = scaler.transform(test_data)

        # 创建valid mask
        test_valid_mask = np.ones(len(test_data_normalized), dtype=bool)
        test_valid_mask = test_valid_mask & (~test_gap_mask)

        if 'boundary_region' in df_test_features.columns:
            boundary_mask = df_test_features['boundary_region'].values
            test_valid_mask = test_valid_mask & (~boundary_mask)

        test_valid_indices = np.where(test_valid_mask)[0]
        test_data_for_detection = test_data_normalized[test_valid_mask]
        test_timestamps_for_detection = df_test_features['timestamp'].iloc[test_valid_indices]

        # 异常检测
        if verbose:
            print(f"\n   Running anomaly detection on {scenario_name}...")

        test_report = detector.compute_anomaly_report(
            test_data_for_detection,
            test_timestamps_for_detection,
            seq_length=seq_length,
            model_type=model_type,
            batch_size=batch_size
        )

        # 映射回完整测试数据
        full_test_anomalies = np.zeros(len(test_data_normalized), dtype=int)
        full_test_anomalies[test_valid_indices] = test_report['anomalies']
        full_test_anomalies[~test_valid_mask] = -1

        full_test_scores = np.zeros(len(test_data_normalized))
        full_test_scores[test_valid_indices] = test_report['smoothed_scores']
        full_test_scores[~test_valid_mask] = np.nan

        test_report['anomalies'] = full_test_anomalies
        test_report['smoothed_scores'] = full_test_scores
        test_report['raw_scores'] = full_test_scores.copy()

        # 保存结果
        all_test_results[scenario_name] = {
            'report': test_report,
            'features': df_test_features,
            'raw': df_test_raw,
            'desc': scenario_desc
        }

        # 生成可视化
        if verbose:
            print(f"\n   Creating visualizations for {scenario_name}...")

        # 1. 完整分析图
        test_signals_processed = {}
        for channel in channel_cols:
            smoothed_col = f'{channel}_smooth_{SMOOTHING_WINDOWS[-1]}'
            col_to_plot = smoothed_col if smoothed_col in df_test_features.columns else channel
            if col_to_plot in df_test_features.columns:
                test_signals_processed[channel] = df_test_features[col_to_plot].values

        if test_signals_processed:
            plot_complete_analysis(
                df_test_features['timestamp'],
                test_signals_processed,
                full_test_scores,
                test_report['threshold'],
                full_test_anomalies,
                demo_figure_dir / f"test_{scenario_name}_complete_analysis.png",
                verbose=False
            )

        # 2. 分数分布图
        valid_test_scores = full_test_scores[~np.isnan(full_test_scores)]
        viz.plot_score_distribution(
            valid_test_scores,
            test_report['threshold'],
            filename=f"test_{scenario_name}_score_distribution.png"
        )

        if verbose:
            print(f"\n✓ Completed evaluation on {scenario_desc}")
            print(f"   Detected anomalies: {np.sum(full_test_anomalies == 1):,}")
            print(f"   Anomaly rate: {np.sum(full_test_anomalies == 1) / np.sum(test_valid_mask) * 100:.2f}%")

    # ========================================================================
    # STEP 7: 生成对比报告
    # ========================================================================
    if verbose:
        print_banner("STEP 7: GENERATING COMPARISON REPORT", '=')

    # 创建对比表格
    comparison_data = []
    for scenario in test_scenarios:
        scenario_name = scenario['name']
        result = all_test_results[scenario_name]
        report = result['report']

        comparison_data.append({
            'Test Set': result['desc'],
            'Samples': report['statistics']['n_samples'],
            'Detected Anomalies': report['statistics']['n_anomalies'],
            'Anomaly Rate (%)': f"{report['statistics']['anomaly_rate']:.2f}",
            'Anomaly Segments': report['statistics']['n_segments'],
            'Threshold': f"{report['threshold']:.6f}",
            'Mean Score': f"{report['statistics']['mean_score']:.6f}",
            'Max Score': f"{report['statistics']['max_score']:.6f}"
        })

    comparison_df = pd.DataFrame(comparison_data)

    # 保存对比报告
    report_path = demo_results_dir / 'comparison_report.csv'
    comparison_df.to_csv(report_path, index=False)

    if verbose:
        print(f"\n📊 Comparison Report:")
        print(f"{'─' * 120}")
        print(comparison_df.to_string(index=False))
        print(f"{'─' * 120}")
        print(f"\n💾 Saved comparison report to: {report_path}")

    # 创建对比可视化
    create_comparison_visualizations(all_test_results, test_scenarios, demo_figure_dir, verbose)

    # ========================================================================
    # 完成
    # ========================================================================
    total_delta = datetime.now() - start_time

    if verbose:
        print_banner("✅ MULTI-TEST EVALUATION COMPLETED", '=')
        print(f"📊 Summary:")
        print(f"   Training samples: {len(df_train_raw):,}")
        print(f"   Test scenarios: {len(test_scenarios)}")
        print(f"   Model type: {model_type}")
        print(f"   Total time: {str(total_delta).split('.')[0]}")
        print(f"\n💾 Outputs:")
        print(f"   Data: {demo_data_dir}")
        print(f"   Models: {demo_model_dir}")
        print(f"   Figures: {demo_figure_dir}")
        print(f"   Results: {demo_results_dir}")
        print(f"\n📈 Test Sets Generated:")
        for scenario in test_scenarios:
            print(f"   • {scenario['desc']}")
        print("=" * 80 + "\n")

    return {
        'train_data': {
            'raw': df_train_raw,
            'processed': df_train_processed,
            'features': df_train_features
        },
        'test_results': all_test_results,
        'comparison': comparison_df,
        'model': model,
        'history': history
    }


def create_comparison_visualizations(all_test_results, test_scenarios, output_dir, verbose=True):
    """创建测试集对比可视化"""

    if verbose:
        print(f"\n📊 Creating comparison visualizations...")

    # 1. 异常检测率对比条形图
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    scenario_names = [s['desc'] for s in test_scenarios]
    anomaly_rates = [all_test_results[s['name']]['report']['statistics']['anomaly_rate']
                     for s in test_scenarios]
    n_anomalies = [all_test_results[s['name']]['report']['statistics']['n_anomalies']
                   for s in test_scenarios]
    n_segments = [all_test_results[s['name']]['report']['statistics']['n_segments']
                  for s in test_scenarios]
    max_scores = [all_test_results[s['name']]['report']['statistics']['max_score']
                  for s in test_scenarios]

    # 子图1: 异常率对比
    ax1 = axes[0, 0]
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6C757D']
    bars1 = ax1.bar(scenario_names, anomaly_rates, color=colors, alpha=0.7, edgecolor='black')
    ax1.set_ylabel('Anomaly Rate (%)', fontsize=12, fontweight='bold')
    ax1.set_title('Anomaly Detection Rate by Test Set', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=15, ha='right')

    # 添加数值标签
    for bar, rate in zip(bars1, anomaly_rates):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{rate:.1f}%', ha='center', va='bottom', fontsize=10)

    # 子图2: 检测到的异常数量
    ax2 = axes[0, 1]
    bars2 = ax2.bar(scenario_names, n_anomalies, color=colors, alpha=0.7, edgecolor='black')
    ax2.set_ylabel('Number of Anomalies', fontsize=12, fontweight='bold')
    ax2.set_title('Total Anomalies Detected', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=15, ha='right')

    for bar, n in zip(bars2, n_anomalies):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{n:,}', ha='center', va='bottom', fontsize=10)

    # 子图3: 异常段数量
    ax3 = axes[1, 0]
    bars3 = ax3.bar(scenario_names, n_segments, color=colors, alpha=0.7, edgecolor='black')
    ax3.set_ylabel('Number of Segments', fontsize=12, fontweight='bold')
    ax3.set_title('Anomaly Segments Detected', fontsize=14, fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='y')
    plt.setp(ax3.xaxis.get_majorticklabels(), rotation=15, ha='right')

    for bar, n in zip(bars3, n_segments):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{n}', ha='center', va='bottom', fontsize=10)

    # 子图4: 最大异常分数
    ax4 = axes[1, 1]
    bars4 = ax4.bar(scenario_names, max_scores, color=colors, alpha=0.7, edgecolor='black')
    ax4.set_ylabel('Max Anomaly Score', fontsize=12, fontweight='bold')
    ax4.set_title('Maximum Anomaly Score', fontsize=14, fontweight='bold')
    ax4.grid(True, alpha=0.3, axis='y')
    plt.setp(ax4.xaxis.get_majorticklabels(), rotation=15, ha='right')

    for bar, score in zip(bars4, max_scores):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{score:.3f}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    save_path = output_dir / 'comparison_statistics.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    if verbose:
        print(f"   ✓ Saved: comparison_statistics.png")

    # 2. 分数分布对比图
    fig, axes = plt.subplots(len(test_scenarios), 1, figsize=(14, 4 * len(test_scenarios)))
    if len(test_scenarios) == 1:
        axes = [axes]

    for idx, scenario in enumerate(test_scenarios):
        ax = axes[idx]
        result = all_test_results[scenario['name']]
        scores = result['report']['smoothed_scores']
        valid_scores = scores[~np.isnan(scores)]
        threshold = result['report']['threshold']

        ax.hist(valid_scores, bins=50, color=colors[idx], alpha=0.7, edgecolor='black')
        ax.axvline(x=threshold, color='red', linestyle='--', linewidth=2,
                   label=f'Threshold ({threshold:.4f})')
        ax.set_xlabel('Anomaly Score', fontsize=11)
        ax.set_ylabel('Frequency', fontsize=11)
        ax.set_title(f'{result["desc"]} - Score Distribution', fontsize=12, fontweight='bold')
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    save_path = output_dir / 'comparison_score_distributions.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    if verbose:
        print(f"   ✓ Saved: comparison_score_distributions.png")

    logger.info("Created comparison visualizations")


# 修改 main() 函数以支持多测试集模式
def main():
    """Main function with command-line argument support"""
    parser = argparse.ArgumentParser(
        description='Anomaly Detection Demo with Multiple Test Sets',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with multiple test sets (default)
  python demo.py --multi-test

  # Custom configuration
  python demo.py --multi-test --train-samples 10000 --test-samples 5000

  # More training epochs
  python demo.py --multi-test --epochs 50
        """
    )

    # Mode selection
    parser.add_argument('--multi-test', action='store_true',
                        help='Run with multiple test sets (normal + 4 anomaly types)')
    parser.add_argument('--inference-only', action='store_true',
                        help='Only run inference on test sets, skip training')
    parser.add_argument('--model-path', type=str, default=None,
                        help='Path to trained model for inference-only mode')
    # Data generation
    parser.add_argument('--train-samples', type=int, default=8000,
                        help='Number of training samples')
    parser.add_argument('--test-samples', type=int, default=3000,
                        help='Number of test samples per test set')
    parser.add_argument('--channels', type=int, default=3,
                        help='Number of channels')

    # Test configuration
    parser.add_argument('--test-anomaly-start', type=float, default=0.3,
                        help='Anomaly start position in test data (0.0-1.0)')

    # Training configuration
    parser.add_argument('--epochs', type=int, default=20,
                        help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=64,
                        help='Batch size')
    parser.add_argument('--seq-length', type=int, default=100,
                        help='Sequence length')
    parser.add_argument('--model', type=str, default='LSTM',
                        choices=['TCN', 'LSTM', 'GRU'],
                        help='Model type')

    # Other
    parser.add_argument('--quiet', action='store_true',
                        help='Suppress verbose output')

    args = parser.parse_args()

    try:
        if args.multi_test:
            result = run_demo_multi_test(
                n_train_samples=args.train_samples,
                n_test_samples=args.test_samples,
                n_channels=args.channels,
                test_anomaly_start_pct=args.test_anomaly_start,
                epochs=args.epochs,
                batch_size=args.batch_size,
                seq_length=args.seq_length,
                model_type=args.model,
                verbose=not args.quiet,
                inference_only=args.inference_only,  # 新增
                model_path=args.model_path  # 新增
            )
        else:
            # 保留原来的单测试集模式
            result = run_demo(
                n_train_samples=args.train_samples,
                n_test_samples=args.test_samples,
                n_channels=args.channels,
                test_anomaly_start_pct=args.test_anomaly_start,
                test_anomaly_type='decline',
                epochs=args.epochs,
                batch_size=args.batch_size,
                seq_length=args.seq_length,
                model_type=args.model,
                verbose=not args.quiet
            )

        if not args.quiet:
            print("✅ Demo completed successfully!")

        return 0

    except Exception as e:
        logger.error(f"Demo failed: {str(e)}", exc_info=True)
        print(f"\n❌ Demo failed: {str(e)}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
