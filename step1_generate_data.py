"""
Data Generation Script
Generate synthetic training and test datasets with visualization
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path
from typing import Optional, Tuple
import argparse
import logging
from datetime import datetime
from scipy.ndimage import uniform_filter1d

# Setup logging
logging.basicConfig(
	level=logging.INFO,
	format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 在文件开头定义统一的配色方案
COLOR_SCHEME = {
	'train_raw': '#2E86AB',  # 训练数据原始 - 蓝色
	'train_smooth': '#F18F01',  # 训练数据平滑 - 橙色
	'test_raw': '#95a5a6',  # 测试数据原始 - 灰色
	'test_smooth': '#A23B72',  # 测试数据平滑 - 紫色
	'normal': '#27ae60',  # 正常测试 - 绿色
	'anomaly': '#e74c3c',  # 异常 - 红色
	'scatter': '#34495e',  # 散点 - 深灰
	'grid': (0.9, 0.9, 0.9),  # 网格 - 浅灰
}

def _warmstart_twosided_mean(seg: np.ndarray, window: int) -> np.ndarray:
    """
    两侧取样的暖启动（仅用于开头阶段）+ 其后回退为 trailing 均值：
      - 若 j+1 < window：窗口 = seg[0 : min(n, j+1 + (window - (j+1)))]
      - 否则（历史已够 window）：窗口 = seg[j-window+1 : j+1]
    """
    n = len(seg)
    if n == 0:
        return seg.astype(float)
    out = np.empty(n, dtype=float)

    for j in range(n):
        if j + 1 < window:
            need = window - (j + 1)
            start = 0
            end = min(n, j + 1 + need)  # 适度向前看，但不跨 segment
        else:
            start = j - (window - 1)
            end = j + 1                  # 纯 trailing
        out[j] = float(np.mean(seg[start:end]))
    return out


def _variable_window_trailing_mean(seg: np.ndarray, window: int) -> np.ndarray:
    """
    对单个 segment 做可变窗口（向后看）的均值平滑：
    y[j] = mean(seg[max(0, j-window+1) : j+1])
    """
    n = len(seg)
    if n == 0:
        return seg
    out = np.empty(n, dtype=float)
    csum = np.cumsum(seg, dtype=float)
    for j in range(n):
        w = min(window, j + 1)
        total = csum[j] - (csum[j - w] if j - w >= 0 else 0.0)
        out[j] = total / w
    return out

def visualize_data_comparison(train_df: pd.DataFrame,
							  test_dfs: dict,
							  channel_cols: list,
							  smoothing_window: int = 20,
							  smoothing_method: str = 'moving_average',
							  save_dir: Optional[Path] = None,
							  verbose: bool = True):
	"""
	Visualize training and test data with line plots and scatter plots

	Args:
		train_df: Training data DataFrame
		test_dfs: Dictionary of {test_name: test_df}
		channel_cols: List of channel column names
		smoothing_window: Window size for smoothing
		smoothing_method: Smoothing method to use
		save_dir: Directory to save figures
		verbose: Verbose output
	"""
	if verbose:
		print_banner("CREATING VISUALIZATIONS", '─')
		print(f"   Smoothing window: {smoothing_window}")
		print(f"   Smoothing method: {smoothing_method}")
		print(f"   Number of channels: {len(channel_cols)}")
		print(f"   Number of test sets: {len(test_dfs)}")

	if save_dir:
		save_dir = Path(save_dir)
		save_dir.mkdir(parents=True, exist_ok=True)

	# For each channel, create comprehensive visualizations
	for channel in channel_cols:
		if channel not in train_df.columns:
			continue

		if verbose:
			print(f"\n   Creating visualizations for {channel}...")

		# ===== 1. Line Plot Comparison =====
		n_test_sets = len(test_dfs)
		n_rows = 1 + n_test_sets
		fig, axes = plt.subplots(n_rows, 1, figsize=(18, 4 * n_rows), sharex=False)
		if n_rows == 1:
			axes = [axes]

		# Row 0: Training data - Raw + Smoothed
		ax = axes[0]
		train_signal = train_df[channel].values
		train_signal_smooth = smooth_signal(
			train_signal,
			window=smoothing_window,
			method=smoothing_method,
			timestamps=train_df['timestamp'],
			respect_segments=True,
			edge_policy='warmstart_twosided'  # <—— 新增
		)

		ax.plot(train_df['timestamp'], train_signal,
				color=COLOR_SCHEME['train_raw'], alpha=0.6, linewidth=0.8,
				label='Raw Signal')
		ax.plot(train_df['timestamp'], train_signal_smooth,
				color=COLOR_SCHEME['train_smooth'], alpha=0.9, linewidth=1.2,
				label=f'Smoothed ({smoothing_method}, w={smoothing_window})')

		ax.set_ylabel(f'{channel}\n(Training)', fontsize=10, fontweight='bold')
		ax.set_title(f'{channel} - Training Data (Normal Baseline)',
					 fontsize=12, fontweight='bold')
		ax.legend(loc='upper right', fontsize=9)
		ax.grid(True, alpha=0.3, color=COLOR_SCHEME['grid'])
		ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
		plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

		# Rows 1+: Test data sets
		for idx, (test_name, test_df) in enumerate(test_dfs.items()):
			ax = axes[1 + idx]
			if channel not in test_df.columns:
				ax.text(0.5, 0.5, f'Channel {channel} not found in {test_name}',
						ha='center', va='center', transform=ax.transAxes)
				ax.set_ylabel(f'{test_name}', fontsize=10, fontweight='bold')
				continue

			test_signal = test_df[channel].values
			test_signal_smooth = smooth_signal(
				test_signal,
				window=smoothing_window,
				method=smoothing_method,
				timestamps=test_df['timestamp'],
				respect_segments=True,
				edge_policy='warmstart_twosided'  # <—— 新增
			)

			# Use different color for normal test set
			if test_name == 'normal':
				smooth_color = COLOR_SCHEME['normal']
			else:
				smooth_color = COLOR_SCHEME['test_smooth']

			ax.plot(test_df['timestamp'], test_signal,
					color=COLOR_SCHEME['test_raw'], alpha=0.4, linewidth=0.6,
					label='Raw Signal')
			ax.plot(test_df['timestamp'], test_signal_smooth,
					color=smooth_color, alpha=0.8, linewidth=1.2,
					label=f'Smoothed ({smoothing_method})')

			ax.set_ylabel(f'{channel}\n({test_name})', fontsize=10, fontweight='bold')
			ax.set_title(f'{channel} - Test Data: {test_name.replace("_", " ").title()}',
						 fontsize=12, fontweight='bold')
			ax.legend(loc='upper right', fontsize=9)
			ax.grid(True, alpha=0.3, color=COLOR_SCHEME['grid'])
			ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
			plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

		axes[-1].set_xlabel('Time', fontsize=11, fontweight='bold')
		fig.suptitle(f'Line Plot: {channel} (Training + Test Sets)',
					 fontsize=14, fontweight='bold', y=0.995)
		plt.tight_layout()

		if save_dir:
			save_path = save_dir / f'lineplot_{channel}.png'
			plt.savefig(save_path, dpi=150, bbox_inches='tight')
			if verbose:
				print(f"      ✓ Saved line plot: {save_path.name}")
			plt.close()
		else:
			plt.show()

		# ===== 2. Scatter Plot Comparison =====
		fig, axes = plt.subplots(n_rows, 1, figsize=(18, 4 * n_rows), sharex=False)
		if n_rows == 1:
			axes = [axes]

		# Row 0: Training data scatter
		ax = axes[0]
		ax.scatter(train_df['timestamp'], train_signal,
				   c=COLOR_SCHEME['train_raw'], s=5, alpha=0.5,
				   label='Training Data Points')
		ax.plot(train_df['timestamp'], train_signal_smooth,
				color=COLOR_SCHEME['train_smooth'], alpha=0.9, linewidth=1.5,
				label=f'Smoothed Trend', zorder=10)

		ax.set_ylabel(f'{channel}\n(Training)', fontsize=10, fontweight='bold')
		ax.set_title(f'{channel} - Training Data Scatter Plot',
					 fontsize=12, fontweight='bold')
		ax.legend(loc='upper right', fontsize=9)
		ax.grid(True, alpha=0.3, color=COLOR_SCHEME['grid'])
		ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
		plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

		# Rows 1+: Test data scatter
		for idx, (test_name, test_df) in enumerate(test_dfs.items()):
			ax = axes[1 + idx]
			if channel not in test_df.columns:
				continue

			test_signal = test_df[channel].values
			test_signal_smooth = smooth_signal(
				test_signal,
				window=smoothing_window,
				method=smoothing_method,
				timestamps=test_df['timestamp'],
				respect_segments=True,
				edge_policy='warmstart_twosided'  # <—— 新增
			)

			if test_name == 'normal':
				scatter_color = COLOR_SCHEME['normal']
				smooth_color = COLOR_SCHEME['normal']
			else:
				scatter_color = COLOR_SCHEME['scatter']
				smooth_color = COLOR_SCHEME['test_smooth']

			ax.scatter(test_df['timestamp'], test_signal,
					   c=scatter_color, s=5, alpha=0.4,
					   label='Test Data Points')
			ax.plot(test_df['timestamp'], test_signal_smooth,
					color=smooth_color, alpha=0.9, linewidth=1.5,
					label='Smoothed Trend', zorder=10)

			ax.set_ylabel(f'{channel}\n({test_name})', fontsize=10, fontweight='bold')
			ax.set_title(f'{channel} - Test Data Scatter: {test_name.replace("_", " ").title()}',
						 fontsize=12, fontweight='bold')
			ax.legend(loc='upper right', fontsize=9)
			ax.grid(True, alpha=0.3, color=COLOR_SCHEME['grid'])
			ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
			plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

		axes[-1].set_xlabel('Time', fontsize=11, fontweight='bold')
		fig.suptitle(f'Scatter Plot: {channel} (Training + Test Sets)',
					 fontsize=14, fontweight='bold', y=0.995)
		plt.tight_layout()

		if save_dir:
			save_path = save_dir / f'scatterplot_{channel}.png'
			plt.savefig(save_path, dpi=150, bbox_inches='tight')
			if verbose:
				print(f"      ✓ Saved scatter plot: {save_path.name}")
			plt.close()
		else:
			plt.show()

		# ===== 3. Combined Line + Scatter Plot (Optional, detailed view) =====
		create_combined_plot(train_df, test_dfs, channel, train_signal,
							 train_signal_smooth, smoothing_window, smoothing_method,
							 save_dir, verbose)

	# Create statistics comparison
	create_statistics_comparison(train_df, test_dfs, channel_cols, save_dir, verbose)


def create_combined_plot(train_df, test_dfs, channel, train_signal,
						 train_signal_smooth, smoothing_window, smoothing_method,
						 save_dir, verbose):
	"""Create a combined line+scatter plot for detailed view"""

	n_test_sets = len(test_dfs)
	fig, axes = plt.subplots(1 + n_test_sets, 1, figsize=(20, 5 * (1 + n_test_sets)))
	if 1 + n_test_sets == 1:
		axes = [axes]

	# Training
	ax = axes[0]
	ax.scatter(train_df['timestamp'], train_signal,
			   c=COLOR_SCHEME['train_raw'], s=8, alpha=0.3,
			   label='Data Points', zorder=1)
	ax.plot(train_df['timestamp'], train_signal,
			color=COLOR_SCHEME['train_raw'], alpha=0.3, linewidth=0.5, zorder=2)
	ax.plot(train_df['timestamp'], train_signal_smooth,
			color=COLOR_SCHEME['train_smooth'], alpha=1.0, linewidth=2,
			label=f'Smoothed Trend ({smoothing_method})', zorder=3)

	ax.set_ylabel(f'{channel}\n(Training)', fontsize=11, fontweight='bold')
	ax.set_title(f'{channel} - Training Data: Raw Points + Smoothed Trend',
				 fontsize=13, fontweight='bold')
	ax.legend(loc='upper right', fontsize=10)
	ax.grid(True, alpha=0.3, color=COLOR_SCHEME['grid'])

	# Test sets
	for idx, (test_name, test_df) in enumerate(test_dfs.items()):
		ax = axes[1 + idx]
		if channel not in test_df.columns:
			continue

		test_signal = test_df[channel].values
		test_signal_smooth = smooth_signal(
			test_signal,
			window=smoothing_window,
			method=smoothing_method,
			timestamps=test_df['timestamp'],
			respect_segments=True,
			edge_policy='warmstart_twosided'  # <—— 新增
		)

		if test_name == 'normal':
			scatter_color = COLOR_SCHEME['normal']
			line_color = COLOR_SCHEME['normal']
		else:
			scatter_color = COLOR_SCHEME['scatter']
			line_color = COLOR_SCHEME['test_smooth']

		ax.scatter(test_df['timestamp'], test_signal,
				   c=scatter_color, s=8, alpha=0.3, label='Data Points', zorder=1)
		ax.plot(test_df['timestamp'], test_signal,
				color=COLOR_SCHEME['test_raw'], alpha=0.3, linewidth=0.5, zorder=2)
		ax.plot(test_df['timestamp'], test_signal_smooth,
				color=line_color, alpha=1.0, linewidth=2,
				label='Smoothed Trend', zorder=3)

		ax.set_ylabel(f'{channel}\n({test_name})', fontsize=11, fontweight='bold')
		ax.set_title(f'{channel} - Test ({test_name}): Raw Points + Smoothed Trend',
					 fontsize=13, fontweight='bold')
		ax.legend(loc='upper right', fontsize=10)
		ax.grid(True, alpha=0.3, color=COLOR_SCHEME['grid'])

	for ax in axes:
		ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
		plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

	axes[-1].set_xlabel('Time', fontsize=12, fontweight='bold')
	fig.suptitle(f'Detailed View: {channel} (Points + Lines + Smoothed Trend)',
				 fontsize=14, fontweight='bold', y=0.995)
	plt.tight_layout()

	if save_dir:
		save_path = save_dir / f'combined_{channel}.png'
		plt.savefig(save_path, dpi=150, bbox_inches='tight')
		if verbose:
			print(f"      ✓ Saved combined plot: {save_path.name}")
		plt.close()


def print_banner(text: str, char: str = '='):
	"""Print a banner"""
	print(f"\n{char * 80}")
	print(f"  {text}")
	print(f"{char * 80}\n")


def smooth_signal_with_segments(signal: np.ndarray,
                                timestamps: pd.Series,
                                window: int = 20,
                                method: str = 'moving_average',
                                max_gap_seconds: int = 100,
                                edge_policy: str = 'nearest'  # 新增
                                ) -> np.ndarray:
	"""
	Apply smoothing without crossing segment boundaries

	Args:
		signal: Input signal array
		timestamps: Timestamp series
		window: Smoothing window size
		method: Smoothing method
		max_gap_seconds: Maximum allowed gap to detect segments

	Returns:
		Smoothed signal (respecting segment boundaries)
	"""
	if len(signal) < window:
		return signal

	# Detect segment boundaries based on time gaps
	time_diffs = timestamps.diff().dt.total_seconds()
	segment_boundaries = np.where(time_diffs > max_gap_seconds)[0].tolist()

	# Add start and end
	boundaries = [0] + segment_boundaries + [len(signal)]

	# Smooth each segment independently
	smoothed = np.zeros_like(signal)

	for i in range(len(boundaries) - 1):
		start_idx = boundaries[i]
		end_idx = boundaries[i + 1]

		segment = signal[start_idx:end_idx]

		for i in range(len(boundaries) - 1):
			start_idx = boundaries[i]
			end_idx = boundaries[i + 1]
			segment = signal[start_idx:end_idx]

			if len(segment) >= 1:  # 注意：这里允许 len(segment) < window 也可平滑（variable_window）
				if method == 'moving_average':
					if edge_policy == 'warmstart_twosided':
						smoothed[start_idx:end_idx] = _warmstart_twosided_mean(segment, window)
					else:
						# 保持原先的最近值填充行为
						smoothed[start_idx:end_idx] = uniform_filter1d(segment, size=window, mode='nearest')
				elif method == 'savgol':
					from scipy.signal import savgol_filter
					win = min(window, len(segment))
					if win % 2 == 0:
						win -= 1
					if win >= 3:
						poly_order = min(3, win - 1)
						smoothed[start_idx:end_idx] = savgol_filter(segment, win, poly_order, mode='nearest')
					else:
						smoothed[start_idx:end_idx] = segment
				elif method == 'gaussian':
					from scipy.ndimage import gaussian_filter1d
					sigma = window / 6
					smoothed[start_idx:end_idx] = gaussian_filter1d(segment, sigma, mode='nearest')
				elif method == 'exponential':
					alpha = 2 / (window + 1)
					smoothed_seg = np.zeros(len(segment))
					smoothed_seg[0] = segment[0]
					for j in range(1, len(segment)):
						smoothed_seg[j] = alpha * segment[j] + (1 - alpha) * smoothed_seg[j - 1]
					smoothed[start_idx:end_idx] = smoothed_seg
				elif method == 'median':
					from scipy.ndimage import median_filter
					# median 本身没有 variable_window 语义，这里保持原行为
					k = min(window, len(segment))
					if k < 1:
						smoothed[start_idx:end_idx] = segment
					else:
						smoothed[start_idx:end_idx] = median_filter(segment, size=k, mode='nearest')
				else:
					smoothed[start_idx:end_idx] = segment
			else:
				smoothed[start_idx:end_idx] = segment

		return smoothed


def smooth_signal(signal: np.ndarray,
                  window: int = 20,
                  method: str = 'moving_average',
                  timestamps: Optional[pd.Series] = None,
                  respect_segments: bool = True,
                  edge_policy: str = 'nearest'  # 新增
                  ) -> np.ndarray:
	"""
	    edge_policy:
	      - 'nearest' (默认): 保持现有行为（最近值填充/中心窗口等）
	      - 'variable_window': 本需求——在每个 segment 内用可变窗口的向后看均值
	    """
	if len(signal) < 1:
		return signal

	if respect_segments and timestamps is not None:
		return smooth_signal_with_segments(signal, timestamps, window, method, edge_policy=edge_policy)

	# 非分段情形：
	if method == 'moving_average':
		if edge_policy == 'warmstart_twosided':
			return _warmstart_twosided_mean(signal, window)
		else:
			return uniform_filter1d(signal, size=window, mode='nearest')

	elif method == 'savgol':
		from scipy.signal import savgol_filter
		win = min(window, len(signal))
		if win % 2 == 0:
			win -= 1
		if win >= 3:
			poly_order = min(3, win - 1)
			return savgol_filter(signal, win, poly_order, mode='nearest')
		else:
			return signal

	elif method == 'gaussian':
		from scipy.ndimage import gaussian_filter1d
		sigma = window / 6
		return gaussian_filter1d(signal, sigma, mode='nearest')

	elif method == 'exponential':
		alpha = 2 / (window + 1)
		smoothed = np.zeros(len(signal))
		smoothed[0] = signal[0]
		for i in range(1, len(signal)):
			smoothed[i] = alpha * signal[i] + (1 - alpha) * smoothed[i - 1]
		return smoothed

	elif method == 'median':
		from scipy.ndimage import median_filter
		k = min(window, len(signal))
		if k < 1:
			return signal
		return median_filter(signal, size=k, mode='nearest')

	elif method == 'lowess':
		try:
			from statsmodels.nonparametric.smoothers_lowess import lowess
			frac = min(window / len(signal), 0.3)
			smoothed = lowess(signal, np.arange(len(signal)), frac=frac)
			return smoothed[:, 1]
		except ImportError:
			logger.warning("statsmodels not available, falling back to moving average")
			return uniform_filter1d(signal, size=window, mode='nearest')

	else:
		logger.warning(f"Unknown smoothing method: {method}, using moving average")
		return uniform_filter1d(signal, size=window, mode='nearest')


def generate_training_data(n_samples: int = 8000,
						   n_channels: int = 3,
						   segment_len_mean: int = 500,
						   segment_len_jitter: int = 80,
						   gap_len_range: Tuple[int, int] = (100, 300),
						   save_dir: Optional[Path] = None,
						   smoothing_window: int = 20,
						   smoothing_method: str = 'moving_average',
						   save_smoothed: bool = True,
						   verbose: bool = True) -> pd.DataFrame:
	"""
	Generate pure normal training data

	New Args:
		smoothing_window: Window size for smoothing
		smoothing_method: Smoothing method to use
		save_smoothed: Whether to save smoothed version
	"""
	if verbose:
		print_banner("GENERATING TRAINING DATA (NORMAL ONLY)", '─')
		print(f"Configuration:")
		print(f"   Samples:           {n_samples:,}")
		print(f"   Channels:          {n_channels}")
		print(f"   Smoothing:         {smoothing_method} (window={smoothing_window})")
		print(f"   Type:              NORMAL DATA ONLY (no anomalies)")

	logger.info(f"Generating {n_samples} samples of NORMAL training data...")

	# Generate timestamps
	timestamps = pd.date_range(start='2023-01-01', periods=n_samples, freq='16s')

	# Initialize dataframe
	df = pd.DataFrame({
		'timestamp': timestamps,
		'satellite_id': 'train',
		'channel_id': 0,
		'delay_flag': False,
		'parse_status': 0
	})

	# Generate normal signals
	t = np.linspace(0, 100, n_samples)

	for i in range(n_channels):
		if verbose and i == 0:
			print(f"\n   Generating channels...")

		# Normal pattern: slow drift + noise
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

	# Introduce data gaps (segment-wise)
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

	# Save raw training data
	if save_dir:
		save_dir = Path(save_dir)
		save_dir.mkdir(parents=True, exist_ok=True)
		csv_path = save_dir / 'train_normal_data.csv'
		df.to_csv(csv_path, index=False)
		if verbose:
			print(f"\n   💾 Saved raw training data to: {csv_path}")
		logger.info(f"Saved training data to {csv_path}")

		# Save smoothed version
		if save_smoothed:
			if verbose:
				print(f"\n   Smoothing data for training...")

			df_smoothed = df.copy()
			channel_cols = [col for col in df.columns if col.startswith('Channel_')]

			for channel in channel_cols:
				signal = df[channel].values
				signal_smoothed = smooth_signal(
					signal,
					window=smoothing_window,
					method=smoothing_method,
					timestamps=df['timestamp'],
					respect_segments=True,
					edge_policy='warmstart_twosided'
				)
				df_smoothed[f'{channel}_smoothed'] = signal_smoothed

				if verbose:
					print(f"      ✓ Smoothed {channel}")

			# Save smoothed data
			smoothed_path = save_dir / 'train_normal_data_smoothed.csv'
			df_smoothed.to_csv(smoothed_path, index=False)
			if verbose:
				print(f"   💾 Saved smoothed training data to: {smoothed_path}")
			logger.info(f"Saved smoothed training data to {smoothed_path}")

	if verbose:
		print(f"\n   ✓ Final training dataset: {len(df):,} samples")
		print(f"   ✓ Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

	return df


def generate_test_data(n_samples: int = 3000,
					   n_channels: int = 3,
					   anomaly_start_pct: float = 0.3,
					   anomaly_type: str = 'decline',
					   segment_len_mean: int = 500,
					   segment_len_jitter: int = 80,
					   gap_len_range: Tuple[int, int] = (100, 300),
					   save_dir: Optional[Path] = None,
					   smoothing_window: int = 20,
					   smoothing_method: str = 'moving_average',
					   save_smoothed: bool = True,
					   verbose: bool = True) -> pd.DataFrame:
	"""
	Generate test data with anomalies

	New Args:
		smoothing_window: Window size for smoothing
		smoothing_method: Smoothing method to use
		save_smoothed: Whether to save smoothed version
	"""
	anomaly_start = int(n_samples * anomaly_start_pct)

	if verbose:
		print_banner(f"GENERATING TEST DATA ({anomaly_type.upper()})", '─')
		print(f"Configuration:")
		print(f"   Samples:           {n_samples:,}")
		print(f"   Channels:          {n_channels}")
		print(f"   Anomaly start:     {anomaly_start:,} ({anomaly_start_pct:.0%})")
		print(f"   Anomaly type:      {anomaly_type}")
		print(f"   Smoothing:         {smoothing_method} (window={smoothing_window})")

	logger.info(f"Generating {n_samples} samples of test data with {anomaly_type} anomalies...")

	# Generate timestamps (continue from training data)
	train_end_time = pd.Timestamp('2023-01-01') + pd.Timedelta(seconds=8000 * 16)
	timestamps = pd.date_range(start=train_end_time, periods=n_samples, freq='16s')

	# Initialize dataframe
	df = pd.DataFrame({
		'timestamp': timestamps,
		'satellite_id': 'test',
		'channel_id': 0,
		'delay_flag': False,
		'parse_status': 0
	})

	# Generate signals
	t = np.linspace(0, 100, n_samples)

	for i in range(n_channels):
		if verbose and i == 0:
			print(f"\n   Generating channels...")

		# Normal pattern
		trend = -0.001 * t
		seasonal = 0.0000005 * np.sin(2 * np.pi * t / 1000)
		short_term = 0.0000002 * np.sin(2 * np.pi * t / 100)
		noise = np.random.randn(n_samples) * 0.05

		signal = 2.0 + trend + seasonal + short_term + noise

		# Add anomaly based on type
		if anomaly_type != 'normal' and anomaly_start < n_samples:
			anomaly_section = t[anomaly_start:] - t[anomaly_start]

			if anomaly_type == 'decline':
				anomaly_trend = -0.02 * anomaly_section
				signal[anomaly_start:] += anomaly_trend

			elif anomaly_type == 'spike':
				spike_period = 300
				for j in range(anomaly_start, n_samples, spike_period):
					spike_width = 50
					signal[j:min(j + spike_width, n_samples)] += 0.3

			elif anomaly_type == 'drift':
				signal[anomaly_start:] += 0.2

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
		print(f"\n   ✓ Generated {len(df):,} samples")

	# Introduce data gaps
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

	# Save raw test data
	if save_dir:
		save_dir = Path(save_dir)
		save_dir.mkdir(parents=True, exist_ok=True)
		csv_path = save_dir / f'test_{anomaly_type}_data.csv'
		df.to_csv(csv_path, index=False)
		if verbose:
			print(f"\n   💾 Saved raw test data to: {csv_path}")
		logger.info(f"Saved test data to {csv_path}")

		# Save smoothed version
		if save_smoothed:
			if verbose:
				print(f"\n   Smoothing data for testing...")

			df_smoothed = df.copy()
			channel_cols = [col for col in df.columns if col.startswith('Channel_')]

			for channel in channel_cols:
				signal = df[channel].values
				signal_smoothed = smooth_signal(
					signal,
					window=smoothing_window,
					method=smoothing_method,
					timestamps=df['timestamp'],
					respect_segments=True,
					edge_policy='warmstart_twosided'
				)
				df_smoothed[f'{channel}_smoothed'] = signal_smoothed

				if verbose:
					print(f"      ✓ Smoothed {channel}")

			# Save smoothed data
			smoothed_path = save_dir / f'test_{anomaly_type}_data_smoothed.csv'
			df_smoothed.to_csv(smoothed_path, index=False)
			if verbose:
				print(f"   💾 Saved smoothed test data to: {smoothed_path}")
			logger.info(f"Saved smoothed test data to {smoothed_path}")

	if verbose:
		print(f"\n   ✓ Final test dataset: {len(df):,} samples")
		print(f"   ✓ Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
		if anomaly_type != 'normal':
			print(f"   ✓ Anomaly injected at sample {anomaly_start:,}")

	return df

def create_statistics_comparison(train_df: pd.DataFrame,
								 test_dfs: dict,
								 channel_cols: list,
								 save_dir: Optional[Path] = None,
								 verbose: bool = True):
	"""Create a summary statistics comparison figure with consistent colors"""

	if verbose:
		print(f"\n   Creating statistics comparison...")

	n_channels = len(channel_cols)
	n_datasets = 1 + len(test_dfs)

	fig, axes = plt.subplots(n_channels, 1, figsize=(16, 5 * n_channels))
	if n_channels == 1:
		axes = [axes]

	dataset_names = ['Training (Normal)'] + [name.replace('_', ' ').title() for name in test_dfs.keys()]

	# Use consistent colors
	colors = [COLOR_SCHEME['train_smooth']]  # Training
	for name in test_dfs.keys():
		if name == 'normal':
			colors.append(COLOR_SCHEME['normal'])
		else:
			colors.append(COLOR_SCHEME['test_smooth'])

	for idx, channel in enumerate(channel_cols):
		ax = axes[idx]

		means = []
		stds = []

		# Training data
		if channel in train_df.columns:
			signal = train_df[channel].values
			means.append(np.nanmean(signal))
			stds.append(np.nanstd(signal))
		else:
			means.append(0)
			stds.append(0)

		# Test data
		for test_name, test_df in test_dfs.items():
			if channel in test_df.columns:
				signal = test_df[channel].values
				means.append(np.nanmean(signal))
				stds.append(np.nanstd(signal))
			else:
				means.append(0)
				stds.append(0)

		x = np.arange(len(dataset_names))
		width = 0.6

		bars = ax.bar(x, means, width, yerr=stds, capsize=5,
					  color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)

		# Add value labels
		for i, (bar, mean, std) in enumerate(zip(bars, means, stds)):
			height = bar.get_height()
			ax.text(bar.get_x() + bar.get_width() / 2., height + std,
					f'{mean:.3f}\n±{std:.3f}',
					ha='center', va='bottom', fontsize=8)

		ax.set_ylabel('Signal Value', fontsize=11, fontweight='bold')
		ax.set_title(f'{channel} - Statistics Comparison (Mean ± Std)',
					 fontsize=12, fontweight='bold')
		ax.set_xticks(x)
		ax.set_xticklabels(dataset_names, rotation=15, ha='right', fontsize=9)
		ax.grid(True, alpha=0.3, axis='y', color=COLOR_SCHEME['grid'])

		# Reference line
		ax.axhline(y=means[0], color=COLOR_SCHEME['anomaly'], linestyle='--',
				   linewidth=1.5, alpha=0.6, label='Training Mean')
		ax.legend(loc='upper right', fontsize=9)

	fig.suptitle('Statistical Comparison: Training vs Test Sets',
				 fontsize=14, fontweight='bold', y=0.995)
	plt.tight_layout()

	if save_dir:
		save_path = save_dir / 'statistics_comparison.png'
		plt.savefig(save_path, dpi=150, bbox_inches='tight')
		if verbose:
			print(f"      ✓ Saved: {save_path.name}")
		plt.close()
	else:
		plt.show()


def main():
	"""Main function"""
	parser = argparse.ArgumentParser(
		description='Generate synthetic training and test datasets with visualization',
		formatter_class=argparse.RawDescriptionHelpFormatter,
		epilog="""
Examples:
  # Generate data with default settings
  python generate_data.py

  # Generate with custom configuration
  python generate_data.py --train-samples 10000 --test-samples 5000 --channels 5

  # Custom smoothing
  python generate_data.py --smoothing-window 30 --smoothing-method gaussian

  # Skip smoothing
  python generate_data.py --no-smoothing
        """
	)

	# Data generation parameters
	parser.add_argument('--train-samples', type=int, default=8000,
						help='Number of training samples (default: 8000)')
	parser.add_argument('--test-samples', type=int, default=3000,
						help='Number of test samples per test set (default: 3000)')
	parser.add_argument('--channels', type=int, default=3,
						help='Number of channels (default: 3)')

	# Test configuration
	parser.add_argument('--test-types', nargs='+',
						default=['normal', 'decline', 'spike', 'drift', 'mixed'],
						choices=['normal', 'decline', 'spike', 'drift', 'mixed'],
						help='Test data types to generate (default: all)')
	parser.add_argument('--anomaly-start', type=float, default=0.3,
						help='Anomaly start position (0.0-1.0) (default: 0.3)')

	# Gap parameters
	parser.add_argument('--segment-len', type=int, default=500,
						help='Mean segment length (default: 500)')
	parser.add_argument('--segment-jitter', type=int, default=80,
						help='Segment length jitter (default: 80)')
	parser.add_argument('--gap-min', type=int, default=100,
						help='Minimum gap length (default: 100)')
	parser.add_argument('--gap-max', type=int, default=300,
						help='Maximum gap length (default: 300)')

	# Smoothing parameters
	parser.add_argument('--smoothing-window', type=int, default=20,
						help='Smoothing window size (default: 20)')
	parser.add_argument('--smoothing-method', type=str, default='moving_average',
						choices=['moving_average', 'savgol', 'gaussian', 'exponential',
								 'median', 'lowess'],
						help='Smoothing method (default: moving_average)')
	parser.add_argument('--no-smoothing', action='store_true',
						help='Skip saving smoothed data')

	# Visualization
	parser.add_argument('--no-viz', action='store_true',
						help='Skip visualization')

	# Output
	parser.add_argument('--output-dir', type=str, default='./generated_data',
						help='Output directory (default: ./generated_data)')
	parser.add_argument('--quiet', action='store_true',
						help='Suppress verbose output')

	args = parser.parse_args()

	# Setup output directories
	output_dir = Path(args.output_dir)
	data_dir = output_dir / 'data'
	fig_dir = output_dir / 'figures'

	data_dir.mkdir(parents=True, exist_ok=True)
	fig_dir.mkdir(parents=True, exist_ok=True)

	verbose = not args.quiet
	save_smoothed = not args.no_smoothing

	try:
		# Generate training data
		df_train = generate_training_data(
			n_samples=args.train_samples,
			n_channels=args.channels,
			segment_len_mean=args.segment_len,
			segment_len_jitter=args.segment_jitter,
			gap_len_range=(args.gap_min, args.gap_max),
			save_dir=data_dir,
			smoothing_window=args.smoothing_window,
			smoothing_method=args.smoothing_method,
			save_smoothed=save_smoothed,
			verbose=verbose
		)

		channel_cols = [f'Channel_{i + 1}' for i in range(args.channels)]

		# Generate test data for each type
		test_dfs = {}
		for test_type in args.test_types:
			df_test = generate_test_data(
				n_samples=args.test_samples,
				n_channels=args.channels,
				anomaly_start_pct=args.anomaly_start if test_type != 'normal' else 1.0,
				anomaly_type=test_type,
				segment_len_mean=args.segment_len,
				segment_len_jitter=args.segment_jitter,
				gap_len_range=(args.gap_min, args.gap_max),
				save_dir=data_dir,
				smoothing_window=args.smoothing_window,
				smoothing_method=args.smoothing_method,
				save_smoothed=save_smoothed,
				verbose=verbose
			)
			test_dfs[test_type] = df_test

		# Create visualizations
		if not args.no_viz:
			visualize_data_comparison(
				df_train,
				test_dfs,
				channel_cols,
				smoothing_window=args.smoothing_window,
				smoothing_method=args.smoothing_method,
				save_dir=fig_dir,
				verbose=verbose
			)

		# Print summary
		if verbose:
			print_banner("✅ DATA GENERATION COMPLETED", '=')
			print(f"📊 Summary:")
			print(f"   Training samples:  {len(df_train):,}")
			print(f"   Test sets:         {len(test_dfs)}")
			for test_type, test_df in test_dfs.items():
				print(f"      • {test_type:10s}: {len(test_df):,} samples")
			print(f"   Channels:          {args.channels}")
			print(f"   Smoothing:         {args.smoothing_method} (window={args.smoothing_window})")
			print(f"\n💾 Outputs:")
			print(f"   Data:     {data_dir}")
			if save_smoothed:
				print(f"      • Raw data:      *_data.csv")
				print(f"      • Smoothed data: *_data_smoothed.csv")
			print(f"   Figures:  {fig_dir}")
			print("=" * 80 + "\n")

		return 0

	except Exception as e:
		logger.error(f"Data generation failed: {str(e)}", exc_info=True)
		print(f"\n❌ Data generation failed: {str(e)}")
		return 1


if __name__ == "__main__":
	import sys

	sys.exit(main())