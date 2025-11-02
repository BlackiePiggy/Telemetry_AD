"""
Model Evaluation Script
Evaluate trained models on test data
"""

import numpy as np
import torch
from pathlib import Path
import argparse
import logging
import json
import pickle
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

# Setup logging
logging.basicConfig(
	level=logging.INFO,
	format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

from config import *
from model import create_model
from anomaly_detector import AnomalyDetector


def print_banner(text: str, char: str = '='):
	"""Print a banner"""
	print(f"\n{char * 80}")
	print(f"  {text}")
	print(f"{char * 80}\n")


def plot_anomaly_results(timestamps, scores, threshold, anomalies,
						 save_path, title="Anomaly Detection Results",
						 raw_signal=None, smoothed_signal=None):
	"""
	Plot anomaly detection results with raw signal, smoothed signal, and anomaly scores

	Args:
		timestamps: 时间戳
		scores: 异常得分
		threshold: 阈值
		anomalies: 异常标签
		save_path: 保存路径
		title: 图标题
		raw_signal: 原始信号 (可选)
		smoothed_signal: 平滑后的信号 (可选)
	"""
	# 确定子图数量
	n_plots = 1  # 至少有异常得分图
	if raw_signal is not None:
		n_plots += 1
	if smoothed_signal is not None:
		n_plots += 1

	fig, axes = plt.subplots(n_plots, 1, figsize=(16, 4 * n_plots), sharex=True)

	# 如果只有一个子图,确保 axes 是列表
	if n_plots == 1:
		axes = [axes]

	current_plot = 0

	# Plot 1: 原始信号 (如果提供)
	if raw_signal is not None:
		ax1 = axes[current_plot]
		ax1.plot(timestamps, raw_signal, color='#95a5a6', alpha=0.6,
				 linewidth=0.8, label='Raw Signal')

		# 高亮异常区域
		anomaly_mask = anomalies == 1
		if np.any(anomaly_mask):
			# 创建连续的异常区域
			in_segment = False
			for i in range(len(timestamps)):
				if anomaly_mask[i] and not in_segment:
					segment_start = i
					in_segment = True
				elif (not anomaly_mask[i] or i == len(timestamps) - 1) and in_segment:
					segment_end = i
					ax1.axvspan(
						timestamps.iloc[segment_start] if hasattr(timestamps, 'iloc') else timestamps[segment_start],
						timestamps.iloc[min(segment_end, len(timestamps) - 1)] if hasattr(timestamps, 'iloc') else
						timestamps[min(segment_end, len(timestamps) - 1)],
						alpha=0.2, color='#A23B72',
						label='Detected Anomaly' if segment_start == np.where(anomaly_mask)[0][0] else '')
					in_segment = False

		ax1.set_ylabel('Raw Signal', fontsize=11, fontweight='bold')
		ax1.set_title('Step 1: Raw Signal', fontsize=12, fontweight='bold')
		ax1.legend(loc='upper right', fontsize=10)
		ax1.grid(True, alpha=0.3)
		current_plot += 1

	# Plot 2: 平滑后的信号 (如果提供)
	if smoothed_signal is not None:
		ax2 = axes[current_plot]
		ax2.plot(timestamps, smoothed_signal, color='#2E86AB', alpha=0.8,
				 linewidth=1, label='Smoothed Signal')

		# 高亮异常区域
		anomaly_mask = anomalies == 1
		if np.any(anomaly_mask):
			in_segment = False
			for i in range(len(timestamps)):
				if anomaly_mask[i] and not in_segment:
					segment_start = i
					in_segment = True
				elif (not anomaly_mask[i] or i == len(timestamps) - 1) and in_segment:
					segment_end = i
					ax2.axvspan(
						timestamps.iloc[segment_start] if hasattr(timestamps, 'iloc') else timestamps[segment_start],
						timestamps.iloc[min(segment_end, len(timestamps) - 1)] if hasattr(timestamps, 'iloc') else
						timestamps[min(segment_end, len(timestamps) - 1)],
						alpha=0.2, color='#A23B72',
						label='Detected Anomaly' if segment_start == np.where(anomaly_mask)[0][0] else '')
					in_segment = False

		ax2.set_ylabel('Smoothed Signal', fontsize=11, fontweight='bold')
		ax2.set_title('Step 2: Smoothed Signal (Preprocessed)', fontsize=12, fontweight='bold')
		ax2.legend(loc='upper right', fontsize=10)
		ax2.grid(True, alpha=0.3)
		current_plot += 1

	# Plot 3: 异常得分
	ax_score = axes[current_plot]
	ax_score.plot(timestamps, scores, color='#2E86AB', alpha=0.8,
				  linewidth=1.2, label='Anomaly Score')
	ax_score.axhline(y=threshold, color='#F18F01', linestyle='--',
					 linewidth=2, label=f'Threshold ({threshold:.4f})')

	# 填充异常区域
	anomaly_mask = anomalies == 1
	if np.any(anomaly_mask):
		ax_score.fill_between(timestamps, 0, scores, where=anomaly_mask,
							  color='#A23B72', alpha=0.3, label='Detected Anomaly')

	ax_score.set_ylabel('Anomaly Score', fontsize=11, fontweight='bold')
	ax_score.set_xlabel('Time', fontsize=12, fontweight='bold')
	ax_score.set_title('Step 3: Anomaly Detection Score', fontsize=12, fontweight='bold')
	ax_score.legend(loc='upper right', fontsize=10)
	ax_score.grid(True, alpha=0.3)

	# 设置 y 轴范围
	valid_scores = scores[~np.isnan(scores)] if isinstance(scores, np.ndarray) else scores
	if len(valid_scores) > 0:
		score_max = max(valid_scores.max(), threshold * 1.2) if hasattr(valid_scores, 'max') else max(max(valid_scores),
																									  threshold * 1.2)
		ax_score.set_ylim(-0.1, score_max * 1.1)

	# 格式化 x 轴
	for ax in axes:
		ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d %H:%M'))
		plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

	# 整体标题
	fig.suptitle(title, fontsize=14, fontweight='bold', y=0.995)

	plt.tight_layout()
	plt.savefig(save_path, dpi=150, bbox_inches='tight')
	plt.close()


def evaluate_model(model_path: Path,
				   test_data_path: Path,
				   output_dir: Path,
				   evaluation_name: str,
				   seq_length: int = 100,
				   batch_size: int = 64,
				   threshold_method: str = 'percentile',
				   threshold_percentile: float = 95,
				   verbose: bool = True):
	"""
	Evaluate a trained model on test data

	Args:
		model_path: Path to trained model
		test_data_path: Path to test data (.npz)
		output_dir: Output directory
		evaluation_name: Name of evaluation
		seq_length: Sequence length
		batch_size: Batch size for inference
		threshold_method: Threshold method
		threshold_percentile: Percentile for threshold
		verbose: Verbose output

	Returns:
		Dictionary with evaluation results
	"""

	if verbose:
		print_banner(f"EVALUATING MODEL: {evaluation_name}", '=')
		print(f"Configuration:")
		print(f"   Model:               {model_path}")
		print(f"   Test Data:           {test_data_path}")
		print(f"   Sequence Length:     {seq_length}")
		print(f"   Threshold Method:    {threshold_method}")
		if threshold_method == 'percentile':
			print(f"   Threshold Percentile: {threshold_percentile}")

	# Create output directories
	output_dir = Path(output_dir)
	eval_dir = output_dir / evaluation_name
	fig_dir = eval_dir / 'figures'
	results_dir = eval_dir / 'results'

	for d in [eval_dir, fig_dir, results_dir]:
		d.mkdir(parents=True, exist_ok=True)

	# Load test data
	if verbose:
		print(f"\n{'─' * 80}")
		print("Loading Test Data...")
		print(f"{'─' * 80}")

	test_data = np.load(test_data_path)
	X_test = test_data['data']
	timestamps = pd.Series(pd.to_datetime(test_data['timestamps']))
	feature_names = test_data['feature_names']

	if verbose:
		print(f"   ✓ Data shape:        {X_test.shape}")
		print(f"   ✓ Features:          {len(feature_names)}")
		print(f"   ✓ Samples:           {len(X_test):,}")

	# Load model configuration
	model_dir = model_path.parent
	exp_dir = model_dir.parent
	config_path = exp_dir / 'experiment_config.json'

	if config_path.exists():
		with open(config_path, 'r') as f:
			model_config = json.load(f)
		model_type = model_config['model']['type']
		model_cfg = model_config['model']['config']
	else:
		# Guess from filename
		if 'TCN' in model_path.stem:
			model_type = 'TCN'
			model_cfg = TCN_CONFIG.copy()
			model_cfg['input_channels'] = X_test.shape[1]
		elif 'GRU' in model_path.stem:
			model_type = 'GRU'
			model_cfg = LSTM_CONFIG.copy()
		else:
			model_type = 'LSTM'
			model_cfg = LSTM_CONFIG.copy()

	# Setup device
	device = 'cuda' if torch.cuda.is_available() and USE_GPU else 'cpu'

	if verbose:
		print(f"\n{'─' * 80}")
		print("Loading Model...")
		print(f"{'─' * 80}")
		print(f"   Model Type:          {model_type}")
		print(f"   Device:              {device}")

	# Create and load model
	n_features = X_test.shape[1]
	model = create_model(model_type, n_features, model_cfg)
	model.load_state_dict(torch.load(model_path, map_location=device))
	model.to(device)
	model.eval()

	if verbose:
		print(f"   ✓ Model loaded successfully")

	# Create anomaly detector
	detector = AnomalyDetector(model, device, verbose=verbose)

	# Run anomaly detection
	if verbose:
		print(f"\n{'─' * 80}")
		print("Running Anomaly Detection...")
		print(f"{'─' * 80}")

	start_time = datetime.now()

	report = detector.compute_anomaly_report(
		X_test,
		timestamps,
		seq_length=seq_length,
		model_type=model_type,
		batch_size=batch_size
	)

	inference_time = datetime.now() - start_time

	if verbose:
		print(f"\n{'─' * 80}")
		print("Evaluation Completed!")
		print(f"{'─' * 80}")
		print(f"   Time elapsed:        {str(inference_time).split('.')[0]}")
		print(f"   Samples evaluated:   {report['statistics']['n_samples']:,}")
		print(f"   Anomalies detected:  {report['statistics']['n_anomalies']:,}")
		print(f"   Anomaly rate:        {report['statistics']['anomaly_rate']:.2f}%")
		print(f"   Anomaly segments:    {report['statistics']['n_segments']}")
		print(f"   Threshold:           {report['threshold']:.6f}")
		print(f"   Mean score:          {report['statistics']['mean_score']:.6f}")
		print(f"   Max score:           {report['statistics']['max_score']:.6f}")

	# Create visualizations
	if verbose:
		print(f"\n{'─' * 80}")
		print("Creating Visualizations...")
		print(f"{'─' * 80}")

	# 尝试加载原始 CSV 数据
	test_name = test_data_path.stem.replace('_normalized', '_data')

	possible_raw_paths = [
		Path('generated_data/data') / f'{test_name}.csv',
		Path('demo_separated/data') / f'{test_name}.csv',
		Path('demo_multi_test/data') / f'{test_name}.csv',
		test_data_path.parent.parent / 'generated_data' / 'data' / f'{test_name}.csv',
		test_data_path.parent.parent / 'demo_separated' / 'data' / f'{test_name}.csv',
	]

	raw_df = None
	for path in possible_raw_paths:
		if path.exists():
			try:
				raw_df = pd.read_csv(path)
				raw_df['timestamp'] = pd.to_datetime(raw_df['timestamp'])
				if verbose:
					print(f"   ℹ️  Loaded raw data from: {path}")
				break
			except Exception as e:
				pass

	if raw_df is None and verbose:
		print(f"   ℹ️  Raw data not found, plotting without raw signal")

	# 提取通道列名
	channel_cols = [col for col in raw_df.columns if col.startswith('Channel_')] if raw_df is not None else []

	# 为每个通道创建详细的可视化
	if len(channel_cols) > 0:
		for channel in channel_cols:
			# 从原始数据中获取该通道的信号
			raw_signal = None
			if raw_df is not None and channel in raw_df.columns:
				# 合并原始信号数据
				merged_df = pd.DataFrame({'timestamp': timestamps})
				merged_df = pd.merge(
					merged_df,
					raw_df[['timestamp', channel]],
					on='timestamp',
					how='left'
				)
				raw_signal = merged_df[channel].values

			# 从测试数据中找到对应的平滑特征
			smooth_features = [f for f in feature_names if channel in str(f) and 'smooth' in str(f).lower()]
			smoothed_signal = None

			if smooth_features:
				smooth_idx = list(feature_names).index(smooth_features[0])
				smoothed_signal = X_test[:, smooth_idx]
			else:
				channel_features = [i for i, f in enumerate(feature_names) if channel in str(f)]
				if channel_features:
					smoothed_signal = X_test[:, channel_features[0]]

			# 绘制该通道的完整图
			plot_anomaly_results(
				timestamps,
				report['smoothed_scores'],
				report['threshold'],
				report['anomalies'],
				fig_dir / f'anomaly_detection_{channel}.png',
				title=f"Anomaly Detection: {evaluation_name} - {channel}",
				raw_signal=raw_signal,
				smoothed_signal=smoothed_signal
			)

		if verbose:
			print(f"   ✓ Saved {len(channel_cols)} channel-specific plots")
	else:
		# 创建通用图
		smooth_features = [f for f in feature_names if 'smooth' in str(f).lower()]
		smoothed_signal = X_test[:, list(feature_names).index(smooth_features[0])] if smooth_features else (
			X_test[:, 0] if X_test.shape[1] > 0 else None)

		plot_anomaly_results(
			timestamps,
			report['smoothed_scores'],
			report['threshold'],
			report['anomalies'],
			fig_dir / 'anomaly_detection_complete.png',
			title=f"Anomaly Detection: {evaluation_name}",
			raw_signal=None,
			smoothed_signal=smoothed_signal
		)

		if verbose:
			print(f"   ✓ Saved anomaly detection plot")

	# 原有的分数分布图
	fig, ax = plt.subplots(figsize=(10, 6))
	scores = report['smoothed_scores']
	ax.hist(scores, bins=50, color='#2E86AB', alpha=0.7, edgecolor='black')
	ax.axvline(x=report['threshold'], color='#F18F01', linestyle='--',
			   linewidth=2, label=f'Threshold ({report["threshold"]:.4f})')
	ax.set_xlabel('Anomaly Score', fontsize=11, fontweight='bold')
	ax.set_ylabel('Frequency', fontsize=11, fontweight='bold')
	ax.set_title('Anomaly Score Distribution', fontsize=13, fontweight='bold')
	ax.legend(loc='upper right', fontsize=10)
	ax.grid(True, alpha=0.3, axis='y')
	plt.tight_layout()
	plt.savefig(fig_dir / 'score_distribution.png', dpi=150, bbox_inches='tight')
	plt.close()

	if verbose:
		print(f"   ✓ Saved score distribution plot")

	# Save results
	results = {
		'evaluation_name': evaluation_name,
		'timestamp': datetime.now().isoformat(),
		'model': {
			'path': str(model_path),
			'type': model_type
		},
		'test_data': {
			'path': str(test_data_path),
			'n_samples': int(len(X_test)),
			'n_features': int(n_features)
		},
		'parameters': {
			'seq_length': seq_length,
			'batch_size': batch_size,
			'threshold_method': threshold_method,
			'threshold_percentile': threshold_percentile
		},
		'results': {
			'n_samples': int(report['statistics']['n_samples']),
			'n_anomalies': int(report['statistics']['n_anomalies']),
			'anomaly_rate': float(report['statistics']['anomaly_rate']),
			'n_segments': int(report['statistics']['n_segments']),
			'threshold': float(report['threshold']),
			'mean_score': float(report['statistics']['mean_score']),
			'max_score': float(report['statistics']['max_score']),
			'inference_time_seconds': inference_time.total_seconds()
		},
		'outputs': {
			'anomaly_plot': str(fig_dir / 'anomaly_detection.png'),
			'score_dist_plot': str(fig_dir / 'score_distribution.png')
		}
	}

	results_path = results_dir / 'evaluation_results.json'
	with open(results_path, 'w') as f:
		json.dump(results, f, indent=2)

	if verbose:
		print(f"   ✓ Saved evaluation results: {results_path.name}")

	# Save detailed report
	# Convert Timestamp objects in segments to ISO format strings for JSON serialization
	segments_serializable = []
	for seg in report['segments']:
		seg_copy = seg.copy()
		# Convert Timestamp objects to ISO format strings
		if 'start_time' in seg_copy and hasattr(seg_copy['start_time'], 'isoformat'):
			seg_copy['start_time'] = seg_copy['start_time'].isoformat()
		if 'end_time' in seg_copy and hasattr(seg_copy['end_time'], 'isoformat'):
			seg_copy['end_time'] = seg_copy['end_time'].isoformat()
		segments_serializable.append(seg_copy)

	detailed_results = {
		'anomalies': report['anomalies'].tolist(),
		'raw_scores': report['raw_scores'].tolist(),
		'smoothed_scores': report['smoothed_scores'].tolist(),
		'segments': segments_serializable
	}

	detailed_path = results_dir / 'detailed_results.json'
	with open(detailed_path, 'w') as f:
		json.dump(detailed_results, f, indent=2)

	if verbose:
		print(f"   ✓ Saved detailed results: {detailed_path.name}")

	# Save anomalies as CSV
	anomalies_df = pd.DataFrame({
		'timestamp': timestamps,
		'anomaly_score': report['smoothed_scores'],
		'is_anomaly': report['anomalies']
	})
	anomalies_csv = results_dir / 'anomalies.csv'
	anomalies_df.to_csv(anomalies_csv, index=False)

	if verbose:
		print(f"   ✓ Saved anomalies CSV: {anomalies_csv.name}")

	# Print summary
	if verbose:
		print_banner("✅ EVALUATION SUMMARY", '=')
		print(f"Evaluation:          {evaluation_name}")
		print(f"Model:               {model_type}")
		print(f"Test Samples:        {len(X_test):,}")
		print(
			f"Anomalies Detected:  {report['statistics']['n_anomalies']:,} ({report['statistics']['anomaly_rate']:.2f}%)")
		print(f"Inference Time:      {str(inference_time).split('.')[0]}")
		print(f"\n💾 Outputs:")
		print(f"   Directory:        {eval_dir}")
		print(f"   Results:          {results_path}")
		print(f"   Figures:          {fig_dir}")
		print(f"   Anomalies CSV:    {anomalies_csv}")
		print("=" * 80 + "\n")

	return {
		'report': report,
		'results': results,
		'paths': {
			'eval_dir': eval_dir,
			'results': results_path,
			'anomalies_csv': anomalies_csv
		}
	}


def main():
	"""Main function"""
	parser = argparse.ArgumentParser(
		description='Evaluate Trained Anomaly Detection Models',
		formatter_class=argparse.RawDescriptionHelpFormatter,
		epilog="""
Examples:
  # Basic evaluation
  python evaluate_model.py \\
    --model trained_models/baseline/models/LSTM_best.pth \\
    --test-data processed_data/test_decline_normalized.npz \\
    --evaluation test_decline_baseline

  # Multiple test sets
  python evaluate_model.py --model trained_models/baseline/models/LSTM_best.pth \\
    --test-data processed_data/test_normal_normalized.npz --evaluation test_normal_baseline

  python evaluate_model.py --model trained_models/baseline/models/LSTM_best.pth \\
    --test-data processed_data/test_spike_normalized.npz --evaluation test_spike_baseline

  # Custom threshold
  python evaluate_model.py --model trained_models/exp1/models/LSTM_best.pth \\
    --test-data processed_data/test_decline_normalized.npz --evaluation exp1_test \\
    --threshold-percentile 99
        """
	)

	# Required arguments
	parser.add_argument('--model', type=str, required=True,
						help='Path to trained model (.pth file)')
	parser.add_argument('--test-data', type=str, required=True,
						help='Path to test data (.npz file)')
	parser.add_argument('--evaluation', type=str, required=True,
						help='Evaluation name')

	# Inference parameters
	parser.add_argument('--seq-length', type=int, default=100,
						help='Sequence length (should match training, default: 100)')
	parser.add_argument('--batch-size', type=int, default=64,
						help='Batch size for inference (default: 64)')

	# Threshold configuration
	parser.add_argument('--threshold-method', type=str, default='percentile',
						choices=['percentile', 'iqr', 'zscore'],
						help='Threshold method (default: percentile)')
	parser.add_argument('--threshold-percentile', type=float, default=95,
						help='Percentile for threshold (default: 95)')

	# Output
	parser.add_argument('--output-dir', type=str, default='./evaluations',
						help='Output directory (default: ./evaluations)')
	parser.add_argument('--quiet', action='store_true',
						help='Suppress verbose output')

	args = parser.parse_args()

	# Validate inputs
	model_path = Path(args.model)
	if not model_path.exists():
		print(f"❌ Error: Model file not found: {model_path}")
		return 1

	test_data_path = Path(args.test_data)
	if not test_data_path.exists():
		print(f"❌ Error: Test data file not found: {test_data_path}")
		return 1

	if not test_data_path.suffix == '.npz':
		print(f"❌ Error: Test data file must be .npz format")
		return 1

	verbose = not args.quiet

	try:
		result = evaluate_model(
			model_path=model_path,
			test_data_path=test_data_path,
			output_dir=Path(args.output_dir),
			evaluation_name=args.evaluation,
			seq_length=args.seq_length,
			batch_size=args.batch_size,
			threshold_method=args.threshold_method,
			threshold_percentile=args.threshold_percentile,
			verbose=verbose
		)

		if verbose:
			print("✅ Evaluation completed successfully!")
			print(f"\nResults saved to: {result['paths']['eval_dir']}")

		return 0

	except Exception as e:
		logger.error(f"Evaluation failed: {str(e)}", exc_info=True)
		print(f"\n❌ Evaluation failed: {str(e)}")
		return 1


if __name__ == "__main__":
	import sys

	sys.exit(main())