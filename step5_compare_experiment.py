"""
Experiment Comparison Script
Compare multiple training experiments and evaluations
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import argparse
import logging
import json
from datetime import datetime

# Setup logging
logging.basicConfig(
	level=logging.INFO,
	format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def print_banner(text: str, char: str = '='):
	"""Print a banner"""
	print(f"\n{char * 80}")
	print(f"  {text}")
	print(f"{char * 80}\n")


def load_experiment_configs(experiments_dir: Path):
	"""Load all experiment configurations"""
	configs = {}

	for exp_dir in Path(experiments_dir).glob('*'):
		if not exp_dir.is_dir():
			continue

		config_path = exp_dir / 'experiment_config.json'
		if config_path.exists():
			with open(config_path, 'r') as f:
				configs[exp_dir.name] = json.load(f)

	return configs


def load_evaluation_results(evaluations_dir: Path):
	"""Load all evaluation results"""
	results = {}

	for eval_dir in Path(evaluations_dir).glob('*'):
		if not eval_dir.is_dir():
			continue

		results_path = eval_dir / 'results' / 'evaluation_results.json'
		if results_path.exists():
			with open(results_path, 'r') as f:
				results[eval_dir.name] = json.load(f)

	return results


def compare_training_experiments(configs: dict, output_dir: Path, verbose=True):
	"""Compare training experiments"""

	if verbose:
		print_banner("COMPARING TRAINING EXPERIMENTS", '─')

	# Extract comparison data
	comparison_data = []

	for exp_name, config in configs.items():
		comparison_data.append({
			'Experiment': exp_name,
			'Model Type': config['model']['type'],
			'Features': config['data']['n_features'],
			'Samples': config['data']['n_samples'],
			'Seq Length': config['training']['seq_length'],
			'Batch Size': config['training']['batch_size'],
			'Learning Rate': config['training']['learning_rate'],
			'Best Epoch': config['results']['best_epoch'],
			'Best Val Loss': config['results']['best_val_loss'],
			'Final Train Loss': config['results']['final_train_loss'],
			'Final Val Loss': config['results']['final_val_loss'],
			'Training Time (s)': config['results']['training_time_seconds'],
			'Parameters': config['model']['n_parameters']
		})

	df = pd.DataFrame(comparison_data)

	# Save comparison table
	csv_path = output_dir / 'training_comparison.csv'
	df.to_csv(csv_path, index=False)

	if verbose:
		print(f"\n📊 Training Comparison:")
		print(f"{'─' * 120}")
		print(df.to_string(index=False))
		print(f"{'─' * 120}")
		print(f"\n💾 Saved to: {csv_path}")

	# Create visualizations
	if len(df) > 1:
		create_training_comparison_plots(df, output_dir, verbose)

	return df


def create_training_comparison_plots(df: pd.DataFrame, output_dir: Path, verbose=True):
	"""Create comparison plots for training experiments"""

	if verbose:
		print(f"\n   Creating comparison plots...")

	# Plot 1: Best Validation Loss
	fig, axes = plt.subplots(2, 2, figsize=(16, 12))

	# Best Val Loss
	ax1 = axes[0, 0]
	colors = plt.cm.Set3(np.linspace(0, 1, len(df)))
	bars = ax1.bar(df['Experiment'], df['Best Val Loss'], color=colors,
				   alpha=0.7, edgecolor='black', linewidth=1.5)
	ax1.set_ylabel('Best Validation Loss', fontsize=11, fontweight='bold')
	ax1.set_title('Best Validation Loss by Experiment', fontsize=13, fontweight='bold')
	ax1.grid(True, alpha=0.3, axis='y')
	plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')

	# Add value labels
	for bar, val in zip(bars, df['Best Val Loss']):
		height = bar.get_height()
		ax1.text(bar.get_x() + bar.get_width() / 2., height,
				 f'{val:.6f}', ha='center', va='bottom', fontsize=9)

	# Training Time
	ax2 = axes[0, 1]
	bars = ax2.bar(df['Experiment'], df['Training Time (s)'] / 60, color=colors,
				   alpha=0.7, edgecolor='black', linewidth=1.5)
	ax2.set_ylabel('Training Time (minutes)', fontsize=11, fontweight='bold')
	ax2.set_title('Training Time by Experiment', fontsize=13, fontweight='bold')
	ax2.grid(True, alpha=0.3, axis='y')
	plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')

	for bar, val in zip(bars, df['Training Time (s)'] / 60):
		height = bar.get_height()
		ax2.text(bar.get_x() + bar.get_width() / 2., height,
				 f'{val:.1f}m', ha='center', va='bottom', fontsize=9)

	# Model Parameters
	ax3 = axes[1, 0]
	bars = ax3.bar(df['Experiment'], df['Parameters'] / 1000, color=colors,
				   alpha=0.7, edgecolor='black', linewidth=1.5)
	ax3.set_ylabel('Parameters (thousands)', fontsize=11, fontweight='bold')
	ax3.set_title('Model Parameters by Experiment', fontsize=13, fontweight='bold')
	ax3.grid(True, alpha=0.3, axis='y')
	plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45, ha='right')

	for bar, val in zip(bars, df['Parameters'] / 1000):
		height = bar.get_height()
		ax3.text(bar.get_x() + bar.get_width() / 2., height,
				 f'{val:.0f}K', ha='center', va='bottom', fontsize=9)

	# Train vs Val Loss
	ax4 = axes[1, 1]
	x = np.arange(len(df))
	width = 0.35
	bars1 = ax4.bar(x - width / 2, df['Final Train Loss'], width,
					label='Final Train Loss', alpha=0.7, edgecolor='black')
	bars2 = ax4.bar(x + width / 2, df['Final Val Loss'], width,
					label='Final Val Loss', alpha=0.7, edgecolor='black')
	ax4.set_ylabel('Loss', fontsize=11, fontweight='bold')
	ax4.set_title('Final Train vs Validation Loss', fontsize=13, fontweight='bold')
	ax4.set_xticks(x)
	ax4.set_xticklabels(df['Experiment'])
	ax4.legend(fontsize=10)
	ax4.grid(True, alpha=0.3, axis='y')
	plt.setp(ax4.xaxis.get_majorticklabels(), rotation=45, ha='right')

	plt.tight_layout()
	save_path = output_dir / 'training_comparison_plots.png'
	plt.savefig(save_path, dpi=150, bbox_inches='tight')
	plt.close()

	if verbose:
		print(f"   ✓ Saved: {save_path.name}")


def compare_evaluations(results: dict, output_dir: Path, verbose=True):
	"""Compare evaluation results"""

	if verbose:
		print_banner("COMPARING EVALUATION RESULTS", '─')

	# Extract comparison data
	comparison_data = []

	for eval_name, result in results.items():
		comparison_data.append({
			'Evaluation': eval_name,
			'Model': result['model']['type'],
			'Test Samples': result['test_data']['n_samples'],
			'Anomalies Detected': result['results']['n_anomalies'],
			'Anomaly Rate (%)': result['results']['anomaly_rate'],
			'Anomaly Segments': result['results']['n_segments'],
			'Threshold': result['results']['threshold'],
			'Mean Score': result['results']['mean_score'],
			'Max Score': result['results']['max_score'],
			'Inference Time (s)': result['results']['inference_time_seconds']
		})

	df = pd.DataFrame(comparison_data)

	# Save comparison table
	csv_path = output_dir / 'evaluation_comparison.csv'
	df.to_csv(csv_path, index=False)

	if verbose:
		print(f"\n📊 Evaluation Comparison:")
		print(f"{'─' * 120}")
		print(df.to_string(index=False))
		print(f"{'─' * 120}")
		print(f"\n💾 Saved to: {csv_path}")

	# Create visualizations
	if len(df) > 1:
		create_evaluation_comparison_plots(df, output_dir, verbose)

	return df


def create_evaluation_comparison_plots(df: pd.DataFrame, output_dir: Path, verbose=True):
	"""Create comparison plots for evaluations"""

	if verbose:
		print(f"\n   Creating evaluation comparison plots...")

	fig, axes = plt.subplots(2, 2, figsize=(16, 12))
	colors = plt.cm.Set2(np.linspace(0, 1, len(df)))

	# Anomaly Rate
	ax1 = axes[0, 0]
	bars = ax1.bar(df['Evaluation'], df['Anomaly Rate (%)'], color=colors,
				   alpha=0.7, edgecolor='black', linewidth=1.5)
	ax1.set_ylabel('Anomaly Rate (%)', fontsize=11, fontweight='bold')
	ax1.set_title('Anomaly Detection Rate by Evaluation', fontsize=13, fontweight='bold')
	ax1.grid(True, alpha=0.3, axis='y')
	plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')

	for bar, val in zip(bars, df['Anomaly Rate (%)']):
		height = bar.get_height()
		ax1.text(bar.get_x() + bar.get_width() / 2., height,
				 f'{val:.1f}%', ha='center', va='bottom', fontsize=9)

	# Number of Anomalies
	ax2 = axes[0, 1]
	bars = ax2.bar(df['Evaluation'], df['Anomalies Detected'], color=colors,
				   alpha=0.7, edgecolor='black', linewidth=1.5)
	ax2.set_ylabel('Number of Anomalies', fontsize=11, fontweight='bold')
	ax2.set_title('Total Anomalies Detected', fontsize=13, fontweight='bold')
	ax2.grid(True, alpha=0.3, axis='y')
	plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')

	for bar, val in zip(bars, df['Anomalies Detected']):
		height = bar.get_height()
		ax2.text(bar.get_x() + bar.get_width() / 2., height,
				 f'{val:,}', ha='center', va='bottom', fontsize=9)

	# Mean vs Max Score
	ax3 = axes[1, 0]
	x = np.arange(len(df))
	width = 0.35
	bars1 = ax3.bar(x - width / 2, df['Mean Score'], width,
					label='Mean Score', alpha=0.7, edgecolor='black')
	bars2 = ax3.bar(x + width / 2, df['Max Score'], width,
					label='Max Score', alpha=0.7, edgecolor='black')
	ax3.set_ylabel('Anomaly Score', fontsize=11, fontweight='bold')
	ax3.set_title('Mean vs Max Anomaly Score', fontsize=13, fontweight='bold')
	ax3.set_xticks(x)
	ax3.set_xticklabels(df['Evaluation'])
	ax3.legend(fontsize=10)
	ax3.grid(True, alpha=0.3, axis='y')
	plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45, ha='right')

	# Threshold comparison
	ax4 = axes[1, 1]
	bars = ax4.bar(df['Evaluation'], df['Threshold'], color=colors,
				   alpha=0.7, edgecolor='black', linewidth=1.5)
	ax4.set_ylabel('Threshold', fontsize=11, fontweight='bold')
	ax4.set_title('Anomaly Threshold by Evaluation', fontsize=13, fontweight='bold')
	ax4.grid(True, alpha=0.3, axis='y')
	plt.setp(ax4.xaxis.get_majorticklabels(), rotation=45, ha='right')

	for bar, val in zip(bars, df['Threshold']):
		height = bar.get_height()
		ax4.text(bar.get_x() + bar.get_width() / 2., height,
				 f'{val:.4f}', ha='center', va='bottom', fontsize=8)

	plt.tight_layout()
	save_path = output_dir / 'evaluation_comparison_plots.png'
	plt.savefig(save_path, dpi=150, bbox_inches='tight')
	plt.close()

	if verbose:
		print(f"   ✓ Saved: {save_path.name}")


def main():
	"""Main function"""
	parser = argparse.ArgumentParser(
		description='Compare Multiple Experiments',
		formatter_class=argparse.RawDescriptionHelpFormatter,
		epilog="""
Examples:
  # Compare training experiments
  python compare_experiments.py --experiments trained_models

  # Compare evaluations
  python compare_experiments.py --evaluations evaluations

  # Compare both
  python compare_experiments.py --experiments trained_models --evaluations evaluations

  # Save to custom directory
  python compare_experiments.py --experiments trained_models --output ./comparison_results
        """
	)

	parser.add_argument('--experiments', type=str, default=None,
						help='Directory containing training experiments')
	parser.add_argument('--evaluations', type=str, default=None,
						help='Directory containing evaluation results')
	parser.add_argument('--output', type=str, default='./comparisons',
						help='Output directory (default: ./comparisons)')
	parser.add_argument('--quiet', action='store_true',
						help='Suppress verbose output')

	args = parser.parse_args()

	if args.experiments is None and args.evaluations is None:
		print("❌ Error: Please specify --experiments and/or --evaluations")
		return 1

	verbose = not args.quiet
	output_dir = Path(args.output)
	output_dir.mkdir(parents=True, exist_ok=True)

	try:
		if verbose:
			print_banner("🔍 COMPARING EXPERIMENTS", '=')

		# Compare training experiments
		if args.experiments:
			experiments_dir = Path(args.experiments)
			if not experiments_dir.exists():
				print(f"❌ Error: Experiments directory not found: {experiments_dir}")
				return 1

			configs = load_experiment_configs(experiments_dir)

			if len(configs) == 0:
				print(f"⚠️  Warning: No experiments found in {experiments_dir}")
			else:
				if verbose:
					print(f"\nFound {len(configs)} training experiment(s)")

				train_df = compare_training_experiments(configs, output_dir, verbose)

		# Compare evaluations
		if args.evaluations:
			evaluations_dir = Path(args.evaluations)
			if not evaluations_dir.exists():
				print(f"❌ Error: Evaluations directory not found: {evaluations_dir}")
				return 1

			results = load_evaluation_results(evaluations_dir)

			if len(results) == 0:
				print(f"⚠️  Warning: No evaluations found in {evaluations_dir}")
			else:
				if verbose:
					print(f"\nFound {len(results)} evaluation(s)")

				eval_df = compare_evaluations(results, output_dir, verbose)

		if verbose:
			print_banner("✅ COMPARISON COMPLETED", '=')
			print(f"📁 Results saved to: {output_dir}")
			print(f"\nGenerated files:")
			if args.experiments:
				print(f"   • training_comparison.csv")
				print(f"   • training_comparison_plots.png")
			if args.evaluations:
				print(f"   • evaluation_comparison.csv")
				print(f"   • evaluation_comparison_plots.png")
			print("=" * 80 + "\n")

		return 0

	except Exception as e:
		logger.error(f"Comparison failed: {str(e)}", exc_info=True)
		print(f"\n❌ Comparison failed: {str(e)}")
		return 1


if __name__ == "__main__":
	import sys

	sys.exit(main())