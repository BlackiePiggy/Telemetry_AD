"""
Model Training Script
Train anomaly detection models on preprocessed data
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

# Setup logging
logging.basicConfig(
	level=logging.INFO,
	format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

from config import *
from model import create_model
from trainer import EnhancedModelTrainer


def print_banner(text: str, char: str = '='):
	"""Print a banner"""
	print(f"\n{char * 80}")
	print(f"  {text}")
	print(f"{char * 80}\n")


def plot_training_history(train_losses, val_losses, save_path, verbose=True):
	"""Plot training history"""
	fig, axes = plt.subplots(1, 2, figsize=(14, 5))

	# Loss curves
	ax1 = axes[0]
	epochs = range(1, len(train_losses) + 1)
	ax1.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
	ax1.plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)
	ax1.set_xlabel('Epoch', fontsize=11, fontweight='bold')
	ax1.set_ylabel('Loss', fontsize=11, fontweight='bold')
	ax1.set_title('Training and Validation Loss', fontsize=12, fontweight='bold')
	ax1.legend(loc='upper right', fontsize=10)
	ax1.grid(True, alpha=0.3)

	# Mark best epoch
	best_epoch = np.argmin(val_losses) + 1
	best_val_loss = np.min(val_losses)
	ax1.axvline(x=best_epoch, color='green', linestyle='--',
				linewidth=1.5, alpha=0.7, label=f'Best Epoch ({best_epoch})')
	ax1.plot(best_epoch, best_val_loss, 'g*', markersize=15,
			 label=f'Best Val Loss: {best_val_loss:.6f}')
	ax1.legend(loc='upper right', fontsize=9)

	# Loss difference (overfitting indicator)
	ax2 = axes[1]
	loss_diff = np.array(val_losses) - np.array(train_losses)
	ax2.plot(epochs, loss_diff, 'purple', linewidth=2)
	ax2.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
	ax2.set_xlabel('Epoch', fontsize=11, fontweight='bold')
	ax2.set_ylabel('Validation - Training Loss', fontsize=11, fontweight='bold')
	ax2.set_title('Overfitting Indicator', fontsize=12, fontweight='bold')
	ax2.grid(True, alpha=0.3)
	ax2.fill_between(epochs, 0, loss_diff, where=(loss_diff > 0),
					 alpha=0.3, color='red', label='Overfitting')
	ax2.fill_between(epochs, 0, loss_diff, where=(loss_diff <= 0),
					 alpha=0.3, color='green', label='Good Fit')
	ax2.legend(loc='best', fontsize=9)

	plt.tight_layout()
	plt.savefig(save_path, dpi=150, bbox_inches='tight')
	plt.close()

	if verbose:
		print(f"   ✓ Saved training history plot: {save_path}")


def train_model(data_path: Path,
				output_dir: Path,
				experiment_name: str,
				model_type: str = 'LSTM',
				seq_length: int = 100,
				batch_size: int = 64,
				epochs: int = 50,
				learning_rate: float = 0.001,
				early_stopping_patience: int = 15,
				use_segment_boundaries: bool = True,
				train_val_split: float = 0.8,
				random_seed: int = 42,
				verbose: bool = True):
	"""
	Train an anomaly detection model

	Args:
		data_path: Path to normalized training data (.npz file)
		output_dir: Output directory for models and logs
		experiment_name: Name of the experiment
		model_type: Type of model ('LSTM', 'TCN', 'GRU')
		seq_length: Sequence length for time series
		batch_size: Batch size
		epochs: Number of training epochs
		learning_rate: Learning rate
		early_stopping_patience: Patience for early stopping
		use_segment_boundaries: Whether to respect segment boundaries
		train_val_split: Train/validation split ratio
		random_seed: Random seed for reproducibility
		verbose: Verbose output

	Returns:
		Dictionary with training results
	"""

	if verbose:
		print_banner(f"TRAINING MODEL: {experiment_name}", '=')
		print(f"Configuration:")
		print(f"   Model Type:          {model_type}")
		print(f"   Data:                {data_path}")
		print(f"   Sequence Length:     {seq_length}")
		print(f"   Batch Size:          {batch_size}")
		print(f"   Epochs:              {epochs}")
		print(f"   Learning Rate:       {learning_rate}")
		print(f"   Early Stopping:      {early_stopping_patience} epochs")
		print(f"   Train/Val Split:     {train_val_split:.0%}/{1 - train_val_split:.0%}")

	# Create output directories
	output_dir = Path(output_dir)
	exp_dir = output_dir / experiment_name
	model_dir = exp_dir / 'models'
	log_dir = exp_dir / 'logs'
	fig_dir = exp_dir / 'figures'

	for d in [exp_dir, model_dir, log_dir, fig_dir]:
		d.mkdir(parents=True, exist_ok=True)

	# Load data
	if verbose:
		print(f"\n{'─' * 80}")
		print("Loading Data...")
		print(f"{'─' * 80}")

	data = np.load(data_path)
	X = data['data']
	timestamps = data['timestamps']
	feature_names = data['feature_names']

	if verbose:
		print(f"   ✓ Data shape:        {X.shape}")
		print(f"   ✓ Features:          {len(feature_names)}")
		print(f"   ✓ Samples:           {len(X):,}")
		print(f"   ✓ Data range:        [{X.min():.3f}, {X.max():.3f}]")

	# Load segment boundaries if available
	segment_boundaries = None
	if use_segment_boundaries:
		# Try to load from summary file
		summary_path = data_path.parent / f"{data_path.stem.replace('_normalized', '_summary')}.json"
		if summary_path.exists():
			with open(summary_path, 'r') as f:
				summary = json.load(f)
			# Check if segment info exists
			# Note: This would need to be saved during preprocessing
			# For now, we'll skip this
			if verbose:
				print(f"   ℹ  Segment boundaries not available")

	# Setup device
	device = 'cuda' if torch.cuda.is_available() and USE_GPU else 'cpu'

	if verbose:
		print(f"\n{'─' * 80}")
		print("Setting Up Model...")
		print(f"{'─' * 80}")
		print(f"   Device:              {device}")

	# Create model
	n_features = X.shape[1]

	if model_type == 'TCN':
		config = TCN_CONFIG.copy()
		config['input_channels'] = n_features
		model = create_model(model_type, n_features, config)
	else:  # LSTM or GRU
		config = LSTM_CONFIG.copy()
		model = create_model(model_type, n_features, config)

	if verbose:
		# Count parameters
		n_params = sum(p.numel() for p in model.parameters())
		n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
		print(f"   Model:               {model_type}")
		print(f"   Total Parameters:    {n_params:,}")
		print(f"   Trainable Params:    {n_trainable:,}")

	# Create trainer
	trainer = EnhancedModelTrainer(model, device, verbose=verbose)

	# Prepare data
	if verbose:
		print(f"\n{'─' * 80}")
		print("Preparing Data Loaders...")
		print(f"{'─' * 80}")

	train_loader, val_loader = trainer.prepare_data(
		X,
		seq_length=seq_length,
		batch_size=batch_size,
		train_split=train_val_split,
		segment_boundaries=segment_boundaries,
	)

	if verbose:
		print(f"   ✓ Training batches:  {len(train_loader)}")
		print(f"   ✓ Validation batches: {len(val_loader)}")

	# Train model
	if verbose:
		print(f"\n{'─' * 80}")
		print("Training Model...")
		print(f"{'─' * 80}")

	start_time = datetime.now()

	# Update training config
	training_config = {
		'learning_rate': learning_rate,
	}

	history = trainer.train(
		train_loader,
		val_loader,
		epochs=epochs,
		model_type=model_type,
		save_path=model_dir / f'{model_type}_best.pth',
		learning_rate=learning_rate  # 显式传递
	)

	training_time = datetime.now() - start_time

	# Save final model
	final_model_path = model_dir / f'{model_type}_final.pth'
	torch.save(model.state_dict(), final_model_path)

	if verbose:
		print(f"\n{'─' * 80}")
		print("Training Completed!")
		print(f"{'─' * 80}")
		print(f"   Time elapsed:        {str(training_time).split('.')[0]}")
		print(f"   Final epoch:         {history['final_epoch']}/{epochs}")
		print(f"   Best epoch:          {history['best_epoch']}")
		print(f"   Best val loss:       {history['best_val_loss']:.6f}")
		print(f"   Final train loss:    {history['train_losses'][-1]:.6f}")
		print(f"   Final val loss:      {history['val_losses'][-1]:.6f}")

	# Plot training history
	if verbose:
		print(f"\n{'─' * 80}")
		print("Creating Visualizations...")
		print(f"{'─' * 80}")

	plot_training_history(
		history['train_losses'],
		history['val_losses'],
		fig_dir / 'training_history.png',
		verbose=verbose
	)

	# Save training history
	history_path = log_dir / 'training_history.json'
	history_to_save = {
		'train_losses': [float(x) for x in history['train_losses']],
		'val_losses': [float(x) for x in history['val_losses']],
		'best_epoch': int(history['best_epoch']),
		'best_val_loss': float(history['best_val_loss']),
		'final_epoch': int(history['final_epoch'])
	}
	with open(history_path, 'w') as f:
		json.dump(history_to_save, f, indent=2)

	if verbose:
		print(f"   ✓ Saved training history: {history_path.name}")

	# Save experiment configuration
	config_path = exp_dir / 'experiment_config.json'
	exp_config = {
		'experiment_name': experiment_name,
		'timestamp': datetime.now().isoformat(),
		'data': {
			'data_path': str(data_path),
			'n_samples': int(len(X)),
			'n_features': int(n_features),
			'feature_names': list(feature_names)
		},
		'model': {
			'type': model_type,
			'n_parameters': int(n_params),
			'n_trainable_parameters': int(n_trainable),
			'config': config
		},
		'training': {
			'seq_length': seq_length,
			'batch_size': batch_size,
			'epochs': epochs,
			'learning_rate': learning_rate,
			'early_stopping_patience': early_stopping_patience,
			'train_val_split': train_val_split,
			'random_seed': random_seed,
			'use_segment_boundaries': use_segment_boundaries
		},
		'results': {
			'best_epoch': int(history['best_epoch']),
			'best_val_loss': float(history['best_val_loss']),
			'final_train_loss': float(history['train_losses'][-1]),
			'final_val_loss': float(history['val_losses'][-1]),
			'training_time_seconds': training_time.total_seconds()
		},
		'outputs': {
			'best_model': str(model_dir / f'{model_type}_best.pth'),
			'final_model': str(final_model_path),
			'training_history': str(history_path),
			'training_plot': str(fig_dir / 'training_history.png')
		}
	}

	with open(config_path, 'w') as f:
		json.dump(exp_config, f, indent=2)

	if verbose:
		print(f"   ✓ Saved experiment config: {config_path.name}")

	# Print summary
	if verbose:
		print_banner("✅ TRAINING SUMMARY", '=')
		print(f"Experiment:          {experiment_name}")
		print(f"Model:               {model_type}")
		print(f"Best Validation Loss: {history['best_val_loss']:.6f}")
		print(f"Training Time:       {str(training_time).split('.')[0]}")
		print(f"\n💾 Outputs:")
		print(f"   Directory:        {exp_dir}")
		print(f"   Best Model:       {model_dir / f'{model_type}_best.pth'}")
		print(f"   Final Model:      {final_model_path}")
		print(f"   History Plot:     {fig_dir / 'training_history.png'}")
		print(f"   Config:           {config_path}")
		print("=" * 80 + "\n")

	return {
		'model': model,
		'history': history,
		'config': exp_config,
		'paths': {
			'experiment_dir': exp_dir,
			'best_model': model_dir / f'{model_type}_best.pth',
			'final_model': final_model_path,
			'config': config_path
		}
	}


def main():
	"""Main function"""
	parser = argparse.ArgumentParser(
		description='Train Anomaly Detection Models',
		formatter_class=argparse.RawDescriptionHelpFormatter,
		epilog="""
Examples:
  # Basic training
  python train_model.py --data processed_data/train_normalized.npz --experiment baseline

  # Custom hyperparameters
  python train_model.py --data processed_data/train_normalized.npz --experiment exp1 \\
    --model LSTM --epochs 100 --batch-size 128 --lr 0.0001

  # Different model types
  python train_model.py --data processed_data/train_normalized.npz --experiment tcn_model --model TCN
  python train_model.py --data processed_data/train_normalized.npz --experiment gru_model --model GRU

  # Ablation study - different sequence lengths
  python train_model.py --data processed_data/train_normalized.npz --experiment seq50 --seq-length 50
  python train_model.py --data processed_data/train_normalized.npz --experiment seq100 --seq-length 100
  python train_model.py --data processed_data/train_normalized.npz --experiment seq200 --seq-length 200
        """
	)

	# Required arguments
	parser.add_argument('--data', type=str, required=True,
						help='Path to normalized training data (.npz file)')
	parser.add_argument('--experiment', type=str, required=True,
						help='Experiment name (creates subdirectory in output-dir)')

	# Model configuration
	parser.add_argument('--model', type=str, default='LSTM',
						choices=['LSTM', 'TCN', 'GRU'],
						help='Model type (default: LSTM)')
	parser.add_argument('--seq-length', type=int, default=100,
						help='Sequence length (default: 100)')

	# Training hyperparameters
	parser.add_argument('--batch-size', type=int, default=64,
						help='Batch size (default: 64)')
	parser.add_argument('--epochs', type=int, default=50,
						help='Number of training epochs (default: 50)')
	parser.add_argument('--lr', type=float, default=0.001,
						help='Learning rate (default: 0.001)')
	parser.add_argument('--patience', type=int, default=15,
						help='Early stopping patience (default: 15)')

	# Data configuration
	parser.add_argument('--train-split', type=float, default=0.8,
						help='Train/validation split ratio (default: 0.8)')
	parser.add_argument('--no-segment-boundaries', action='store_true',
						help='Ignore segment boundaries when creating sequences')
	parser.add_argument('--seed', type=int, default=42,
						help='Random seed (default: 42)')

	# Output
	parser.add_argument('--output-dir', type=str, default='./trained_models',
						help='Output directory (default: ./trained_models)')
	parser.add_argument('--quiet', action='store_true',
						help='Suppress verbose output')

	args = parser.parse_args()

	# Validate inputs
	data_path = Path(args.data)
	if not data_path.exists():
		print(f"❌ Error: Data file not found: {data_path}")
		return 1

	if not data_path.suffix == '.npz':
		print(f"❌ Error: Data file must be .npz format")
		return 1

	verbose = not args.quiet

	try:
		result = train_model(
			data_path=data_path,
			output_dir=Path(args.output_dir),
			experiment_name=args.experiment,
			model_type=args.model,
			seq_length=args.seq_length,
			batch_size=args.batch_size,
			epochs=args.epochs,
			learning_rate=args.lr,
			early_stopping_patience=args.patience,
			use_segment_boundaries=not args.no_segment_boundaries,
			train_val_split=args.train_split,
			random_seed=args.seed,
			verbose=verbose
		)

		if verbose:
			print("✅ Training completed successfully!")
			print(f"\nNext steps:")
			print(
				f"  1. Evaluate model: python evaluate_model.py --model {result['paths']['best_model']} --test-data <test_data.npz>")
			print(f"  2. Compare experiments: python compare_experiments.py --experiments {args.output_dir}")

		return 0

	except Exception as e:
		logger.error(f"Training failed: {str(e)}", exc_info=True)
		print(f"\n❌ Training failed: {str(e)}")
		return 1


if __name__ == "__main__":
	import sys

	sys.exit(main())