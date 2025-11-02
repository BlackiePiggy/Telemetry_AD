"""
Preprocessing and Feature Engineering Script
Process smoothed data and create feature matrices for model training
"""

import numpy as np
import pandas as pd
from pathlib import Path
import argparse
import logging
import json
from typing import Optional, List, Dict
from datetime import datetime
from sklearn.preprocessing import StandardScaler
import pickle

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


class FeatureConfig:
	"""Feature configuration for ablation studies"""

	def __init__(self):
		# Statistical feature types
		self.statistical_features = {
			'mean': True,
			'std': True,
			'min': True,
			'max': True,
			'median': True,
			'q25': True,
			'q75': True,
			'skewness': True,
			'kurtosis': True,
			'range': True,
			'iqr': True,
		}

		# Window sizes for rolling statistics
		self.windows = [10, 30, 60]

		# Derivative features
		self.include_derivatives = True
		self.derivative_order = 1

		# Cross-channel features
		self.include_cross_features = False

	def to_dict(self):
		"""Convert config to dictionary"""
		return {
			'statistical_features': self.statistical_features,
			'windows': self.windows,
			'include_derivatives': self.include_derivatives,
			'derivative_order': self.derivative_order,
			'include_cross_features': self.include_cross_features
		}

	def from_dict(self, config_dict: dict):
		"""Load config from dictionary"""
		self.statistical_features = config_dict.get('statistical_features', self.statistical_features)
		self.windows = config_dict.get('windows', self.windows)
		self.include_derivatives = config_dict.get('include_derivatives', self.include_derivatives)
		self.derivative_order = config_dict.get('derivative_order', self.derivative_order)
		self.include_cross_features = config_dict.get('include_cross_features', self.include_cross_features)
		return self

	def save(self, path: Path):
		"""Save config to JSON file"""
		with open(path, 'w') as f:
			json.dump(self.to_dict(), f, indent=2)
		logger.info(f"Saved feature config to {path}")

	@classmethod
	def load(cls, path: Path):
		"""Load config from JSON file"""
		with open(path, 'r') as f:
			config_dict = json.load(f)
		config = cls()
		config.from_dict(config_dict)
		logger.info(f"Loaded feature config from {path}")
		return config


class FeatureEngineer:
	"""Feature engineering for time series data"""

	def __init__(self, config: Optional[FeatureConfig] = None):
		"""
		Initialize feature engineer

		Args:
			config: Feature configuration object
		"""
		self.config = config if config is not None else FeatureConfig()
		logger.info(f"Initialized FeatureEngineer with {len(self.config.windows)} windows")

	def compute_rolling_features(self, signal: np.ndarray, window: int) -> Dict[str, np.ndarray]:
		"""
		Compute rolling statistical features for a single window size

		Args:
			signal: Input signal array
			window: Window size

		Returns:
			Dictionary of feature arrays
		"""
		features = {}

		# Use pandas for efficient rolling computation
		series = pd.Series(signal)
		rolling = series.rolling(window=window, min_periods=1)

		if self.config.statistical_features.get('mean', False):
			features['mean'] = rolling.mean().values

		if self.config.statistical_features.get('std', False):
			features['std'] = rolling.std().values

		if self.config.statistical_features.get('min', False):
			features['min'] = rolling.min().values

		if self.config.statistical_features.get('max', False):
			features['max'] = rolling.max().values

		if self.config.statistical_features.get('median', False):
			features['median'] = rolling.median().values

		if self.config.statistical_features.get('q25', False):
			features['q25'] = rolling.quantile(0.25).values

		if self.config.statistical_features.get('q75', False):
			features['q75'] = rolling.quantile(0.75).values

		if self.config.statistical_features.get('skewness', False):
			features['skewness'] = rolling.skew().values

		if self.config.statistical_features.get('kurtosis', False):
			features['kurtosis'] = rolling.kurt().values

		if self.config.statistical_features.get('range', False):
			features['range'] = rolling.max().values - rolling.min().values

		if self.config.statistical_features.get('iqr', False):
			features['iqr'] = rolling.quantile(0.75).values - rolling.quantile(0.25).values

		return features

	def compute_derivatives(self, signal: np.ndarray, order: int = 1) -> np.ndarray:
		"""
		Compute derivatives of signal

		Args:
			signal: Input signal
			order: Derivative order (1 or 2)

		Returns:
			Derivative array
		"""
		if order == 1:
			derivative = np.gradient(signal)
		elif order == 2:
			first_derivative = np.gradient(signal)
			derivative = np.gradient(first_derivative)
		else:
			raise ValueError(f"Derivative order {order} not supported")

		return derivative

	def create_feature_matrix(self,
							  df: pd.DataFrame,
							  channel_cols: List[str]) -> tuple:
		"""
		Create feature matrix from smoothed data

		Args:
			df: DataFrame with smoothed channel data
			channel_cols: List of channel column names

		Returns:
			(feature_df, feature_names)
		"""
		logger.info(f"Creating feature matrix from {len(channel_cols)} channels...")

		feature_dfs = [df[['timestamp']].copy()]
		feature_names = []

		# Process each channel
		for channel in channel_cols:
			if channel not in df.columns:
				logger.warning(f"Channel {channel} not found in DataFrame")
				continue

			signal = df[channel].values

			# Add raw signal as feature
			feature_dfs.append(pd.DataFrame({f'{channel}_raw': signal}))
			feature_names.append(f'{channel}_raw')

			# Derivatives
			if self.config.include_derivatives:
				for order in range(1, self.config.derivative_order + 1):
					derivative = self.compute_derivatives(signal, order)
					col_name = f'{channel}_derivative_{order}'
					feature_dfs.append(pd.DataFrame({col_name: derivative}))
					feature_names.append(col_name)

			# Rolling features for each window
			for window in self.config.windows:
				rolling_features = self.compute_rolling_features(signal, window)

				for feat_name, feat_values in rolling_features.items():
					col_name = f'{channel}_{feat_name}_w{window}'
					feature_dfs.append(pd.DataFrame({col_name: feat_values}))
					feature_names.append(col_name)

		# Cross-channel features (if enabled)
		if self.config.include_cross_features and len(channel_cols) > 1:
			logger.info("Computing cross-channel features...")

			for i, ch1 in enumerate(channel_cols):
				for j, ch2 in enumerate(channel_cols):
					if i >= j or ch1 not in df.columns or ch2 not in df.columns:
						continue

					sig1 = df[ch1].values
					sig2 = df[ch2].values

					# Ratio
					ratio = np.divide(sig1, sig2, where=sig2 != 0, out=np.ones_like(sig1))
					col_name = f'{ch1}_div_{ch2}'
					feature_dfs.append(pd.DataFrame({col_name: ratio}))
					feature_names.append(col_name)

					# Difference
					diff = sig1 - sig2
					col_name = f'{ch1}_minus_{ch2}'
					feature_dfs.append(pd.DataFrame({col_name: diff}))
					feature_names.append(col_name)

		# Combine all features
		feature_df = pd.concat(feature_dfs, axis=1)

		logger.info(f"Created feature matrix: {feature_df.shape}")
		logger.info(f"Total features: {len(feature_names)}")

		return feature_df, feature_names


class DataPreprocessor:
	"""Data preprocessing for model training"""

	def __init__(self, verbose: bool = True):
		self.verbose = verbose
		self.scaler = None

	def prepare_for_training(self,
							 feature_df: pd.DataFrame,
							 feature_names: List[str],
							 normalize: bool = True) -> tuple:
		"""
		Prepare features for model training

		Args:
			feature_df: Feature DataFrame
			feature_names: List of feature column names
			normalize: Whether to normalize features

		Returns:
			(data_array, timestamps, scaler)
		"""
		if self.verbose:
			print(f"\n   Preparing data for training...")

		# Extract timestamps
		timestamps = feature_df['timestamp'].values

		# Extract feature data
		data = feature_df[feature_names].values

		if self.verbose:
			print(f"      • Original shape: {data.shape}")
			print(f"      • NaN values: {np.isnan(data).sum():,}")

		# Handle NaN and infinite values
		data = np.nan_to_num(data, nan=0.0, posinf=1e10, neginf=-1e10)

		# Normalization
		if normalize:
			if self.scaler is None:
				self.scaler = StandardScaler()
				data_normalized = self.scaler.fit_transform(data)
				if self.verbose:
					print(f"      • Fitted new scaler")
			else:
				data_normalized = self.scaler.transform(data)
				if self.verbose:
					print(f"      • Used existing scaler")

			if self.verbose:
				print(f"      • Normalized range: [{data_normalized.min():.3f}, {data_normalized.max():.3f}]")

			return data_normalized, timestamps, self.scaler
		else:
			return data, timestamps, None

	def save_scaler(self, path: Path):
		"""Save fitted scaler"""
		if self.scaler is None:
			logger.warning("No scaler to save")
			return

		with open(path, 'wb') as f:
			pickle.dump(self.scaler, f)
		logger.info(f"Saved scaler to {path}")

	def load_scaler(self, path: Path):
		"""Load fitted scaler"""
		with open(path, 'rb') as f:
			self.scaler = pickle.load(f)
		logger.info(f"Loaded scaler from {path}")


def process_dataset(input_file: Path,
					output_dir: Path,
					dataset_name: str,
					feature_config: FeatureConfig,
					fit_scaler: bool = False,
					scaler_path: Optional[Path] = None,
					verbose: bool = True) -> dict:
	"""
	Process a single dataset (train or test)

	Args:
		input_file: Path to smoothed data CSV
		output_dir: Output directory
		dataset_name: Name of dataset (e.g., 'train', 'test_normal')
		feature_config: Feature configuration
		fit_scaler: Whether to fit a new scaler (True for train, False for test)
		scaler_path: Path to scaler file (load if not fitting)
		verbose: Verbose output

	Returns:
		Dictionary with processing results
	"""
	if verbose:
		print_banner(f"PROCESSING {dataset_name.upper()}", '─')

	# Load smoothed data
	if verbose:
		print(f"   Loading data from: {input_file}")

	df = pd.read_csv(input_file, parse_dates=['timestamp'])

	if verbose:
		print(f"      ✓ Loaded {len(df):,} samples")
		print(f"      ✓ Columns: {df.columns.tolist()}")

	# Identify channel columns (smoothed versions)
	channel_cols = [col for col in df.columns if col.startswith('Channel_') and '_smoothed' in col]

	if not channel_cols:
		# Fallback to raw channels if no smoothed columns
		channel_cols = [col for col in df.columns if col.startswith('Channel_')
						and not any(x in col for x in ['_smoothed', '_raw'])]

	if verbose:
		print(f"      ✓ Identified {len(channel_cols)} channels:")
		for ch in channel_cols:
			print(f"         • {ch}")

	# Feature engineering
	if verbose:
		print(f"\n   Extracting features...")

	engineer = FeatureEngineer(config=feature_config)
	feature_df, feature_names = engineer.create_feature_matrix(df, channel_cols)

	if verbose:
		print(f"      ✓ Feature matrix: {feature_df.shape}")
		print(f"      ✓ Total features: {len(feature_names)}")

	# Prepare for training
	preprocessor = DataPreprocessor(verbose=verbose)

	# Load scaler if needed
	if not fit_scaler and scaler_path and scaler_path.exists():
		preprocessor.load_scaler(scaler_path)

	data_normalized, timestamps, scaler = preprocessor.prepare_for_training(
		feature_df, feature_names, normalize=True
	)

	# Save scaler if fitted
	if fit_scaler and scaler:
		scaler_save_path = output_dir / 'scaler.pkl'
		preprocessor.save_scaler(scaler_save_path)

	# Save feature matrix (with timestamps)
	feature_output_path = output_dir / f'{dataset_name}_features.csv'
	feature_df.to_csv(feature_output_path, index=False)
	if verbose:
		print(f"\n   💾 Saved feature matrix to: {feature_output_path}")

	# Save normalized data (as numpy array)
	data_output_path = output_dir / f'{dataset_name}_normalized.npz'
	np.savez_compressed(
		data_output_path,
		data=data_normalized,
		timestamps=timestamps,
		feature_names=feature_names
	)
	if verbose:
		print(f"   💾 Saved normalized data to: {data_output_path}")

	# Save feature names
	feature_names_path = output_dir / f'{dataset_name}_feature_names.txt'
	with open(feature_names_path, 'w') as f:
		for name in feature_names:
			f.write(f"{name}\n")
	if verbose:
		print(f"   💾 Saved feature names to: {feature_names_path}")

	# Create summary
	summary = {
		'dataset_name': dataset_name,
		'n_samples': len(df),
		'n_channels': len(channel_cols),
		'n_features': len(feature_names),
		'feature_matrix_shape': feature_df.shape,
		'normalized_data_shape': data_normalized.shape,
		'data_range': {
			'min': float(data_normalized.min()),
			'max': float(data_normalized.max()),
			'mean': float(data_normalized.mean()),
			'std': float(data_normalized.std())
		},
		'channel_cols': channel_cols,
		'feature_names': feature_names
	}

	# Save summary
	summary_path = output_dir / f'{dataset_name}_summary.json'
	with open(summary_path, 'w') as f:
		json.dump(summary, f, indent=2)
	if verbose:
		print(f"   💾 Saved summary to: {summary_path}")

	return summary


def main():
	"""Main function"""
	parser = argparse.ArgumentParser(
		description='Preprocessing and Feature Engineering for Model Training',
		formatter_class=argparse.RawDescriptionHelpFormatter,
		epilog="""
Examples:
  # Process training data (fits scaler)
  python preprocess_and_features.py --input data/train_normal_data_smoothed.csv --output processed_data --name train --fit-scaler

  # Process test data (uses fitted scaler)
  python preprocess_and_features.py --input data/test_decline_data_smoothed.csv --output processed_data --name test_decline --scaler processed_data/scaler.pkl

  # Custom feature configuration
  python preprocess_and_features.py --input data/train_normal_data_smoothed.csv --output processed_data --name train --fit-scaler --windows 10 30 60 120 --no-derivatives

  # Load feature config from file
  python preprocess_and_features.py --input data/train_normal_data_smoothed.csv --output processed_data --name train --feature-config my_config.json
        """
	)

	# Input/Output
	parser.add_argument('--input', type=str, required=True,
						help='Input smoothed data CSV file')
	parser.add_argument('--output', type=str, required=True,
						help='Output directory')
	parser.add_argument('--name', type=str, required=True,
						help='Dataset name (e.g., train, test_normal)')

	# Scaler
	parser.add_argument('--fit-scaler', action='store_true',
						help='Fit a new scaler (use for training data)')
	parser.add_argument('--scaler', type=str, default=None,
						help='Path to fitted scaler (use for test data)')

	# Feature configuration
	parser.add_argument('--feature-config', type=str, default=None,
						help='Path to feature config JSON file')
	parser.add_argument('--save-config', type=str, default=None,
						help='Save feature config to file')

	# Feature options (override config file)
	parser.add_argument('--windows', nargs='+', type=int, default=None,
						help='Window sizes for rolling features')
	parser.add_argument('--no-derivatives', action='store_true',
						help='Disable derivative features')
	parser.add_argument('--cross-features', action='store_true',
						help='Enable cross-channel features')

	# Statistical features (enable/disable specific ones)
	parser.add_argument('--disable-features', nargs='+',
						choices=['mean', 'std', 'min', 'max', 'median',
								 'q25', 'q75', 'skewness', 'kurtosis', 'range', 'iqr'],
						default=[],
						help='Disable specific statistical features')

	parser.add_argument('--quiet', action='store_true',
						help='Suppress verbose output')

	args = parser.parse_args()

	verbose = not args.quiet

	try:
		# Setup output directory
		output_dir = Path(args.output)
		output_dir.mkdir(parents=True, exist_ok=True)

		# Load or create feature config
		if args.feature_config:
			feature_config = FeatureConfig.load(Path(args.feature_config))
		else:
			feature_config = FeatureConfig()

		# Apply command line overrides
		if args.windows:
			feature_config.windows = args.windows

		if args.no_derivatives:
			feature_config.include_derivatives = False

		if args.cross_features:
			feature_config.include_cross_features = True

		# Disable specific features
		for feat in args.disable_features:
			feature_config.statistical_features[feat] = False

		# Save config if requested
		if args.save_config:
			feature_config.save(Path(args.save_config))

		# Save config to output directory
		config_output_path = output_dir / f'{args.name}_feature_config.json'
		feature_config.save(config_output_path)

		# Process dataset
		scaler_path = Path(args.scaler) if args.scaler else None

		summary = process_dataset(
			input_file=Path(args.input),
			output_dir=output_dir,
			dataset_name=args.name,
			feature_config=feature_config,
			fit_scaler=args.fit_scaler,
			scaler_path=scaler_path,
			verbose=verbose
		)

		# Print summary
		if verbose:
			print_banner("✅ PROCESSING COMPLETED", '=')
			print(f"📊 Summary:")
			print(f"   Dataset:          {summary['dataset_name']}")
			print(f"   Samples:          {summary['n_samples']:,}")
			print(f"   Channels:         {summary['n_channels']}")
			print(f"   Features:         {summary['n_features']}")
			print(f"   Matrix shape:     {summary['feature_matrix_shape']}")
			print(f"   Normalized range: [{summary['data_range']['min']:.3f}, {summary['data_range']['max']:.3f}]")
			print(f"\n💾 Outputs:")
			print(f"   Directory:        {output_dir}")
			print(f"   Feature matrix:   {args.name}_features.csv")
			print(f"   Normalized data:  {args.name}_normalized.npz")
			print(f"   Feature names:    {args.name}_feature_names.txt")
			print(f"   Summary:          {args.name}_summary.json")
			print(f"   Config:           {args.name}_feature_config.json")
			if args.fit_scaler:
				print(f"   Scaler:           scaler.pkl")
			print("=" * 80 + "\n")

		return 0

	except Exception as e:
		logger.error(f"Processing failed: {str(e)}", exc_info=True)
		print(f"\n❌ Processing failed: {str(e)}")
		return 1


if __name__ == "__main__":
	import sys

	sys.exit(main())