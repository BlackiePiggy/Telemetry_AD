"""
Main Pipeline Script with Caching Support
Orchestrates the complete anomaly detection workflow with intelligent caching
"""

import numpy as np
import pandas as pd
import torch
from pathlib import Path
import logging
import json
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import pickle
import os

from config import *
from data_loader import TelemetryDataLoader
from preprocessor import TimeSeriesPreprocessor
from feature_engineer import FeatureEngineer
from model import create_model
from trainer import EnhancedModelTrainer  # 修改: 使用EnhancedModelTrainer
from anomaly_detector import AnomalyDetector
from visualizer import Visualizer

# Setup logging
logging.basicConfig(
    level=LOG_LEVEL,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class AnomalyDetectionPipeline:
    """
    Complete pipeline for anomaly detection in satellite telemetry data
    with intelligent caching support
    """
    
    def __init__(self, satellite_id: str = 'm7', model_type: str = MODEL_TYPE, 
                 force_rerun: bool = False, verbose: bool = True):
        """
        Initialize pipeline
        
        Args:
            satellite_id: Satellite to analyze
            model_type: Model type ('TCN', 'LSTM', 'GRU')
            force_rerun: If True, skip all caches and rerun everything
            verbose: If True, show detailed progress
        """
        self.satellite_id = satellite_id
        self.model_type = model_type
        self.force_rerun = force_rerun
        self.verbose = verbose  # 新增: verbose参数
        self.device = 'cuda' if torch.cuda.is_available() and USE_GPU else 'cpu'

        # 更快的 cuDNN 配置(固定形状时有效)
        if self.device == 'cuda':
            torch.backends.cudnn.benchmark = True
        
        # Initialize components
        self.loader = TelemetryDataLoader(TRAIN_DIR)
        self.preprocessor = TimeSeriesPreprocessor()
        self.engineer = FeatureEngineer()
        self.visualizer = Visualizer()
        
        self.model = None
        self.trainer = None
        self.detector = None
        
        # Cache file paths
        self.cache_files = {
            'raw_data': PROCESSED_DIR / f"{satellite_id}_raw_data.pkl",
            'processed': PROCESSED_DIR / f"{satellite_id}_processed.csv",
            'features': PROCESSED_DIR / f"{satellite_id}_features.csv",
            'normalized': PROCESSED_DIR / f"{satellite_id}_normalized_data.npy",
            'scaler': PROCESSED_DIR / f"{satellite_id}_scaler.pkl",
            'model': MODEL_DIR / f"{satellite_id}_{model_type}_model.pth",
            'history': OUTPUT_DIR / f"{satellite_id}_training_history.json",
            'report': OUTPUT_DIR / f"{satellite_id}_anomaly_report.json",
            'anomalies': PROCESSED_DIR / f"{satellite_id}_anomalies.npy",
            'scores': PROCESSED_DIR / f"{satellite_id}_scores.npy"
        }
        
        logger.info(f"Initialized pipeline for satellite {satellite_id} using {model_type} model")
        logger.info(f"Device: {self.device}")
        logger.info(f"Force rerun: {'YES - All caches will be ignored' if force_rerun else 'NO - Will use cached results if available'}")
        logger.info(f"Verbose mode: {'ON' if verbose else 'OFF'}")
    
    def _cache_exists(self, cache_key: str) -> bool:
        """Check if cache file exists"""
        return self.cache_files[cache_key].exists() and not self.force_rerun
    
    def _log_cache_status(self, step_name: str, cache_key: str, using_cache: bool):
        """Log cache usage status"""
        if using_cache:
            logger.info(f"📦 {step_name}: Using cached results from {self.cache_files[cache_key].name}")
            if self.verbose:
                print(f"📦 {step_name}: Using cached results from {self.cache_files[cache_key].name}")
        else:
            logger.info(f"🔄 {step_name}: Running computation (no cache or force_rerun=True)")
            if self.verbose:
                print(f"🔄 {step_name}: Running computation")
    
    def step1_load_data(self) -> pd.DataFrame:
        """
        Step 1: Load data for the satellite
        
        Returns:
            Loaded DataFrame
        """
        if self.verbose:
            print("\n" + "="*80)
            print("STEP 1: LOADING DATA")
            print("="*80)
        
        logger.info("="*80)
        logger.info("STEP 1: LOADING DATA")
        logger.info("="*80)
        
        # Check cache
        if self._cache_exists('raw_data'):
            self._log_cache_status("Step 1", "raw_data", True)
            with open(self.cache_files['raw_data'], 'rb') as f:
                df_channels = pickle.load(f)
            logger.info(f"Loaded {len(df_channels)} rows from cache")
            if self.verbose:
                print(f"✓ Loaded {len(df_channels):,} rows from cache")
            return df_channels
        
        self._log_cache_status("Step 1", "raw_data", False)
        
        df = self.loader.load_by_satellite(self.satellite_id)
        
        if df.empty:
            raise ValueError(f"No data found for satellite {self.satellite_id}")
        
        # Extract key channels
        df_channels = self.loader.extract_channel_data(df, KEY_CHANNELS)
        
        # Get summary
        summary = self.loader.get_data_summary(df_channels)
        logger.info(f"Loaded data summary:")
        logger.info(f"  Total rows: {summary['total_rows']:,}")
        logger.info(f"  Date range: {summary['date_range']['start']} to {summary['date_range']['end']}")
        logger.info(f"  Duration: {summary['date_range']['duration_days']} days")
        logger.info(f"  Channels: {list(summary['channels'].keys())}")
        
        if self.verbose:
            print(f"\n📊 Data Summary:")
            print(f"   Total rows: {summary['total_rows']:,}")
            print(f"   Date range: {summary['date_range']['start']} to {summary['date_range']['end']}")
            print(f"   Duration: {summary['date_range']['duration_days']} days")
            print(f"   Channels: {len(summary['channels'])}")
        
        # Save to cache
        with open(self.cache_files['raw_data'], 'wb') as f:
            pickle.dump(df_channels, f)
        logger.info(f"💾 Cached raw data to {self.cache_files['raw_data'].name}")
        
        # Save raw data sample for inspection
        sample_file = PROCESSED_DIR / f"{self.satellite_id}_raw_sample.csv"
        df_channels.head(1000).to_csv(sample_file, index=False)
        logger.info(f"Saved data sample to {sample_file}")
        
        return df_channels
    
    def step2_preprocess(self, df: pd.DataFrame) -> Dict:
        """
        Step 2: Preprocess data (smoothing, gap detection)
        
        Args:
            df: Input DataFrame
            
        Returns:
            Preprocessing result dictionary
        """
        if self.verbose:
            print("\n" + "="*80)
            print("STEP 2: PREPROCESSING")
            print("="*80)
        
        logger.info("="*80)
        logger.info("STEP 2: PREPROCESSING")
        logger.info("="*80)
        
        # Check cache
        if self._cache_exists('processed'):
            self._log_cache_status("Step 2", "processed", True)
            df_processed = pd.read_csv(self.cache_files['processed'])
            df_processed['timestamp'] = pd.to_datetime(df_processed['timestamp'])
            result = {
                'processed': df_processed,
                'original': df,
                'metadata': {'num_segments': 1, 'cached': True}
            }
            logger.info(f"Loaded {len(df_processed)} processed rows from cache")
            if self.verbose:
                print(f"✓ Loaded {len(df_processed):,} processed rows from cache")
            return result
        
        self._log_cache_status("Step 2", "processed", False)
        
        # Run preprocessing pipeline
        result = self.preprocessor.preprocess_pipeline(
            df,
            apply_smoothing=True,
            apply_resampling=False,
            split_gaps=True
        )
        
        logger.info(f"Preprocessing results:")
        logger.info(f"  Original points: {len(result['original'])}")
        logger.info(f"  Processed points: {len(result['processed'])}")
        logger.info(f"  Number of segments: {result['metadata']['num_segments']}")
        
        if self.verbose:
            print(f"\n📊 Preprocessing Results:")
            print(f"   Original points: {len(result['original']):,}")
            print(f"   Processed points: {len(result['processed']):,}")
            print(f"   Segments: {result['metadata']['num_segments']}")
        
        # Visualize smoothing effect for first channel
        if len(KEY_CHANNELS) > 0:
            channel = KEY_CHANNELS[0]
            if channel in result['processed'].columns:
                smoothed_cols = {
                    w: result['processed'][f'{channel}_smooth_{w}'].values
                    for w in SMOOTHING_WINDOWS
                    if f'{channel}_smooth_{w}' in result['processed'].columns
                }
                
                self.visualizer.plot_smoothing_comparison(
                    result['processed']['timestamp'],
                    result['processed'][channel].values,
                    smoothed_cols,
                    channel,
                    filename=f"{self.satellite_id}_smoothing_comparison.png"
                )
        
        # Save to cache
        result['processed'].to_csv(self.cache_files['processed'], index=False)
        logger.info(f"💾 Cached processed data to {self.cache_files['processed'].name}")
        
        return result
    
    def step3_feature_engineering(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        """
        Step 3: Extract statistical features
        
        Args:
            df: Preprocessed DataFrame
            
        Returns:
            Tuple of (feature DataFrame, feature column names)
        """
        if self.verbose:
            print("\n" + "="*80)
            print("STEP 3: FEATURE ENGINEERING")
            print("="*80)
        
        logger.info("="*80)
        logger.info("STEP 3: FEATURE ENGINEERING")
        logger.info("="*80)
        
        # Check cache
        if self._cache_exists('features'):
            self._log_cache_status("Step 3", "features", True)
            df_features = pd.read_csv(self.cache_files['features'])
            df_features['timestamp'] = pd.to_datetime(df_features['timestamp'])
            
            # Get feature column names
            metadata_cols = ['timestamp', 'satellite_id', 'channel_id', 'delay_flag', 
                            'parse_status', 'gap_flag', 'time_diff', 'sensor_group', 'data_end_time']
            feature_cols = [col for col in df_features.columns 
                           if col not in metadata_cols 
                           and col not in KEY_CHANNELS
                           and not any(col.startswith(ch) for ch in KEY_CHANNELS if '_smooth_' not in col)
                           and not col.endswith('温度')]
            
            logger.info(f"Loaded {len(df_features)} rows with {len(feature_cols)} features from cache")
            if self.verbose:
                print(f"✓ Loaded {len(df_features):,} rows with {len(feature_cols)} features from cache")
            return df_features, feature_cols
        
        self._log_cache_status("Step 3", "features", False)
        
        # Use smoothed channels as input
        smoothed_channels = []
        for channel in KEY_CHANNELS:
            if channel in df.columns:
                # Use the most smoothed version
                smoothed_col = f'{channel}_smooth_{SMOOTHING_WINDOWS[-1]}'
                if smoothed_col in df.columns:
                    smoothed_channels.append(smoothed_col)
                else:
                    smoothed_channels.append(channel)
        
        logger.info(f"Extracting features from: {smoothed_channels}")
        if self.verbose:
            print(f"   Extracting features from {len(smoothed_channels)} channels")
        
        # Create feature matrix
        df_features, feature_cols = self.engineer.create_feature_matrix(
            df,
            smoothed_channels,
            include_cross_features=False
        )
        
        logger.info(f"Feature matrix shape: {df_features.shape}")
        logger.info(f"Number of features: {len(feature_cols)}")
        logger.info(f"Sample features: {feature_cols[:10]}")
        
        if self.verbose:
            print(f"\n📊 Feature Matrix:")
            print(f"   Shape: {df_features.shape}")
            print(f"   Features: {len(feature_cols)}")
        
        # Save to cache
        df_features.to_csv(self.cache_files['features'], index=False)
        logger.info(f"💾 Cached feature matrix to {self.cache_files['features'].name}")
        
        return df_features, feature_cols
    
    def step4_prepare_model_data(self, df_features: pd.DataFrame, 
                                feature_cols: List[str]) -> np.ndarray:
        """
        Step 4: Prepare data for model training
        
        Args:
            df_features: Feature DataFrame
            feature_cols: Feature column names
            
        Returns:
            Normalized feature array
        """
        if self.verbose:
            print("\n" + "="*80)
            print("STEP 4: PREPARING MODEL DATA")
            print("="*80)
        
        logger.info("="*80)
        logger.info("STEP 4: PREPARING MODEL DATA")
        logger.info("="*80)
        
        # Check cache
        if self._cache_exists('normalized') and self._cache_exists('scaler'):
            self._log_cache_status("Step 4", "normalized", True)
            data_normalized = np.load(self.cache_files['normalized'])
            with open(self.cache_files['scaler'], 'rb') as f:
                scaler = pickle.load(f)
            logger.info(f"Loaded normalized data with shape {data_normalized.shape} from cache")
            if self.verbose:
                print(f"✓ Loaded normalized data: {data_normalized.shape}")
            return data_normalized
        
        self._log_cache_status("Step 4", "normalized", False)
        
        # Extract feature values
        data = df_features[feature_cols].values
        
        # Handle NaN values
        nan_mask = np.isnan(data)
        nan_count = np.sum(nan_mask)
        
        if nan_count > 0:
            logger.warning(f"Found {nan_count} NaN values ({nan_count / data.size * 100:.2f}%)")
            logger.info("Filling NaN values with 0")
            if self.verbose:
                print(f"⚠️  Found {nan_count:,} NaN values, filling with 0")
            data = np.nan_to_num(data, nan=0.0)
        
        # Handle infinite values
        inf_mask = np.isinf(data)
        inf_count = np.sum(inf_mask)
        
        if inf_count > 0:
            logger.warning(f"Found {inf_count} infinite values")
            logger.info("Replacing infinite values with large finite values")
            if self.verbose:
                print(f"⚠️  Found {inf_count:,} infinite values, replacing")
            data = np.nan_to_num(data, posinf=1e10, neginf=-1e10)
        
        logger.info(f"Data shape: {data.shape}")
        logger.info(f"Data range: [{np.min(data):.6f}, {np.max(data):.6f}]")
        
        if self.verbose:
            print(f"\n📊 Data Statistics:")
            print(f"   Shape: {data.shape}")
            print(f"   Range: [{np.min(data):.6f}, {np.max(data):.6f}]")
        
        # Normalize using StandardScaler
        from sklearn.preprocessing import StandardScaler
        
        scaler = StandardScaler()
        data_normalized = scaler.fit_transform(data)
        
        logger.info(f"Normalized data range: [{np.min(data_normalized):.6f}, {np.max(data_normalized):.6f}]")
        logger.info(f"Mean: {np.mean(data_normalized):.6f}, Std: {np.std(data_normalized):.6f}")
        
        if self.verbose:
            print(f"   After normalization: [{np.min(data_normalized):.6f}, {np.max(data_normalized):.6f}]")
        
        # Save to cache
        np.save(self.cache_files['normalized'], data_normalized)
        with open(self.cache_files['scaler'], 'wb') as f:
            pickle.dump(scaler, f)
        logger.info(f"💾 Cached normalized data to {self.cache_files['normalized'].name}")
        logger.info(f"💾 Cached scaler to {self.cache_files['scaler'].name}")
        
        return data_normalized
    
    def step5_train_model(self, data_normalized: np.ndarray) -> Dict:
        """
        Step 5: Train autoencoder model
        
        Args:
            data_normalized: Normalized feature data
            
        Returns:
            Training history dictionary
        """
        if self.verbose:
            print("\n" + "="*80)
            print("STEP 5: TRAINING MODEL")
            print("="*80)
        
        logger.info("="*80)
        logger.info("STEP 5: TRAINING MODEL")
        logger.info("="*80)
        
        # Check cache - 修改这部分逻辑
        if self._cache_exists('model'):
            self._log_cache_status("Step 5", "model", True)
            
            # 创建模型架构
            input_dim = data_normalized.shape[1]
            self.model = create_model(self.model_type, input_dim, 
                                    TCN_CONFIG if self.model_type == 'TCN' else LSTM_CONFIG)
            
            # 加载已训练的模型权重
            self.model.load_state_dict(torch.load(self.cache_files['model'], map_location=self.device))
            self.model.to(self.device)
            self.model.eval()
            
            # 尝试加载训练历史
            if self._cache_exists('history'):
                with open(self.cache_files['history'], 'r') as f:
                    history = json.load(f)
                logger.info(f"Loaded trained model and history from cache")
                logger.info(f"Best validation loss: {history['best_val_loss']:.6f}")
                
                if self.verbose:
                    print(f"✓ Loaded trained model from cache")
                    print(f"   Best validation loss: {history['best_val_loss']:.6f}")
            else:
                # 如果没有历史文件，创建一个简单的历史记录
                history = {
                    'train_losses': [],
                    'val_losses': [],
                    'learning_rates': [],
                    'epoch_times': [],
                    'best_val_loss': 0.0,
                    'best_epoch': 0,
                    'final_epoch': 0,
                    'total_time': 0.0,
                    'from_cache': True  # 标记这是从缓存加载的
                }
                logger.info(f"Loaded trained model from cache (no history file found)")
                
                if self.verbose:
                    print(f"✓ Loaded trained model from cache")
                    print(f"   (Training history not available)")
            
            return history
        
        # 如果没有缓存，则进行训练
        self._log_cache_status("Step 5", "model", False)
        
        # Create model
        input_dim = data_normalized.shape[1]
        logger.info(f"Creating {self.model_type} model with input dimension: {input_dim}")
        
        if self.verbose:
            print(f"\n🧠 Creating {self.model_type} model")
            print(f"   Input dimension: {input_dim}")
        
        self.model = create_model(self.model_type, input_dim, 
                                TCN_CONFIG if self.model_type == 'TCN' else LSTM_CONFIG)
        
        # 使用EnhancedModelTrainer并传入verbose参数
        self.trainer = EnhancedModelTrainer(self.model, self.device, verbose=self.verbose)
        
        # Prepare data loaders
        train_loader, val_loader = self.trainer.prepare_data(
            data_normalized,
            seq_length=SEQUENCE_LENGTH,
            batch_size=TRAINING_CONFIG['batch_size'],
            stride=1
        )
        
        logger.info(f"Train sequences: {len(train_loader.dataset)}")
        logger.info(f"Validation sequences: {len(val_loader.dataset)}")
        
        # Train model
        history = self.trainer.train(
            train_loader,
            val_loader,
            epochs=TRAINING_CONFIG['epochs'],
            learning_rate=TRAINING_CONFIG['learning_rate'],
            model_type=self.model_type,
            save_path=str(self.cache_files['model'])
        )
        
        # Plot training history
        self.visualizer.plot_training_history(
            history['train_losses'],
            history['val_losses'],
            filename=f"{self.satellite_id}_training_history.png"
        )
        
        # 保存训练历史
        with open(self.cache_files['history'], 'w') as f:
            json.dump({
                'train_losses': [float(x) for x in history['train_losses']],
                'val_losses': [float(x) for x in history['val_losses']],
                'learning_rates': [float(x) for x in history['learning_rates']],
                'epoch_times': [float(x) for x in history['epoch_times']],
                'best_val_loss': float(history['best_val_loss']),
                'best_epoch': int(history['best_epoch']),
                'final_epoch': int(history['final_epoch']),
                'total_time': float(history['total_time']),
                'from_cache': False  # 标记这是新训练的
            }, f, indent=2)
        
        logger.info(f"💾 Cached trained model to {self.cache_files['model'].name}")
        logger.info(f"💾 Cached training history to {self.cache_files['history'].name}")
        logger.info(f"Training completed. Best validation loss: {history['best_val_loss']:.6f}")
        
        return history
    
    def step6_detect_anomalies(self, df_features: pd.DataFrame,
                              data_normalized: np.ndarray) -> Dict:
        """
        Step 6: Detect anomalies using trained model
        
        Args:
            df_features: Feature DataFrame (for timestamps)
            data_normalized: Normalized feature data
            
        Returns:
            Anomaly detection report
        """
        if self.verbose:
            print("\n" + "="*80)
            print("STEP 6: DETECTING ANOMALIES")
            print("="*80)
        
        logger.info("="*80)
        logger.info("STEP 6: DETECTING ANOMALIES")
        logger.info("="*80)
        
        # Check cache
        if (self._cache_exists('report') and self._cache_exists('anomalies') and 
            self._cache_exists('scores')):
            self._log_cache_status("Step 6", "report", True)
            
            # Load report
            with open(self.cache_files['report'], 'r') as f:
                report_data = json.load(f)
            
            # Load anomalies and scores
            anomalies = np.load(self.cache_files['anomalies'])
            scores = np.load(self.cache_files['scores'])
            
            # Reconstruct segments with datetime
            segments = []
            for seg in report_data['segments']:
                segments.append({
                    'start_idx': seg['start_idx'],
                    'end_idx': seg['end_idx'],
                    'start_time': pd.to_datetime(seg['start_time']),
                    'end_time': pd.to_datetime(seg['end_time']),
                    'duration_points': seg['duration_points'],
                    'duration_hours': seg['duration_hours']
                })
            
            report = {
                'smoothed_scores': scores,
                'threshold': report_data['threshold'],
                'anomalies': anomalies,
                'segments': segments,
                'statistics': report_data['statistics']
            }
            
            logger.info(f"Loaded anomaly detection results from cache")
            logger.info(f"Anomalies detected: {report['statistics']['n_anomalies']}")
            
            if self.verbose:
                print(f"✓ Loaded anomaly detection results from cache")
                print(f"   Anomalies detected: {report['statistics']['n_anomalies']}")
            
            return report
        
        self._log_cache_status("Step 6", "report", False)
        
        # Initialize detector
        self.detector = AnomalyDetector(self.model, self.device)
        
        # Generate anomaly report
        report = self.detector.compute_anomaly_report(
            data_normalized,
            df_features['timestamp'],
            seq_length=SEQUENCE_LENGTH,
            model_type=self.model_type
        )
        
        # Save anomalies and scores
        np.save(self.cache_files['anomalies'], report['anomalies'])
        np.save(self.cache_files['scores'], report['smoothed_scores'])
        
        # Save report
        with open(self.cache_files['report'], 'w') as f:
            json.dump({
                'statistics': report['statistics'],
                'threshold': float(report['threshold']),
                'segments': [
                    {
                        'start_idx': int(seg['start_idx']),
                        'end_idx': int(seg['end_idx']),
                        'start_time': seg['start_time'].isoformat(),
                        'end_time': seg['end_time'].isoformat(),
                        'duration_points': int(seg['duration_points']),
                        'duration_hours': float(seg['duration_hours'])
                    }
                    for seg in report['segments']
                ]
            }, f, indent=2)
        
        logger.info(f"💾 Cached anomaly report to {self.cache_files['report'].name}")
        logger.info(f"💾 Cached anomaly array to {self.cache_files['anomalies'].name}")
        logger.info(f"💾 Cached anomaly scores to {self.cache_files['scores'].name}")
        
        if self.verbose:
            print(f"\n📊 Anomaly Detection Results:")
            print(f"   Total anomalies: {report['statistics']['n_anomalies']:,}")
            print(f"   Anomaly rate: {report['statistics']['anomaly_rate']:.2f}%")
            print(f"   Anomaly segments: {report['statistics']['n_segments']}")
        
        return report
    
    def step7_visualize_results(self, df_features: pd.DataFrame,
                               report: Dict) -> None:
        """
        Step 7: Create visualizations of results
        
        Args:
            df_features: Feature DataFrame
            report: Anomaly detection report
        """
        if self.verbose:
            print("\n" + "="*80)
            print("STEP 7: VISUALIZING RESULTS")
            print("="*80)
        
        logger.info("="*80)
        logger.info("STEP 7: VISUALIZING RESULTS")
        logger.info("="*80)
        
        timestamps = df_features['timestamp']
        
        # Plot anomaly scores distribution
        self.visualizer.plot_score_distribution(
            report['smoothed_scores'],
            report['threshold'],
            filename=f"{self.satellite_id}_score_distribution.png"
        )
        
        # Plot anomaly detection for each key channel
        for channel in KEY_CHANNELS:
            if channel in df_features.columns:
                self.visualizer.plot_anomaly_detection(
                    timestamps,
                    df_features[channel].values,
                    report['smoothed_scores'],
                    report['threshold'],
                    report['anomalies'],
                    channel,
                    filename=f"{self.satellite_id}_{channel.replace(' ', '_')}_anomaly_detection.png"
                )
        
        # Plot multi-channel view
        signals = {ch: df_features[ch].values 
                  for ch in KEY_CHANNELS 
                  if ch in df_features.columns}
        
        if signals:
            self.visualizer.plot_multi_channel_anomalies(
                timestamps,
                signals,
                report['anomalies'],
                filename=f"{self.satellite_id}_multi_channel_anomalies.png"
            )
        
        logger.info(f"Visualizations saved to {self.visualizer.output_dir}")
        if self.verbose:
            print(f"✓ Visualizations saved to {self.visualizer.output_dir}")
    
    def run_complete_pipeline(self) -> Dict:
        """
        Run the complete pipeline from start to finish
        
        Returns:
            Dictionary with all results
        """
        logger.info("\n" + "="*80)
        logger.info(f"STARTING COMPLETE PIPELINE FOR SATELLITE {self.satellite_id}")
        logger.info(f"Model: {self.model_type}")
        logger.info(f"Cache mode: {'FORCE RERUN' if self.force_rerun else 'USE CACHE'}")
        logger.info(f"Verbose: {'ON' if self.verbose else 'OFF'}")
        logger.info("="*80 + "\n")
        
        if self.verbose:
            print("\n" + "="*80)
            print(f"🚀 STARTING PIPELINE: {self.satellite_id}")
            print(f"   Model: {self.model_type}")
            print(f"   Cache: {'FORCE RERUN' if self.force_rerun else 'USE CACHE'}")
            print("="*80)
        
        start_time = datetime.now()
        
        try:
            # Step 1: Load data
            df_raw = self.step1_load_data()
            
            # Step 2: Preprocess
            preprocess_result = self.step2_preprocess(df_raw)
            df_processed = preprocess_result['processed']
            
            # Step 3: Feature engineering
            df_features, feature_cols = self.step3_feature_engineering(df_processed)
            
            # Step 4: Prepare model data
            data_normalized = self.step4_prepare_model_data(df_features, feature_cols)
            
            # Step 5: Train model
            training_history = self.step5_train_model(data_normalized)
            
            # Step 6: Detect anomalies
            anomaly_report = self.step6_detect_anomalies(df_features, data_normalized)
            
            # Step 7: Visualize results
            self.step7_visualize_results(df_features, anomaly_report)
            
            # Compute total time
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()
            
            logger.info("\n" + "="*80)
            logger.info("PIPELINE COMPLETED SUCCESSFULLY")
            logger.info("="*80)
            logger.info(f"Total execution time: {duration:.2f} seconds ({duration/60:.2f} minutes)")
            logger.info(f"Output directory: {OUTPUT_DIR}")
            logger.info(f"Figures directory: {FIGURE_DIR}")
            logger.info("="*80 + "\n")
            
            if self.verbose:
                print("\n" + "="*80)
                print("✅ PIPELINE COMPLETED SUCCESSFULLY")
                print("="*80)
                print(f"Total time: {duration:.2f} seconds ({duration/60:.2f} minutes)")
                print(f"Anomalies: {anomaly_report['statistics']['n_anomalies']:,} ({anomaly_report['statistics']['anomaly_rate']:.2f}%)")
                print(f"Output: {OUTPUT_DIR}")
                print("="*80 + "\n")
            
            return {
                'success': True,
                'duration_seconds': duration,
                'anomaly_report': anomaly_report,
                'training_history': training_history
            }
            
        except Exception as e:
            logger.error(f"Pipeline failed with error: {str(e)}", exc_info=True)
            if self.verbose:
                print(f"\n❌ Pipeline failed: {str(e)}")
            return {
                'success': False,
                'error': str(e)
            }


def main():
    """
    Main execution function
    """
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Hydrogen Atomic Clock Anomaly Detection Pipeline with Caching',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with caching and verbose output (default)
  python main_pipeline.py --satellite m7
  
  # Run quietly (minimal console output, still logs to file)
  python main_pipeline.py --satellite m7 --quiet
  
  # Force rerun all steps (ignore cache)
  python main_pipeline.py --satellite m7 --force
  
  # Use different model
  python main_pipeline.py --satellite m11 --model TCN
  
  # Custom epochs
  python main_pipeline.py --satellite m7 --epochs 50
        """
    )
    
    parser.add_argument('--satellite', type=str, default='m7',
                       help='Satellite ID (e.g., m7, m8, m9, ...)')
    parser.add_argument('--model', type=str, default='LSTM',
                       choices=['TCN', 'LSTM', 'GRU'],
                       help='Model type')
    parser.add_argument('--epochs', type=int, default=None,
                       help='Number of training epochs (overrides config)')
    parser.add_argument('--force', '--force-rerun', action='store_true',
                       help='Force rerun all steps (ignore cached results)')
    parser.add_argument('--quiet', action='store_true',
                       help='Minimal console output (still logs to file)')
    
    args = parser.parse_args()
    
    # Override config if specified
    if args.epochs:
        TRAINING_CONFIG['epochs'] = args.epochs
    
    # Create and run pipeline
    pipeline = AnomalyDetectionPipeline(
        satellite_id=args.satellite,
        model_type=args.model,
        force_rerun=args.force,
        verbose=not args.quiet  # 添加verbose参数
    )
    
    result = pipeline.run_complete_pipeline()
    
    # Print summary
    if result['success']:
        if not args.quiet:
            print("\n" + "="*80)
            print("EXECUTION SUMMARY")
            print("="*80)
            print(f"Satellite: {args.satellite}")
            print(f"Model: {args.model}")
            print(f"Cache mode: {'Force rerun' if args.force else 'Use cache'}")
            print(f"Duration: {result['duration_seconds']:.2f} seconds ({result['duration_seconds']/60:.2f} minutes)")
            print(f"Anomalies detected: {result['anomaly_report']['statistics']['n_anomalies']}")
            print(f"Anomaly rate: {result['anomaly_report']['statistics']['anomaly_rate']:.2f}%")
            print(f"Anomaly segments: {result['anomaly_report']['statistics']['n_segments']}")
            print("="*80)
    else:
        print(f"\n❌ Pipeline failed: {result['error']}")


if __name__ == "__main__":
    main()