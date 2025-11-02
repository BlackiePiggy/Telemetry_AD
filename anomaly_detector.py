"""
Anomaly Detector Module - OPTIMIZED VERSION with PROGRESS TRACKING
Compute anomaly scores based on reconstruction errors with batch processing
"""

import torch
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import logging
from scipy.ndimage import uniform_filter1d
from sklearn.preprocessing import StandardScaler
import sys
from datetime import datetime

from config import *

logger = logging.getLogger(__name__)


class ProgressTracker:
    """Simple progress tracker for console output"""
    
    def __init__(self, total: int, desc: str = "Processing", verbose: bool = True):
        self.total = total
        self.desc = desc
        self.verbose = verbose
        self.current = 0
        self.start_time = datetime.now()
        self.last_print_pct = -1
        
    def update(self, n: int = 1):
        """Update progress"""
        self.current += n
        if not self.verbose:
            return
            
        pct = int(100 * self.current / self.total)
        
        # Print every 5% or at the end
        if pct >= self.last_print_pct + 5 or self.current >= self.total:
            self.last_print_pct = pct
            elapsed = (datetime.now() - self.start_time).total_seconds()
            if self.current > 0:
                rate = self.current / elapsed
                eta = (self.total - self.current) / rate if rate > 0 else 0
                
                bar_length = 30
                filled = int(bar_length * self.current / self.total)
                bar = '█' * filled + '░' * (bar_length - filled)
                
                print(f"\r  {self.desc}: [{bar}] {pct}% ({self.current:,}/{self.total:,}) | "
                      f"Speed: {rate:.1f} samples/s | ETA: {eta:.1f}s", 
                      end='', flush=True)
                
                if self.current >= self.total:
                    print()  # New line when done
    
    def close(self):
        """Close progress tracker"""
        if self.verbose and self.current < self.total:
            print()  # Ensure new line


class AnomalyDetector:
    """
    Detect anomalies using trained autoencoder - OPTIMIZED with batch processing
    """
    
    def __init__(self, model: torch.nn.Module, device: str = 'cpu', verbose: bool = True):
        """
        Initialize anomaly detector
        
        Args:
            model: Trained autoencoder model
            device: Device to use
            verbose: If True, show detailed progress
        """
        self.model = model.to(device)
        self.model.eval()
        self.device = device
        self.threshold = None
        self.verbose = verbose
        
        logger.info("Initialized anomaly detector (OPTIMIZED VERSION with PROGRESS TRACKING)")

    def compute_reconstruction_error(self, data: np.ndarray,
                                    seq_length: int = SEQUENCE_LENGTH,
                                    model_type: str = 'LSTM',
                                    metric: str = 'mse',
                                    batch_size: int = 256) -> np.ndarray:
        """
        Compute reconstruction error for sequences - OPTIMIZED with batch processing

        Args:
            data: Input data (n_samples, n_features)
            seq_length: Sequence length
            model_type: Model type ('TCN' or 'LSTM'/'GRU')
            metric: Error metric ('mse', 'mae', 'euclidean')
            batch_size: Batch size for processing (larger = faster but more memory)

        Returns:
            Array of reconstruction errors (one per sample)
        """
        logger.info(f"Computing reconstruction errors using {metric} metric...")
        logger.info(f"Data shape: {data.shape}, Sequence length: {seq_length}, Batch size: {batch_size}")

        if self.verbose:
            print(f"\n🔍 Computing Reconstruction Errors:")
            print(f"   Data: {data.shape[0]:,} samples × {data.shape[1]} features")
            print(f"   Sequence length: {seq_length}")
            print(f"   Batch size: {batch_size}")
            print(f"   Metric: {metric}")

        n_samples = len(data)
        n_features = data.shape[1]
        errors = np.zeros(n_samples)

        # Pre-allocate sequences array for all samples
        # This is the key optimization - create all sequences at once
        sequences = np.zeros((n_samples, seq_length, n_features))

        # Fill sequences with sliding window approach
        logger.info("Creating sliding window sequences...")
        if self.verbose:
            print(f"\n📊 Step 1/3: Creating sliding window sequences...")

        progress_create = ProgressTracker(n_samples, "   Creating sequences", self.verbose)

        for i in range(n_samples):
            if i < seq_length - 1:
                # Pad at the beginning
                pad_length = seq_length - i - 1
                sequences[i] = np.vstack([
                    np.tile(data[0], (pad_length, 1)),
                    data[:i+1]
                ])
            else:
                sequences[i] = data[i-seq_length+1:i+1]

            # Update progress every 1000 samples
            if (i + 1) % 1000 == 0 or i == n_samples - 1:
                progress_create.update(1000 if i < n_samples - 1000 else (n_samples % 1000))

        progress_create.close()

        logger.info(f"Created {n_samples} sequences, shape: {sequences.shape}")

        # Process in batches
        n_batches = (n_samples + batch_size - 1) // batch_size
        logger.info(f"Processing {n_batches} batches...")

        if self.verbose:
            print(f"\n🧠 Step 2/3: Running model inference ({n_batches} batches)...")

        progress_inference = ProgressTracker(n_batches, "   Model inference", self.verbose)

        with torch.no_grad():
            for batch_idx in range(n_batches):
                start_idx = batch_idx * batch_size
                end_idx = min(start_idx + batch_size, n_samples)

                # Get batch sequences
                batch_sequences = sequences[start_idx:end_idx]

                # Convert to tensor
                seq_tensor = torch.FloatTensor(batch_sequences).to(self.device)

                # Forward pass
                if model_type.upper() == 'TCN':
                    # TCN expects (batch, channels, seq_len)
                    seq_tensor = seq_tensor.permute(0, 2, 1)
                    reconstructed, _ = self.model(seq_tensor)
                    # Get last time step for each sequence
                    original = seq_tensor[:, :, -1]
                    recon = reconstructed[:, :, -1]
                else:
                    # LSTM/GRU expects (batch, seq_len, channels)
                    reconstructed, _ = self.model(seq_tensor)
                    # Get last time step for each sequence
                    original = seq_tensor[:, -1, :]
                    recon = reconstructed[:, -1, :]

                # Compute errors for the batch
                if metric == 'mse':
                    batch_errors = torch.mean((original - recon) ** 2, dim=1).cpu().numpy()
                elif metric == 'mae':
                    batch_errors = torch.mean(torch.abs(original - recon), dim=1).cpu().numpy()
                elif metric == 'euclidean':
                    batch_errors = torch.sqrt(torch.sum((original - recon) ** 2, dim=1)).cpu().numpy()
                else:
                    batch_errors = torch.mean((original - recon) ** 2, dim=1).cpu().numpy()

                errors[start_idx:end_idx] = batch_errors

                # Update progress
                progress_inference.update(1)

        progress_inference.close()

        logger.info(f"✓ Computed {len(errors)} reconstruction errors")
        logger.info(f"  Error statistics: mean={np.mean(errors):.6f}, std={np.std(errors):.6f}, max={np.max(errors):.6f}")

        if self.verbose:
            print(f"\n✓ Reconstruction errors computed!")
            print(f"   Mean: {np.mean(errors):.6f}")
            print(f"   Std:  {np.std(errors):.6f}")
            print(f"   Min:  {np.min(errors):.6f}")
            print(f"   Max:  {np.max(errors):.6f}")

        return errors

    def smooth_anomaly_scores(self, scores: np.ndarray,
                             window: int = ANOMALY_SCORE_SMOOTHING_WINDOW) -> np.ndarray:
        """
        Smooth anomaly scores using moving average

        Args:
            scores: Raw anomaly scores
            window: Smoothing window size

        Returns:
            Smoothed scores
        """
        if self.verbose:
            print(f"\n🔧 Step 3/3: Smoothing anomaly scores (window={window})...")

        if len(scores) < window:
            return scores

        smoothed = uniform_filter1d(scores, size=window, mode='nearest')

        if self.verbose:
            print(f"✓ Smoothing completed")

        return smoothed

    def compute_threshold(self, scores: np.ndarray,
                          method: str = THRESHOLD_METHOD,
                          fixed_value: float = THRESHOLD_FIXED_VALUE) -> float:
        """
        Compute anomaly threshold
        
        Args:
            scores: Anomaly scores (from normal data)
            method: Threshold method ('percentile', 'iqr', 'zscore')
            
        Returns:
            Threshold value
        """
        if self.verbose:
            print(f"\n📏 Computing anomaly threshold using '{method}' method...")

        if method == 'fixed':
            # 使用固定阈值
            threshold = fixed_value
            logger.info(f"Threshold (fixed value): {threshold:.6f}")
            if self.verbose:
                print(f"   Using fixed threshold: {threshold:.6f}")

        elif method == 'percentile':
            threshold = np.percentile(scores, THRESHOLD_PERCENTILE)
            logger.info(f"Threshold (percentile {THRESHOLD_PERCENTILE}): {threshold:.6f}")
            
        elif method == 'iqr':
            q25 = np.percentile(scores, 25)
            q75 = np.percentile(scores, 75)
            iqr = q75 - q25
            threshold = q75 + THRESHOLD_IQR_MULTIPLIER * iqr
            logger.info(f"Threshold (IQR method): {threshold:.6f}")
            
        elif method == 'zscore':
            mean = np.mean(scores)
            std = np.std(scores)
            threshold = mean + THRESHOLD_ZSCORE * std
            logger.info(f"Threshold (Z-score {THRESHOLD_ZSCORE}): {threshold:.6f}")
            
        else:
            threshold = np.percentile(scores, THRESHOLD_PERCENTILE)
            logger.warning(f"Unknown threshold method {method}, using percentile")
        
        if self.verbose:
            print(f"✓ Threshold: {threshold:.6f}")
        
        self.threshold = threshold
        return threshold
    
    def detect_anomalies(self, scores: np.ndarray, 
                        threshold: Optional[float] = None) -> np.ndarray:
        """
        Detect anomalies based on threshold
        
        Args:
            scores: Anomaly scores
            threshold: Threshold value (uses computed threshold if None)
            
        Returns:
            Binary array (1 = anomaly, 0 = normal)
        """
        if threshold is None:
            if self.threshold is None:
                raise ValueError("No threshold set. Call compute_threshold first.")
            threshold = self.threshold
        
        if self.verbose:
            print(f"\n🔍 Detecting anomalies (threshold={threshold:.6f})...")
        
        anomalies = (scores > threshold).astype(int)
        n_anomalies = np.sum(anomalies)
        anomaly_rate = n_anomalies / len(anomalies) * 100
        
        logger.info(f"Detected {n_anomalies} anomalies ({anomaly_rate:.2f}%)")
        
        if self.verbose:
            print(f"✓ Detected {n_anomalies:,} anomalies ({anomaly_rate:.2f}%)")
        
        return anomalies
    
    def analyze_anomaly_segments(self, timestamps: pd.Series, 
                                anomalies: np.ndarray,
                                min_duration: int = 10) -> List[Dict]:
        """
        Identify continuous anomaly segments
        
        Args:
            timestamps: Timestamp series
            anomalies: Binary anomaly array
            min_duration: Minimum segment length to report
            
        Returns:
            List of anomaly segment dictionaries
        """
        if self.verbose:
            print(f"\n📊 Analyzing anomaly segments (min duration={min_duration} points)...")
        
        segments = []
        in_segment = False
        start_idx = 0
        
        for i in range(len(anomalies)):
            if anomalies[i] == 1 and not in_segment:
                # Start of new segment
                in_segment = True
                start_idx = i
            elif (anomalies[i] == 0 or i == len(anomalies) - 1) and in_segment:
                # End of segment
                end_idx = i
                segment_length = end_idx - start_idx
                
                if segment_length >= min_duration:
                    segment = {
                        'start_idx': start_idx,
                        'end_idx': end_idx,
                        'start_time': timestamps.iloc[start_idx],
                        'end_time': timestamps.iloc[end_idx-1],
                        'duration_points': segment_length,
                        'duration_hours': (timestamps.iloc[end_idx-1] - timestamps.iloc[start_idx]).total_seconds() / 3600
                    }
                    segments.append(segment)
                
                in_segment = False
        
        logger.info(f"Found {len(segments)} anomaly segments (min duration: {min_duration} points)")
        
        if self.verbose:
            print(f"✓ Found {len(segments)} anomaly segments")
            if segments:
                print(f"   Longest segment: {max(s['duration_points'] for s in segments)} points")
                print(f"   Total anomaly duration: {sum(s['duration_hours'] for s in segments):.2f} hours")
        
        return segments

    def compute_anomaly_report(self, data: np.ndarray,
                              timestamps: pd.Series,
                              seq_length: int = SEQUENCE_LENGTH,
                              model_type: str = 'LSTM',
                              batch_size: int = 256) -> Dict:
        """
        Generate complete anomaly detection report - OPTIMIZED

        Args:
            data: Input data
            timestamps: Timestamps
            seq_length: Sequence length
            model_type: Model type
            batch_size: Batch size for processing

        Returns:
            Dictionary with anomaly detection results
        """
        logger.info("Generating anomaly detection report...")

        # Compute reconstruction errors (OPTIMIZED)
        errors = self.compute_reconstruction_error(
            data, seq_length, model_type, metric='mse', batch_size=batch_size
        )

        # Smooth scores
        logger.info("Smoothing anomaly scores...")
        smoothed_errors = self.smooth_anomaly_scores(errors)

        # Compute threshold (using smoothed errors)
        logger.info("Computing threshold...")
        threshold = self.compute_threshold(smoothed_errors)

        # Detect anomalies
        logger.info("Detecting anomalies...")
        anomalies = self.detect_anomalies(smoothed_errors, threshold)

        # Find anomaly segments
        logger.info("Analyzing anomaly segments...")
        segments = self.analyze_anomaly_segments(timestamps, anomalies)

        # Compute statistics
        report = {
            'raw_scores': errors,
            'smoothed_scores': smoothed_errors,
            'threshold': threshold,
            'anomalies': anomalies,
            'segments': segments,
            'statistics': {
                'n_samples': len(data),
                'n_anomalies': np.sum(anomalies),
                'anomaly_rate': np.sum(anomalies) / len(anomalies) * 100,
                'n_segments': len(segments),
                'mean_score': np.mean(smoothed_errors),
                'std_score': np.std(smoothed_errors),
                'max_score': np.max(smoothed_errors),
                'min_score': np.min(smoothed_errors)
            }
        }

        # Log summary
        logger.info("="*80)
        logger.info("ANOMALY DETECTION SUMMARY:")
        logger.info("="*80)
        logger.info(f"  Total samples: {report['statistics']['n_samples']:,}")
        logger.info(f"  Anomalies: {report['statistics']['n_anomalies']:,} ({report['statistics']['anomaly_rate']:.2f}%)")
        logger.info(f"  Anomaly segments: {report['statistics']['n_segments']}")
        logger.info(f"  Threshold: {threshold:.6f}")
        logger.info(f"  Score range: [{report['statistics']['min_score']:.6f}, {report['statistics']['max_score']:.6f}]")
        logger.info("="*80)

        return report


def demonstrate_anomaly_detection():
    """Demonstrate anomaly detection"""
    from model import create_model
    
    print("\n" + "="*80)
    print("ANOMALY DETECTION DEMONSTRATION (OPTIMIZED)")
    print("="*80)
    
    # Create dummy data with anomalies
    n_samples = 1000
    n_features = 5
    
    # Normal data
    normal_data = np.random.randn(800, n_features)
    
    # Anomalous data (higher variance)
    anomalous_data = np.random.randn(200, n_features) * 3
    
    # Combine
    data = np.vstack([normal_data, anomalous_data])
    
    # Create timestamps
    timestamps = pd.date_range(start='2024-01-01', periods=n_samples, freq='16S')
    
    print(f"Data shape: {data.shape}")
    print(f"Normal samples: 0-800, Anomalous samples: 800-1000")
    
    # Create and load a dummy trained model
    model_type = 'LSTM'
    model = create_model(model_type, n_features, LSTM_CONFIG)
    
    # Setup detector
    device = 'cuda' if torch.cuda.is_available() and USE_GPU else 'cpu'
    detector = AnomalyDetector(model, device)
    
    # Generate anomaly report
    report = detector.compute_anomaly_report(
        data,
        pd.Series(timestamps),
        seq_length=50,
        model_type=model_type,
        batch_size=128
    )
    
    print(f"\nAnomaly Detection Results:")
    print(f"  Threshold: {report['threshold']:.6f}")
    print(f"  Detected anomalies: {report['statistics']['n_anomalies']}")
    print(f"  Anomaly rate: {report['statistics']['anomaly_rate']:.2f}%")
    print(f"  Anomaly segments: {report['statistics']['n_segments']}")
    
    if report['segments']:
        print(f"\n  Sample segments:")
        for i, seg in enumerate(report['segments'][:3]):
            print(f"    Segment {i+1}: {seg['start_idx']}-{seg['end_idx']} "
                  f"({seg['duration_points']} points, {seg['duration_hours']:.2f} hours)")


if __name__ == "__main__":
    demonstrate_anomaly_detection()