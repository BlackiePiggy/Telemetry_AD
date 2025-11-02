"""
Preprocessor Module
Handles smoothing, interpolation, detrending, and data cleaning
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from scipy import signal, interpolate
from scipy.ndimage import uniform_filter1d

from config import *

logger = logging.getLogger(__name__)


class TimeSeriesPreprocessor:
    """
    Preprocess telemetry time series data
    """
    
    def __init__(self, smoothing_window: int = DEFAULT_SMOOTHING_WINDOW):
        """
        Initialize preprocessor
        
        Args:
            smoothing_window: Window size for moving average smoothing
        """
        self.smoothing_window = smoothing_window
        logger.info(f"Initialized preprocessor with smoothing window: {smoothing_window}")
    
    def resample_time_series(self, df: pd.DataFrame, 
                            target_rate: int = TARGET_SAMPLING_RATE,
                            method: str = INTERPOLATION_METHOD) -> pd.DataFrame:
        """
        Resample time series to uniform sampling rate
        
        Args:
            df: DataFrame with timestamp index
            target_rate: Target sampling rate in seconds
            method: Interpolation method ('linear', 'cubic', 'quadratic')
            
        Returns:
            Resampled DataFrame
        """
        logger.info(f"Resampling to {target_rate}s intervals using {method} interpolation")
        
        if 'timestamp' not in df.columns:
            logger.error("No 'timestamp' column found")
            return df
        
        # Set timestamp as index
        df_copy = df.copy()
        df_copy.set_index('timestamp', inplace=True)
        
        # Create uniform time grid
        start_time = df_copy.index.min()
        end_time = df_copy.index.max()
        uniform_index = pd.date_range(start=start_time, end=end_time, 
                                     freq=f'{target_rate}S')
        
        # Resample and interpolate
        df_resampled = df_copy.resample(f'{target_rate}S').mean()
        df_resampled = df_resampled.reindex(uniform_index)
        
        # Interpolate missing values
        numeric_cols = df_resampled.select_dtypes(include=[np.number]).columns
        df_resampled[numeric_cols] = df_resampled[numeric_cols].interpolate(method=method, limit_direction='both')
        
        # Reset index
        df_resampled.reset_index(inplace=True)
        df_resampled.rename(columns={'index': 'timestamp'}, inplace=True)
        
        logger.info(f"Resampled from {len(df)} to {len(df_resampled)} points")
        
        return df_resampled
    
    def detect_and_mark_gaps(self, df: pd.DataFrame, 
                            max_gap: int = MAX_GAP_FOR_INTERPOLATION) -> pd.DataFrame:
        """
        Detect large gaps in time series and mark them
        
        Args:
            df: DataFrame with timestamp column
            max_gap: Maximum gap in seconds to allow
            
        Returns:
            DataFrame with 'gap_flag' column added
        """
        df_copy = df.copy()
        
        # Calculate time differences
        df_copy['time_diff'] = df_copy['timestamp'].diff().dt.total_seconds()
        
        # Mark gaps
        df_copy['gap_flag'] = df_copy['time_diff'] > max_gap
        
        num_gaps = df_copy['gap_flag'].sum()
        logger.info(f"Detected {num_gaps} gaps larger than {max_gap}s")
        
        return df_copy
    
    def smooth_signal(self, signal_array: np.ndarray, 
                     window: int, 
                     method: str = 'moving_average') -> np.ndarray:
        """
        Smooth signal using various methods
        
        Args:
            signal_array: Input signal
            window: Window size
            method: Smoothing method ('moving_average', 'savgol', 'gaussian')
            
        Returns:
            Smoothed signal
        """
        if len(signal_array) < window:
            logger.warning(f"Signal length {len(signal_array)} < window {window}, returning original")
            return signal_array
        
        if method == 'moving_average':
            # Simple moving average
            smoothed = uniform_filter1d(signal_array, size=window, mode='nearest')
            
        elif method == 'savgol':
            # Savitzky-Golay filter
            if window % 2 == 0:
                window += 1  # Must be odd
            poly_order = min(3, window - 1)
            smoothed = signal.savgol_filter(signal_array, window, poly_order, mode='nearest')
            
        elif method == 'gaussian':
            # Gaussian filter
            sigma = window / 6  # 99.7% of weight within window
            smoothed = signal.gaussian_filter1d(signal_array, sigma, mode='nearest')
            
        else:
            logger.warning(f"Unknown smoothing method: {method}, using moving average")
            smoothed = uniform_filter1d(signal_array, size=window, mode='nearest')
        
        return smoothed
    
    def apply_multiple_smoothing(self, df: pd.DataFrame, 
                                windows: List[int] = SMOOTHING_WINDOWS) -> pd.DataFrame:
        """
        Apply multiple smoothing window sizes to extract trends at different scales
        
        Args:
            df: DataFrame with time series data
            windows: List of window sizes
            
        Returns:
            DataFrame with additional smoothed columns
        """
        logger.info(f"Applying smoothing with windows: {windows}")
        
        df_smooth = df.copy()
        
        # Get numeric columns (excluding timestamp and metadata)
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        metadata_cols = ['channel_id', 'parse_status', 'gap_flag', 'time_diff']
        signal_cols = [col for col in numeric_cols if col not in metadata_cols 
                      and not col.endswith('源码')]
        
        # Apply smoothing for each window size
        for window in windows:
            for col in signal_cols:
                if col in df.columns:
                    smoothed = self.smooth_signal(df[col].values, window, method='moving_average')
                    df_smooth[f'{col}_smooth_{window}'] = smoothed
        
        logger.info(f"Added {len(windows) * len(signal_cols)} smoothed columns")
        
        return df_smooth
    
    def compute_derivative(self, signal_array: np.ndarray, 
                          dt: float = 1.0, 
                          order: int = 1) -> np.ndarray:
        """
        Compute derivative of signal
        
        Args:
            signal_array: Input signal
            dt: Time step
            order: Derivative order
            
        Returns:
            Derivative signal
        """
        derivative = np.gradient(signal_array, dt)
        
        if order == 2:
            derivative = np.gradient(derivative, dt)
        
        return derivative
    
    def detrend_signal(self, signal_array: np.ndarray, 
                      method: str = 'linear') -> Tuple[np.ndarray, np.ndarray]:
        """
        Remove trend from signal
        
        Args:
            signal_array: Input signal
            method: Detrending method ('linear', 'polynomial', 'loess')
            
        Returns:
            Tuple of (detrended signal, trend component)
        """
        if method == 'linear':
            # Linear detrending
            trend = signal.detrend(signal_array, type='linear')
            trend_component = signal_array - trend
            
        elif method == 'polynomial':
            # Polynomial fit
            x = np.arange(len(signal_array))
            coeffs = np.polyfit(x, signal_array, deg=2)
            trend_component = np.polyval(coeffs, x)
            trend = signal_array - trend_component
            
        else:
            logger.warning(f"Unknown detrending method: {method}, using linear")
            trend = signal.detrend(signal_array, type='linear')
            trend_component = signal_array - trend
        
        return trend, trend_component
    
    def normalize_signal(self, signal_array: np.ndarray, 
                        method: str = 'zscore') -> Tuple[np.ndarray, Dict]:
        """
        Normalize signal
        
        Args:
            signal_array: Input signal
            method: Normalization method ('zscore', 'minmax', 'robust')
            
        Returns:
            Tuple of (normalized signal, normalization parameters)
        """
        params = {}
        
        if method == 'zscore':
            # Z-score normalization
            params['mean'] = np.nanmean(signal_array)
            params['std'] = np.nanstd(signal_array)
            normalized = (signal_array - params['mean']) / (params['std'] + 1e-8)
            
        elif method == 'minmax':
            # Min-max normalization to [0, 1]
            params['min'] = np.nanmin(signal_array)
            params['max'] = np.nanmax(signal_array)
            normalized = (signal_array - params['min']) / (params['max'] - params['min'] + 1e-8)
            
        elif method == 'robust':
            # Robust normalization using median and IQR
            params['median'] = np.nanmedian(signal_array)
            params['q25'] = np.nanpercentile(signal_array, 25)
            params['q75'] = np.nanpercentile(signal_array, 75)
            params['iqr'] = params['q75'] - params['q25']
            normalized = (signal_array - params['median']) / (params['iqr'] + 1e-8)
            
        else:
            logger.warning(f"Unknown normalization method: {method}, using zscore")
            params['mean'] = np.nanmean(signal_array)
            params['std'] = np.nanstd(signal_array)
            normalized = (signal_array - params['mean']) / (params['std'] + 1e-8)
        
        params['method'] = method
        return normalized, params
    
    def split_by_gaps(self, df: pd.DataFrame, 
                     max_gap: int = MAX_GAP_FOR_INTERPOLATION) -> List[pd.DataFrame]:
        """
        Split time series into continuous segments based on gaps
        
        Args:
            df: DataFrame with timestamp column
            max_gap: Maximum gap in seconds
            
        Returns:
            List of continuous DataFrames
        """
        df_copy = df.copy()
        df_copy = df_copy.sort_values('timestamp').reset_index(drop=True)
        
        # Calculate time differences
        df_copy['time_diff'] = df_copy['timestamp'].diff().dt.total_seconds()
        
        # Find gap positions
        gap_indices = df_copy[df_copy['time_diff'] > max_gap].index.tolist()
        
        # Split into segments
        segments = []
        start_idx = 0
        
        for gap_idx in gap_indices:
            segment = df_copy.iloc[start_idx:gap_idx].copy()
            if len(segment) > 0:
                segments.append(segment)
            start_idx = gap_idx
        
        # Add final segment
        final_segment = df_copy.iloc[start_idx:].copy()
        if len(final_segment) > 0:
            segments.append(final_segment)
        
        logger.info(f"Split data into {len(segments)} continuous segments")
        
        # Log segment lengths
        for i, seg in enumerate(segments):
            duration = (seg['timestamp'].max() - seg['timestamp'].min()).total_seconds() / 3600
            logger.info(f"  Segment {i+1}: {len(seg)} points, {duration:.2f} hours")
        
        return segments

    def preprocess_pipeline(self, df: pd.DataFrame,
                            apply_smoothing: bool = True,
                            apply_resampling: bool = False,
                            split_gaps: bool = True,
                            insert_gap_markers: bool = True) -> Dict[str, any]:
        """
        Complete preprocessing pipeline

        Args:
            df: Input DataFrame
            apply_smoothing: Whether to apply smoothing
            apply_resampling: Whether to resample to uniform grid
            split_gaps: Whether to split by gaps
            insert_gap_markers: Whether to insert NaN rows between segments (for visualization)

        Returns:
            Dictionary containing processed data and metadata
        """
        logger.info("Starting preprocessing pipeline...")

        result = {
            'original': df.copy(),
            'processed': None,
            'segments': [],
            'metadata': {},
            'segment_boundaries': []  # 新增：记录边界位置
        }

        # Step 1: Detect gaps
        df_processed = self.detect_and_mark_gaps(df)

        # Step 2: Split by gaps if requested
        if split_gaps:
            segments = self.split_by_gaps(df_processed)
            result['segments'] = segments
            result['metadata']['num_segments'] = len(segments)

            # Process each segment
            processed_segments = []
            cumulative_length = 0

            for i, segment in enumerate(segments):
                logger.info(f"Processing segment {i + 1}/{len(segments)}...")

                # Resample if requested
                if apply_resampling:
                    segment = self.resample_time_series(segment)

                # Apply smoothing
                if apply_smoothing:
                    segment = self.apply_multiple_smoothing(segment)

                processed_segments.append(segment)

                # 记录边界位置（在concat之前）
                cumulative_length += len(segment)
                if i < len(segments) - 1:  # 不包括最后一个segment的结束位置
                    result['segment_boundaries'].append(cumulative_length)

            result['processed_segments'] = processed_segments

            # ===== 新增：在segments之间插入NaN行，用于可视化断开连接 =====
            if insert_gap_markers:
                segments_with_gaps = []
                for i, seg in enumerate(processed_segments):
                    segments_with_gaps.append(seg)

                    # 在segment之间插入一个NaN行（除了最后一个segment）
                    if i < len(processed_segments) - 1:
                        # 创建一个NaN行，保持相同的列结构
                        gap_row = pd.DataFrame({col: [np.nan] for col in seg.columns})
                        # 设置时间戳为下一个segment开始前的一个时间点
                        next_seg = processed_segments[i + 1]
                        gap_time = seg['timestamp'].iloc[-1] + pd.Timedelta(seconds=8)  # gap中点
                        gap_row['timestamp'] = gap_time
                        segments_with_gaps.append(gap_row)

                df_processed = pd.concat(segments_with_gaps, ignore_index=True)
                logger.info(f"Inserted {len(processed_segments) - 1} gap markers for visualization")
            else:
                # Concatenate all processed segments without gap markers
                df_processed = pd.concat(processed_segments, ignore_index=True)
        else:
            # Process as single time series
            if apply_resampling:
                df_processed = self.resample_time_series(df_processed)

            if apply_smoothing:
                df_processed = self.apply_multiple_smoothing(df_processed)

        result['processed'] = df_processed
        result['metadata']['num_points'] = len(df_processed)
        result['metadata']['date_range'] = (df_processed['timestamp'].min(),
                                            df_processed['timestamp'].max())

        logger.info("Preprocessing pipeline completed")

        return result


def demonstrate_preprocessor():
    """Demonstration of preprocessor functionality"""
    from data_loader import TelemetryDataLoader
    
    # Load sample data
    loader = TelemetryDataLoader(TRAIN_DIR)
    df = loader.load_by_satellite('m7')
    
    if df.empty:
        logger.error("No data loaded")
        return
    
    # Extract key channel
    channel = 'Second Harmonic Amplitude-M017PV002'
    if channel not in df.columns:
        logger.error(f"Channel {channel} not found")
        return
    
    df_channel = df[['timestamp', 'satellite_id', channel]].dropna()
    
    print("\n" + "="*80)
    print("PREPROCESSING DEMONSTRATION")
    print("="*80)
    print(f"Original data: {len(df_channel)} points")
    print(f"Date range: {df_channel['timestamp'].min()} to {df_channel['timestamp'].max()}")
    
    # Initialize preprocessor
    preprocessor = TimeSeriesPreprocessor()
    
    # Run preprocessing pipeline
    result = preprocessor.preprocess_pipeline(
        df_channel,
        apply_smoothing=True,
        apply_resampling=False,
        split_gaps=True
    )
    
    print(f"\nProcessed data: {len(result['processed'])} points")
    print(f"Number of segments: {result['metadata']['num_segments']}")
    
    # Show smoothed columns
    smoothed_cols = [col for col in result['processed'].columns if 'smooth' in col]
    print(f"\nSmoothed columns created: {len(smoothed_cols)}")
    for col in smoothed_cols[:3]:
        print(f"  - {col}")
    
    return result


if __name__ == "__main__":
    demonstrate_preprocessor()