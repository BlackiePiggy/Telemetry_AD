"""
Feature Engineering Module
Compute statistical features over various time windows
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from scipy import stats

from config import *

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Extract statistical features from time series data
    """
    
    def __init__(self, windows: List[int] = FEATURE_WINDOWS):
        """
        Initialize feature engineer
        
        Args:
            windows: List of window sizes for feature extraction
        """
        self.windows = windows
        logger.info(f"Initialized feature engineer with windows: {windows}")
    
    def compute_rolling_statistics(self, signal: np.ndarray, 
                                   window: int) -> Dict[str, np.ndarray]:
        """
        Compute rolling statistics for a signal
        
        Args:
            signal: Input signal array
            window: Window size
            
        Returns:
            Dictionary of statistical features
        """
        features = {}
        
        # Create pandas Series for rolling operations
        series = pd.Series(signal)
        
        # Basic statistics
        features['mean'] = series.rolling(window=window, min_periods=1).mean().values
        features['std'] = series.rolling(window=window, min_periods=1).std().values
        features['min'] = series.rolling(window=window, min_periods=1).min().values
        features['max'] = series.rolling(window=window, min_periods=1).max().values
        features['median'] = series.rolling(window=window, min_periods=1).median().values
        
        # Quantiles
        features['q25'] = series.rolling(window=window, min_periods=1).quantile(0.25).values
        features['q75'] = series.rolling(window=window, min_periods=1).quantile(0.75).values
        
        # Derived features
        features['range'] = features['max'] - features['min']
        features['iqr'] = features['q75'] - features['q25']
        
        # Skewness and kurtosis
        features['skewness'] = series.rolling(window=window, min_periods=3).skew().values
        features['kurtosis'] = series.rolling(window=window, min_periods=4).kurt().values
        
        return features
    
    def compute_trend_slope(self, signal: np.ndarray, window: int) -> np.ndarray:
        """
        Compute rolling linear trend slope
        
        Args:
            signal: Input signal array
            window: Window size
            
        Returns:
            Array of trend slopes
        """
        slopes = np.zeros(len(signal))
        
        for i in range(len(signal)):
            start = max(0, i - window + 1)
            end = i + 1
            
            if end - start >= 2:
                x = np.arange(end - start)
                y = signal[start:end]
                
                # Remove NaN values
                mask = ~np.isnan(y)
                if np.sum(mask) >= 2:
                    slope, _ = np.polyfit(x[mask], y[mask], 1)
                    slopes[i] = slope
                else:
                    slopes[i] = 0
            else:
                slopes[i] = 0
        
        return slopes
    
    def compute_autocorrelation(self, signal: np.ndarray, window: int, lag: int = 1) -> np.ndarray:
        autocorr = np.zeros(len(signal), dtype=float)
        with np.errstate(divide='ignore', invalid='ignore'):
            for i in range(len(signal)):
                start = max(0, i - window + 1)
                end = i + 1
                seg = signal[start:end]
                if len(seg) > lag + 1:
                    x, y = seg[:-lag], seg[lag:]
                    m = ~np.isnan(x) & ~np.isnan(y)
                    if m.sum() >= 2 and np.nanstd(x[m]) > 0 and np.nanstd(y[m]) > 0:
                        autocorr[i] = np.corrcoef(x[m], y[m])[0, 1]
                    else:
                        autocorr[i] = 0.0
                else:
                    autocorr[i] = 0.0
        return autocorr
    
    def compute_change_rate(self, signal: np.ndarray, window: int) -> np.ndarray:
        """
        Compute rate of change over window
        
        Args:
            signal: Input signal array
            window: Window size
            
        Returns:
            Array of change rates
        """
        change_rate = np.zeros(len(signal))
        
        for i in range(window, len(signal)):
            if not np.isnan(signal[i]) and not np.isnan(signal[i - window]):
                change_rate[i] = (signal[i] - signal[i - window]) / window
            else:
                change_rate[i] = 0
        
        return change_rate
    
    def compute_energy(self, signal: np.ndarray, window: int) -> np.ndarray:
        """
        Compute rolling energy (sum of squares)
        
        Args:
            signal: Input signal array
            window: Window size
            
        Returns:
            Array of energy values
        """
        series = pd.Series(signal ** 2)
        energy = series.rolling(window=window, min_periods=1).sum().values
        return energy
    
    def extract_all_features(self, signal: np.ndarray, 
                            channel_name: str,
                            window: int) -> pd.DataFrame:
        """
        Extract all statistical features for a signal
        
        Args:
            signal: Input signal array
            channel_name: Name of the channel
            window: Window size
            
        Returns:
            DataFrame with all features
        """
        logger.debug(f"Extracting features for {channel_name} with window {window}")
        
        features_dict = {}
        
        # Rolling statistics
        rolling_stats = self.compute_rolling_statistics(signal, window)
        for stat_name, values in rolling_stats.items():
            features_dict[f'{channel_name}_{stat_name}_w{window}'] = values
        
        # Trend slope
        features_dict[f'{channel_name}_trend_slope_w{window}'] = self.compute_trend_slope(signal, window)
        
        # Change rate
        features_dict[f'{channel_name}_change_rate_w{window}'] = self.compute_change_rate(signal, window)
        
        # Autocorrelation
        features_dict[f'{channel_name}_autocorr_lag1_w{window}'] = self.compute_autocorrelation(signal, window, lag=1)
        
        # Energy
        features_dict[f'{channel_name}_energy_w{window}'] = self.compute_energy(signal, window)
        
        # Convert to DataFrame
        df_features = pd.DataFrame(features_dict)
        
        return df_features

    def mark_segment_boundaries(self, df: pd.DataFrame,
                                segment_boundaries: Optional[List[int]] = None,
                                window_size: int = None) -> pd.DataFrame:
        """
        标记segment边界附近的点，这些点的特征可能不可靠

        Args:
            df: 输入DataFrame
            segment_boundaries: segment边界索引列表
            window_size: 最大窗口大小，边界附近window_size个点会被标记

        Returns:
            添加了'boundary_region'列的DataFrame
        """
        df_result = df.copy()

        # 默认使用最大的窗口大小
        if window_size is None:
            window_size = max(self.windows) if self.windows else 60

        # 初始化边界标记列
        df_result['boundary_region'] = False

        if segment_boundaries is None or len(segment_boundaries) == 0:
            return df_result

        # 确保边界列表包含起始和结束
        boundaries = [0] + sorted(segment_boundaries)
        if boundaries[-1] != len(df):
            boundaries.append(len(df))

        # 标记每个segment的边界区域
        for i in range(len(boundaries) - 1):
            seg_start = boundaries[i]
            seg_end = boundaries[i + 1]

            # 标记segment开始处的window_size个点
            start_boundary_end = min(seg_start + window_size, seg_end)
            df_result.loc[seg_start:start_boundary_end - 1, 'boundary_region'] = True

            # 标记segment结束处的window_size个点
            end_boundary_start = max(seg_end - window_size, seg_start)
            df_result.loc[end_boundary_start:seg_end - 1, 'boundary_region'] = True

        n_boundary = df_result['boundary_region'].sum()
        logger.info(f"Marked {n_boundary} points as boundary regions (window_size={window_size})")

        return df_result

    def extract_features_for_dataframe(self, df, channels, segment_boundaries=None):
        """
        为DataFrame提取特征，支持segment边界处理

        Args:
            df: 输入DataFrame
            channels: 通道列表
            segment_boundaries: segment边界索引列表
        """
        logger.info(f"Extracting features for {len(channels)} channels across {len(self.windows)} windows")

        base = df.copy()
        feature_frames = []

        for channel in channels:
            if channel not in df.columns:
                logger.warning(f"Channel {channel} not found in DataFrame")
                continue
            signal = df[channel].values

            for window in self.windows:
                features_df = self.extract_all_features(signal, channel, window)
                feature_frames.append(features_df)

        if feature_frames:
            features_block = pd.concat(feature_frames, axis=1)
            df_result = pd.concat([base, features_block], axis=1)
        else:
            df_result = base

        # 标记segment边界区域
        if segment_boundaries is not None:
            max_window = max(self.windows) if self.windows else 60
            df_result = self.mark_segment_boundaries(df_result, segment_boundaries, max_window)

        logger.info(f"Total features created: {len(df_result.columns) - len(df.columns)}")
        return df_result


    
    def compute_differential_features(self, df: pd.DataFrame, 
                                     channels: List[str],
                                     order: int = 1) -> pd.DataFrame:
        """
        Compute differential (derivative) features
        
        Args:
            df: Input DataFrame
            channels: List of channels to process
            order: Derivative order (1 or 2)
            
        Returns:
            DataFrame with differential features added
        """
        logger.info(f"Computing {order}-order differential features")
        
        df_result = df.copy()
        
        for channel in channels:
            if channel not in df.columns:
                continue
            
            signal = df[channel].values
            
            # First derivative
            diff1 = np.gradient(signal)
            df_result[f'{channel}_diff1'] = diff1
            
            # Second derivative if requested
            if order >= 2:
                diff2 = np.gradient(diff1)
                df_result[f'{channel}_diff2'] = diff2
        
        logger.info(f"Added {len(channels) * order} differential features")
        
        return df_result
    
    def compute_cross_channel_features(self, df: pd.DataFrame, 
                                      channel_pairs: List[Tuple[str, str]]) -> pd.DataFrame:
        """
        Compute features between channel pairs (correlation, ratio, etc.)
        
        Args:
            df: Input DataFrame
            channel_pairs: List of channel name pairs
            
        Returns:
            DataFrame with cross-channel features
        """
        logger.info(f"Computing cross-channel features for {len(channel_pairs)} pairs")
        
        df_result = df.copy()
        
        for ch1, ch2 in channel_pairs:
            if ch1 not in df.columns or ch2 not in df.columns:
                continue
            
            # Ratio
            df_result[f'{ch1}_div_{ch2}'] = df[ch1] / (df[ch2] + 1e-8)
            
            # Difference
            df_result[f'{ch1}_minus_{ch2}'] = df[ch1] - df[ch2]
            
            # Product
            df_result[f'{ch1}_mult_{ch2}'] = df[ch1] * df[ch2]
            
            # Rolling correlation
            for window in [30, 60, 120]:
                corr = df[[ch1, ch2]].rolling(window=window, min_periods=2).corr().iloc[0::2, -1].values
                df_result[f'{ch1}_corr_{ch2}_w{window}'] = corr
        
        logger.info(f"Added cross-channel features")
        
        return df_result
    
    def create_feature_matrix(self, df: pd.DataFrame, 
                             channels: List[str],
                             include_cross_features: bool = False) -> Tuple[pd.DataFrame, List[str]]:
        """
        Create complete feature matrix for modeling
        
        Args:
            df: Input DataFrame with time series
            channels: List of channels to process
            include_cross_features: Whether to include cross-channel features
            
        Returns:
            Tuple of (feature DataFrame, list of feature column names)
        """
        logger.info("Creating feature matrix...")
        
        # Extract features for all channels
        df_features = self.extract_features_for_dataframe(df, channels)
        
        # Add differential features
        if COMPUTE_DERIVATIVES:
            df_features = self.compute_differential_features(
                df_features, channels, order=DERIVATIVE_ORDER
            )
        
        # Add cross-channel features if requested
        if include_cross_features and len(channels) > 1:
            # Create pairs of key channels
            pairs = [(channels[i], channels[j]) 
                    for i in range(len(channels)) 
                    for j in range(i+1, len(channels))]
            df_features = self.compute_cross_channel_features(df_features, pairs[:3])  # Limit pairs
        
        # Get feature column names (exclude metadata and original channels)
        metadata_cols = ['timestamp', 'satellite_id', 'channel_id', 'delay_flag', 
                        'parse_status', 'gap_flag', 'time_diff', 'sensor_group', 'data_end_time']
        
        feature_cols = [col for col in df_features.columns 
                       if col not in metadata_cols 
                       and col not in channels
                       and not col.endswith('源码')]
        
        logger.info(f"Feature matrix created with {len(feature_cols)} features")
        
        return df_features, feature_cols


def demonstrate_feature_engineering():
    """Demonstration of feature engineering"""
    from data_loader import TelemetryDataLoader
    from preprocessor import TimeSeriesPreprocessor
    
    # Load and preprocess data
    loader = TelemetryDataLoader(TRAIN_DIR)
    df = loader.load_by_satellite('m7')
    
    if df.empty:
        logger.error("No data loaded")
        return
    
    # Extract key channels
    df_channels = loader.extract_channel_data(df, KEY_CHANNELS)
    
    # Preprocess
    preprocessor = TimeSeriesPreprocessor()
    result = preprocessor.preprocess_pipeline(df_channels, apply_smoothing=False, split_gaps=False)
    df_processed = result['processed']
    
    print("\n" + "="*80)
    print("FEATURE ENGINEERING DEMONSTRATION")
    print("="*80)
    print(f"Input data: {len(df_processed)} points, {len(KEY_CHANNELS)} channels")
    
    # Initialize feature engineer
    engineer = FeatureEngineer(windows=[10, 30, 60])
    
    # Create feature matrix
    df_features, feature_cols = engineer.create_feature_matrix(
        df_processed, 
        KEY_CHANNELS[:2],  # Use first 2 channels for demo
        include_cross_features=True
    )
    
    print(f"\nFeature matrix: {df_features.shape}")
    print(f"Number of features: {len(feature_cols)}")
    print(f"\nSample features:")
    for col in feature_cols[:10]:
        print(f"  - {col}")
    
    # Check for NaN values
    nan_counts = df_features[feature_cols].isna().sum()
    print(f"\nFeatures with NaN values: {(nan_counts > 0).sum()}")
    
    return df_features, feature_cols


if __name__ == "__main__":
    demonstrate_feature_engineering()