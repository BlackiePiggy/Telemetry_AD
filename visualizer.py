"""
Visualization Module
Create plots for time series, anomaly scores, and analysis results
"""

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import logging
from pathlib import Path

from config import *

logger = logging.getLogger(__name__)

# Set matplotlib style
plt.style.use('seaborn-v0_8-darkgrid' if 'seaborn-v0_8-darkgrid' in plt.style.available else 'default')


class Visualizer:
    """
    Create visualizations for time series and anomaly detection results
    """
    
    def __init__(self, output_dir: Path = FIGURE_DIR):
        """
        Initialize visualizer
        
        Args:
            output_dir: Directory to save figures
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Configure matplotlib for English text
        plt.rcParams['font.family'] = 'DejaVu Sans'
        plt.rcParams['axes.unicode_minus'] = False
        
        logger.info(f"Initialized visualizer, output directory: {output_dir}")
    
    def plot_time_series(self, timestamps: pd.Series, 
                        signals: Dict[str, np.ndarray],
                        title: str = "Time Series Data",
                        filename: Optional[str] = None,
                        figsize: Tuple = SUBPLOT_SIZE) -> None:
        """
        Plot multiple time series
        
        Args:
            timestamps: Timestamp series
            signals: Dictionary of {name: signal_array}
            title: Plot title
            filename: Filename to save (None = display only)
            figsize: Figure size
        """
        n_signals = len(signals)
        
        fig, axes = plt.subplots(n_signals, 1, figsize=(figsize[0], figsize[1] * n_signals))
        if n_signals == 1:
            axes = [axes]
        
        for ax, (name, signal) in zip(axes, signals.items()):
            ax.plot(timestamps, signal, color=COLOR_NORMAL, alpha=0.8, linewidth=0.5)
            ax.set_ylabel(name, fontsize=10)
            ax.grid(True, alpha=0.3)
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        axes[-1].set_xlabel('Time', fontsize=12)
        fig.suptitle(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if filename:
            save_path = self.output_dir / filename
            plt.savefig(save_path, dpi=FIGURE_DPI, bbox_inches='tight')
            logger.info(f"Saved plot to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_smoothing_comparison(self, timestamps: pd.Series,
                                 original: np.ndarray,
                                 smoothed: Dict[str, np.ndarray],
                                 channel_name: str,
                                 filename: Optional[str] = None) -> None:
        """
        Compare original and smoothed signals
        
        Args:
            timestamps: Timestamp series
            original: Original signal
            smoothed: Dictionary of {window: smoothed_signal}
            channel_name: Name of the channel
            filename: Filename to save
        """
        fig, ax = plt.subplots(figsize=SUBPLOT_SIZE)
        
        # Plot original
        ax.plot(timestamps, original, color=COLOR_RAW, alpha=0.5, 
               linewidth=0.5, label='Original')
        
        # Plot smoothed versions
        colors = plt.cm.viridis(np.linspace(0, 0.9, len(smoothed)))
        for (window, signal), color in zip(smoothed.items(), colors):
            ax.plot(timestamps, signal, color=color, alpha=0.8, 
                   linewidth=1.5, label=f'Smoothed (window={window})')
        
        ax.set_xlabel('Time', fontsize=12)
        ax.set_ylabel(channel_name, fontsize=12)
        ax.set_title(f'Smoothing Comparison: {channel_name}', fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
        plt.tight_layout()
        
        if filename:
            save_path = self.output_dir / filename
            plt.savefig(save_path, dpi=FIGURE_DPI, bbox_inches='tight')
            logger.info(f"Saved smoothing comparison to {save_path}")
        else:
            plt.show()
        
        plt.close()

    def plot_anomaly_detection(self, timestamps: pd.Series,
                               original_signal: np.ndarray,
                               anomaly_scores: np.ndarray,
                               threshold: float,
                               anomalies: np.ndarray,
                               channel_name: str,
                               filename: Optional[str] = None,
                               figsize: Tuple = FIGURE_SIZE,
                               raw_signal: Optional[np.ndarray] = None,
                               boundary_mask: Optional[np.ndarray] = None) -> None:
        """
        Plot original signal with anomaly scores and detections

        Args:
            timestamps: Timestamp series
            original_signal: Processed/smoothed time series
            anomaly_scores: Anomaly scores (may contain NaN for excluded regions)
            threshold: Detection threshold
            anomalies: Anomaly indicators (-1=excluded, 0=normal, 1=anomaly)
            channel_name: Name of the channel
            filename: Filename to save
            figsize: Figure size
            raw_signal: Optional raw signal before smoothing
            boundary_mask: Optional mask for boundary regions
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize,
                                       gridspec_kw={'height_ratios': [2, 1]})

        # Plot 1: Signal(s) with anomaly overlay

        # If raw_signal is provided, show both raw and smoothed
        if raw_signal is not None:
            # NaN会自动断开连接
            ax1.plot(timestamps, raw_signal, color='#95a5a6',
                     alpha=0.4, linewidth=0.6, label='Raw Signal',
                     zorder=1)

            ax1.plot(timestamps, original_signal, color=COLOR_NORMAL,
                     alpha=0.8, linewidth=1.2, label='Smoothed Signal',
                     zorder=2)
        else:
            ax1.plot(timestamps, original_signal, color=COLOR_NORMAL,
                     alpha=0.7, linewidth=0.8, label='Signal',
                     zorder=1)

        # Highlight different regions
        anomaly_mask = anomalies == 1
        excluded_mask = anomalies == -1

        # 标记边界区域（灰色背景）
        if boundary_mask is not None and np.any(boundary_mask):
            for i in range(len(timestamps)):
                if boundary_mask[i]:
                    ax1.axvspan(timestamps.iloc[i],
                                timestamps.iloc[min(i + 1, len(timestamps) - 1)],
                                alpha=0.1, color='gray', zorder=0)

        # 标记检测到的异常
        if np.any(anomaly_mask):
            valid_anomalies = anomaly_mask & (anomalies != -1)
            ax1.scatter(timestamps[valid_anomalies], original_signal[valid_anomalies],
                        color=COLOR_ANOMALY, s=15, alpha=0.6,
                        label='Detected Anomalies', zorder=5,
                        edgecolors='darkred', linewidths=0.5)

        ax1.set_ylabel(channel_name, fontsize=12, fontweight='bold')

        title_text = f'Anomaly Detection: {channel_name}'
        if raw_signal is not None:
            title_text += ' (Raw vs Smoothed)'

        ax1.set_title(title_text, fontsize=14, fontweight='bold')
        ax1.legend(loc='best', fontsize=9, framealpha=0.9)
        ax1.grid(True, alpha=0.3)

        # Plot 2: Anomaly scores (NaN会自动不显示)
        ax2.plot(timestamps, anomaly_scores, color=COLOR_NORMAL,
                 alpha=0.8, linewidth=1, label='Anomaly Score')
        ax2.axhline(y=threshold, color=COLOR_THRESHOLD, linestyle='--',
                    linewidth=2, label=f'Threshold ({threshold:.4f})')

        # Fill anomalous regions
        if np.any(anomaly_mask):
            # 只填充有效的异常区域（不包括excluded）
            valid_anomalies = anomaly_mask & (anomalies != -1)
            ax2.fill_between(timestamps, 0, anomaly_scores,
                             where=valid_anomalies, color=COLOR_ANOMALY,
                             alpha=0.3, label='Detected as Anomaly')

        # 标记排除区域
        if np.any(excluded_mask):
            ax2.fill_between(timestamps, 0, 1,
                             where=excluded_mask, color='lightgray',
                             alpha=0.5, label='Excluded (Boundary/Gap)',
                             transform=ax2.get_xaxis_transform())

        ax2.set_xlabel('Time', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Anomaly Score', fontsize=12, fontweight='bold')
        ax2.legend(loc='best', fontsize=8, framealpha=0.9)
        ax2.grid(True, alpha=0.3)

        # Format dates
        for ax in [ax1, ax2]:
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d %H:%M'))
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

        plt.tight_layout()

        if filename:
            save_path = self.output_dir / filename
            plt.savefig(save_path, dpi=FIGURE_DPI, bbox_inches='tight')
            logger.info(f"Saved anomaly detection plot to {save_path}")
        else:
            plt.show()

        plt.close()

    def plot_training_history(self, train_losses: List[float],
                             val_losses: List[float],
                             filename: Optional[str] = None) -> None:
        """
        Plot training and validation losses
        
        Args:
            train_losses: Training losses
            val_losses: Validation losses
            filename: Filename to save
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        epochs = range(1, len(train_losses) + 1)
        
        ax.plot(epochs, train_losses, color=COLOR_NORMAL, 
               linewidth=2, marker='o', markersize=4, label='Training Loss')
        ax.plot(epochs, val_losses, color=COLOR_ANOMALY, 
               linewidth=2, marker='s', markersize=4, label='Validation Loss')
        
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Loss', fontsize=12)
        ax.set_title('Training History', fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=11)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if filename:
            save_path = self.output_dir / filename
            plt.savefig(save_path, dpi=FIGURE_DPI, bbox_inches='tight')
            logger.info(f"Saved training history to {save_path}")
        else:
            plt.show()
        
        plt.close()

    def plot_multi_channel_anomalies(self, timestamps: pd.Series,
                                     signals: Dict[str, np.ndarray],
                                     anomalies: np.ndarray,
                                     filename: Optional[str] = None) -> None:
        """
        Plot multiple channels with shared anomaly overlay
        Handles NaN values and excluded regions properly

        Args:
            timestamps: Timestamp series
            signals: Dictionary of {channel_name: signal}
            anomalies: Anomaly indicators (-1=excluded, 0=normal, 1=anomaly)
            filename: Filename to save
        """
        n_channels = len(signals)
        fig, axes = plt.subplots(n_channels, 1,
                                 figsize=(15, 4 * n_channels),
                                 sharex=True)

        if n_channels == 1:
            axes = [axes]

        anomaly_mask = anomalies == 1
        excluded_mask = anomalies == -1

        for ax, (channel_name, signal) in zip(axes, signals.items()):
            # Plot signal (NaN will automatically create breaks)
            ax.plot(timestamps, signal, color=COLOR_NORMAL,
                    alpha=0.7, linewidth=0.8, label='Signal')

            # Highlight anomalies
            if np.any(anomaly_mask):
                # Create shaded regions for anomalies
                in_anomaly = False
                for i in range(len(timestamps)):
                    if anomaly_mask[i] and not in_anomaly:
                        anomaly_start = i
                        in_anomaly = True
                    elif (not anomaly_mask[i] or i == len(timestamps) - 1) and in_anomaly:
                        anomaly_end = i
                        # Only shade if signal is not all NaN in this region
                        if not np.isnan(signal[anomaly_start:anomaly_end]).all():
                            ax.axvspan(timestamps.iloc[anomaly_start],
                                       timestamps.iloc[min(anomaly_end, len(timestamps) - 1)],
                                       alpha=0.2, color=COLOR_ANOMALY,
                                       label='Anomaly' if anomaly_start == np.where(anomaly_mask)[0][0] else '')
                        in_anomaly = False

            # Highlight excluded regions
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
                                   label='Excluded' if excluded_start == np.where(excluded_mask)[0][0] else '')
                        in_excluded = False

            ax.set_ylabel(channel_name, fontsize=11)
            ax.grid(True, alpha=0.3)

            # Set y limits using valid data only
            valid_signal = signal[~np.isnan(signal)]
            if len(valid_signal) > 0:
                y_range = valid_signal.max() - valid_signal.min()
                if y_range > 0:
                    ax.set_ylim(valid_signal.min() - 0.1 * y_range,
                                valid_signal.max() + 0.1 * y_range)

            # Only show legend on first subplot
            if ax == axes[0]:
                ax.legend(loc='upper right', fontsize=9)

        axes[-1].set_xlabel('Time', fontsize=12)
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d %H:%M'))
        plt.setp(axes[-1].xaxis.get_majorticklabels(), rotation=45, ha='right')

        fig.suptitle('Multi-Channel Anomaly Detection', fontsize=14, fontweight='bold')
        plt.tight_layout()

        if filename:
            save_path = self.output_dir / filename
            plt.savefig(save_path, dpi=FIGURE_DPI, bbox_inches='tight')
            logger.info(f"Saved multi-channel plot to {save_path}")
        else:
            plt.show()

        plt.close()
    
    def plot_score_distribution(self, scores: np.ndarray,
                               threshold: float,
                               filename: Optional[str] = None) -> None:
        """
        Plot distribution of anomaly scores
        
        Args:
            scores: Anomaly scores
            threshold: Detection threshold
            filename: Filename to save
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Histogram
        ax.hist(scores, bins=50, color=COLOR_NORMAL, alpha=0.7, 
               edgecolor='black', label='Score Distribution')
        
        # Threshold line
        ax.axvline(x=threshold, color=COLOR_THRESHOLD, linestyle='--', 
                  linewidth=2, label=f'Threshold ({threshold:.4f})')
        
        ax.set_xlabel('Anomaly Score', fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        ax.set_title('Anomaly Score Distribution', fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=11)
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if filename:
            save_path = self.output_dir / filename
            plt.savefig(save_path, dpi=FIGURE_DPI, bbox_inches='tight')
            logger.info(f"Saved score distribution to {save_path}")
        else:
            plt.show()
        
        plt.close()

    def plot_anomaly_detection_with_residual(self, timestamps: pd.Series,
                                             smoothed_signal: np.ndarray,
                                             raw_signal: np.ndarray,
                                             anomaly_scores: np.ndarray,
                                             threshold: float,
                                             anomalies: np.ndarray,
                                             channel_name: str,
                                             filename: Optional[str] = None,
                                             figsize: Tuple = (15, 10)) -> None:
        """
        Plot with three subplots: raw vs smoothed, residual, and anomaly scores

        Args:
            timestamps: Timestamp series
            smoothed_signal: Smoothed signal used for detection
            raw_signal: Original raw signal
            anomaly_scores: Anomaly scores
            threshold: Detection threshold
            anomalies: Binary anomaly indicators
            channel_name: Name of the channel
            filename: Filename to save
            figsize: Figure size
        """
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=figsize,
                                            gridspec_kw={'height_ratios': [2, 1, 1]})

        anomaly_mask = anomalies == 1

        # Plot 1: Raw vs Smoothed
        ax1.plot(timestamps, raw_signal, color='#95a5a6',
                 alpha=0.4, linewidth=0.6, label='Raw Signal')
        ax1.plot(timestamps, smoothed_signal, color=COLOR_NORMAL,
                 alpha=0.8, linewidth=1.2, label='Smoothed Signal')

        if np.any(anomaly_mask):
            ax1.scatter(timestamps[anomaly_mask], smoothed_signal[anomaly_mask],
                        color=COLOR_ANOMALY, s=15, alpha=0.6,
                        label='Detected Anomalies', zorder=5)

        ax1.set_ylabel(channel_name, fontsize=11, fontweight='bold')
        ax1.set_title(f'Anomaly Detection: {channel_name} (Raw vs Smoothed)',
                      fontsize=13, fontweight='bold')
        ax1.legend(loc='best', fontsize=9)
        ax1.grid(True, alpha=0.3)

        # Plot 2: Residual (difference between raw and smoothed)
        residual = raw_signal - smoothed_signal
        ax2.plot(timestamps, residual, color='#34495e', alpha=0.7, linewidth=0.8)
        ax2.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
        ax2.fill_between(timestamps, 0, residual, alpha=0.3, color='#34495e')

        ax2.set_ylabel('Residual\n(Raw - Smoothed)', fontsize=10, fontweight='bold')
        ax2.set_title('Smoothing Residual (Noise Removed)', fontsize=11)
        ax2.grid(True, alpha=0.3)

        # Plot 3: Anomaly scores
        ax3.plot(timestamps, anomaly_scores, color=COLOR_NORMAL,
                 alpha=0.8, linewidth=1, label='Anomaly Score')
        ax3.axhline(y=threshold, color=COLOR_THRESHOLD, linestyle='--',
                    linewidth=2, label=f'Threshold ({threshold:.4f})')

        if np.any(anomaly_mask):
            ax3.fill_between(timestamps, 0, anomaly_scores,
                             where=anomaly_mask, color=COLOR_ANOMALY,
                             alpha=0.3, label='Detected as Anomaly')

        ax3.set_xlabel('Time', fontsize=11, fontweight='bold')
        ax3.set_ylabel('Anomaly Score', fontsize=10, fontweight='bold')
        ax3.legend(loc='best', fontsize=9)
        ax3.grid(True, alpha=0.3)

        # Format dates
        for ax in [ax1, ax2, ax3]:
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d %H:%M'))
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

        plt.tight_layout()

        if filename:
            save_path = self.output_dir / filename
            plt.savefig(save_path, dpi=FIGURE_DPI, bbox_inches='tight')
            logger.info(f"Saved detailed anomaly plot to {save_path}")
        else:
            plt.show()

        plt.close()


def demonstrate_visualization():
    """Demonstrate visualization capabilities"""
    
    print("\n" + "="*80)
    print("VISUALIZATION DEMONSTRATION")
    print("="*80)
    
    # Create dummy data
    n_samples = 1000
    timestamps = pd.date_range(start='2024-01-01', periods=n_samples, freq='16S')
    
    # Generate signals
    t = np.linspace(0, 10, n_samples)
    signal1 = np.sin(t) + np.random.randn(n_samples) * 0.1
    signal2 = np.cos(t) + np.random.randn(n_samples) * 0.1
    
    # Add anomalies
    anomaly_indices = [200, 201, 202, 600, 601, 800, 801, 802, 803]
    signal1[anomaly_indices] += 2
    
    # Generate anomaly scores
    anomaly_scores = np.abs(np.random.randn(n_samples)) * 0.5
    anomaly_scores[anomaly_indices] += 2
    threshold = 1.5
    anomalies = (anomaly_scores > threshold).astype(int)
    
    # Initialize visualizer
    viz = Visualizer()
    
    # Test plots
    print("\n1. Plotting time series...")
    viz.plot_time_series(
        pd.Series(timestamps),
        {'Signal 1': signal1, 'Signal 2': signal2},
        title="Test Time Series",
        filename="demo_time_series.png"
    )
    
    print("2. Plotting anomaly detection...")
    viz.plot_anomaly_detection(
        pd.Series(timestamps),
        signal1,
        anomaly_scores,
        threshold,
        anomalies,
        "Test Channel",
        filename="demo_anomaly_detection.png"
    )
    
    print("3. Plotting score distribution...")
    viz.plot_score_distribution(
        anomaly_scores,
        threshold,
        filename="demo_score_distribution.png"
    )
    
    print(f"\nPlots saved to: {viz.output_dir}")


if __name__ == "__main__":
    demonstrate_visualization()