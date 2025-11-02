"""
Configuration file for Hydrogen Atomic Clock Anomaly Detection System
All constants, paths, and hyperparameters are defined here
"""

import os
from pathlib import Path

# ============================================================================
# Path Configuration
# ============================================================================
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "../data"
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"
OUTPUT_DIR = BASE_DIR / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
MODEL_DIR = OUTPUT_DIR / "models"
PROCESSED_DIR = OUTPUT_DIR / "processed_data"

# Create directories if they don't exist
for dir_path in [OUTPUT_DIR, FIGURE_DIR, MODEL_DIR, PROCESSED_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# ============================================================================
# Data Configuration
# ============================================================================
# File encoding
FILE_ENCODING = 'GB2312'

# Satellite IDs
SATELLITE_IDS = ['m7', 'm8', 'm9', 'm10', 'm11', 'm12', 'm15', 'm16', 'm21', 'm22', 'm25']

# Sensor groups and their channels
SENSOR_GROUPS = {
    '0X11': [
        'High Voltage Source Current-M017PI004',
        'Second Harmonic Amplitude-M017PV002',
        'Varactor Diode Voltage-M017PV003',
        'Crystal Oscillator Voltage-M017PV005',
        'Lock Indicator-M017PV006'
    ],
    '0X12': [
        'Ionization Bubble Light Intensity-M018PV010',
        'Power Supply Voltage-M018PV009'
    ],
    '0X16': [
        'Thermistor-M022RT011'
    ],
    '0X17': [
        'Cavity Temperature-M023PT008'
    ]
}

# Key channels for anomaly detection (5 most important channels)
KEY_CHANNELS = [
    'Crystal Oscillator Voltage-M017PV005',      # Channel 1
    'Varactor Diode Voltage-M017PV003',          # Channel 2
    'High Voltage Source Current-M017PI004',     # Channel 3
    'Ionization Bubble Light Intensity-M018PV010', # Channel 4
    'Second Harmonic Amplitude-M017PV002'        # Channel 5
]

# Column name mappings (Chinese to English)
COLUMN_MAPPING = {
    '星上时间': 'timestamp',
    '通道号(0:一体机;1:扩频应答机;2:扩频它星;4:Ka)': 'channel_id',
    '延时标识': 'delay_flag',
    '解析状态(0:正常;1:误码)': 'parse_status',
    '氢钟A高压源电流-直-M017PI004': 'High Voltage Source Current-M017PI004',
    '氢钟A二次谐波幅度-直-M017PV002': 'Second Harmonic Amplitude-M017PV002',
    '氢钟A变容二极管电压-直-M017PV003': 'Varactor Diode Voltage-M017PV003',
    '氢钟A晶振压控电压-直-M017PV005': 'Crystal Oscillator Voltage-M017PV005',
    '氢钟A锁定指示-直-M017PV006': 'Lock Indicator-M017PV006',
    '氢钟A电离泡光强-直-M018PV010': 'Ionization Bubble Light Intensity-M018PV010',
    '氢钟A供电电压-直-M018PV009': 'Power Supply Voltage-M018PV009',
    '氢钟A-热敏-M022RT011': 'Thermistor-M022RT011',
    '氢钟A腔温-直-M023PT008': 'Cavity Temperature-M023PT008'
}

# ============================================================================
# Preprocessing Configuration
# ============================================================================
# Filtering
USE_DELAY_FALSE_ONLY = True  # Use only delay_flag=False (16s sampling)
REMOVE_ERROR_CODES = True    # Remove rows with parse_status=1

# Sampling and interpolation
TARGET_SAMPLING_RATE = 16  # seconds
MAX_GAP_FOR_INTERPOLATION = 300  # seconds (5 minutes)
INTERPOLATION_METHOD = 'linear'  # or 'cubic', 'quadratic'

# Smoothing (moving average)
SMOOTHING_WINDOWS = [5, 10, 20, 50]  # Multiple window sizes for trend extraction
DEFAULT_SMOOTHING_WINDOW = 20  # Main smoothing window

# ============================================================================
# Feature Engineering Configuration
# ============================================================================
# Statistical feature windows (in number of points, not time)
FEATURE_WINDOWS = [10, 30, 60, 120, 240]  # Short to long term patterns

# Statistical features to compute
STATISTICAL_FEATURES = [
    'mean',
    'std',
    'min',
    'max',
    'median',
    'q25',  # 25th percentile
    'q75',  # 75th percentile
    'skewness',
    'kurtosis',
    'trend_slope',  # Linear trend slope
    'range',  # max - min
    'iqr',  # Interquartile range
]

# Derivative features
COMPUTE_DERIVATIVES = True
DERIVATIVE_ORDER = 1  # First order derivative

# ============================================================================
# Model Configuration
# ============================================================================
# Model type selection
MODEL_TYPE = 'TCN'  # Options: 'TCN', 'LSTM', 'GRU', 'TRANSFORMER'

# Sequence configuration
SEQUENCE_LENGTH = 100  # Number of time steps for model input
PREDICTION_HORIZON = 1  # For reconstruction, typically 1

# Train/validation split
TRAIN_VAL_SPLIT = 0.8
RANDOM_SEED = 42

# TCN Architecture
TCN_CONFIG = {
    'input_channels': None,  # Will be set based on features
    'num_channels': [64, 64, 128, 128],  # Channels in each layer
    'kernel_size': 3,
    'dropout': 0.2,
    'activation': 'relu'
}

# LSTM Architecture
LSTM_CONFIG = {
    'hidden_size': 256,
    'num_layers': 3,
    'dropout': 0.2,
    'bidirectional': False
}

# Training configuration
TRAINING_CONFIG = {
    'batch_size': 64,
    'epochs': 100,
    'learning_rate': 0.001,
    'early_stopping_patience': 15,
    'lr_scheduler_patience': 5,
    'lr_scheduler_factor': 0.5,
    'weight_decay': 1e-5,
    'gradient_clip': 1.0
}

# ============================================================================
# Anomaly Detection Configuration
# ============================================================================
# Reconstruction error metrics
ANOMALY_METRICS = [
    'mse',  # Mean squared error
    'mae',  # Mean absolute error
    'euclidean',  # Euclidean distance
]

# Anomaly threshold methods
THRESHOLD_METHOD = 'fixed'  # Options: 'percentile', 'iqr', 'zscore','fixed'
THRESHOLD_PERCENTILE = 95  # For percentile method
THRESHOLD_IQR_MULTIPLIER = 0.5  # For IQR method
THRESHOLD_ZSCORE = 1.0  # For z-score method
THRESHOLD_FIXED_VALUE = 4.0 #4.0除了drifr都有效

# Sliding window for anomaly score smoothing
ANOMALY_SCORE_SMOOTHING_WINDOW = 10

# ============================================================================
# Visualization Configuration
# ============================================================================
# Figure settings
FIGURE_DPI = 150
FIGURE_SIZE = (15, 10)
SUBPLOT_SIZE = (15, 4)

# Colors
COLOR_NORMAL = '#2E86AB'
COLOR_ANOMALY = '#A23B72'
COLOR_THRESHOLD = '#F18F01'
COLOR_SMOOTH = '#C73E1D'
COLOR_RAW = '#6C757D'

# Plot settings
PLOT_MAX_POINTS = 10000  # Downsample if more points for visualization
SHOW_CONFIDENCE_INTERVAL = True
CONFIDENCE_LEVEL = 0.95

# ============================================================================
# Known Anomaly Information (for validation)
# ============================================================================
KNOWN_ANOMALIES = {
    'm11': {
        'description': 'Second harmonic amplitude fluctuations starting Oct 2019, every 3 months',
        'start_date': '2019-10-01',
        'channels_affected': ['Second Harmonic Amplitude-M017PV002']
    },
    'm11_2': {
        'description': 'Accelerating decline in second harmonic, declining high voltage current starting July 2022',
        'start_date': '2022-07-01',
        'channels_affected': [
            'Second Harmonic Amplitude-M017PV002',
            'High Voltage Source Current-M017PI004',
            'Ionization Bubble Light Intensity-M018PV010'
        ]
    }
}

# ============================================================================
# Logging Configuration
# ============================================================================
LOG_LEVEL = 'INFO'  # Options: 'DEBUG', 'INFO', 'WARNING', 'ERROR'
LOG_FILE = OUTPUT_DIR / 'pipeline.log'

# ============================================================================
# Performance Configuration
# ============================================================================
NUM_WORKERS = 4  # For data loading
USE_GPU = True  # Use GPU if available
CACHE_PROCESSED_DATA = True  # Cache preprocessed data