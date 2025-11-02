"""
Data Loader Module
Handles loading and initial parsing of CSV telemetry data files
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging
from datetime import datetime
import glob

from config import *

# Setup logging
logging.basicConfig(level=LOG_LEVEL, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class TelemetryDataLoader:
    """
    Load and parse telemetry CSV files from satellites
    """
    
    def __init__(self, data_dir: Path):
        """
        Initialize data loader
        
        Args:
            data_dir: Directory containing CSV files
        """
        self.data_dir = Path(data_dir)
        self.file_list = self._get_file_list()
        logger.info(f"Found {len(self.file_list)} CSV files in {data_dir}")
    
    def _get_file_list(self) -> List[Path]:
        """Get list of all CSV files in directory"""
        csv_files = sorted(self.data_dir.glob("*.csv"))
        return csv_files
    
    def parse_filename(self, filename: str) -> Dict[str, str]:
        """
        Parse information from filename
        
        Filename format: mXX_0XYY_YYYYMMDDHHMMSS.csv
        Example: m11_0X11_20230913155641.csv
        
        Args:
            filename: Name of the CSV file
            
        Returns:
            Dictionary with satellite_id, sensor_group, and timestamp
        """
        parts = Path(filename).stem.split('_')
        
        info = {
            'satellite_id': parts[0],
            'sensor_group': parts[1],
            'data_end_time': datetime.strptime(parts[2], '%Y%m%d%H%M%S')
        }
        
        return info
    
    def load_single_file(self, file_path: Path, apply_filters: bool = True) -> pd.DataFrame:
        """
        Load a single CSV file
        
        Args:
            file_path: Path to CSV file
            apply_filters: Whether to apply delay_flag and parse_status filters
            
        Returns:
            DataFrame with loaded and filtered data
        """
        logger.debug(f"Loading file: {file_path.name}")
        
        try:
            # Read CSV with proper encoding
            df = pd.read_csv(file_path, encoding=FILE_ENCODING)
            
            # Rename columns to English
            df = df.rename(columns=COLUMN_MAPPING)
            
            # Parse timestamp
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            
            # Sort by timestamp
            df = df.sort_values('timestamp').reset_index(drop=True)
            
            # Add file metadata
            file_info = self.parse_filename(file_path.name)
            for key, value in file_info.items():
                df[key] = value
            
            # Apply filters if requested
            if apply_filters:
                # Remove error codes (parse_status == 1)
                if REMOVE_ERROR_CODES:
                    df = df[df['parse_status'] == 0]
                
                # Keep only delay_flag == False (16s sampling)
                if USE_DELAY_FALSE_ONLY:
                    df = df[df['delay_flag'] == False]
            
            logger.debug(f"Loaded {len(df)} rows from {file_path.name}")
            
            return df
            
        except Exception as e:
            logger.error(f"Error loading {file_path.name}: {str(e)}")
            return pd.DataFrame()
    
    def load_all_files(self, satellite_filter: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Load all CSV files and concatenate
        
        Args:
            satellite_filter: List of satellite IDs to load (e.g., ['m7', 'm8'])
                            If None, load all satellites
            
        Returns:
            Concatenated DataFrame with all data
        """
        logger.info("Loading all CSV files...")
        
        dataframes = []
        
        for file_path in self.file_list:
            file_info = self.parse_filename(file_path.name)
            
            # Apply satellite filter if specified
            if satellite_filter and file_info['satellite_id'] not in satellite_filter:
                continue
            
            df = self.load_single_file(file_path)
            
            if not df.empty:
                dataframes.append(df)
        
        if not dataframes:
            logger.error("No data loaded!")
            return pd.DataFrame()
        
        # Concatenate all dataframes
        combined_df = pd.concat(dataframes, ignore_index=True)
        combined_df = combined_df.sort_values(['satellite_id', 'timestamp']).reset_index(drop=True)
        
        logger.info(f"Total rows loaded: {len(combined_df)}")
        logger.info(f"Satellites: {combined_df['satellite_id'].unique()}")
        logger.info(f"Date range: {combined_df['timestamp'].min()} to {combined_df['timestamp'].max()}")
        
        return combined_df
    
    def load_by_satellite(self, satellite_id: str) -> pd.DataFrame:
        """
        Load all data for a specific satellite
        
        Args:
            satellite_id: Satellite identifier (e.g., 'm7')
            
        Returns:
            DataFrame with all data for that satellite
        """
        logger.info(f"Loading data for satellite {satellite_id}...")
        return self.load_all_files(satellite_filter=[satellite_id])
    
    def load_by_sensor_group(self, satellite_id: str, sensor_group: str) -> pd.DataFrame:
        """
        Load data for a specific satellite and sensor group
        
        Args:
            satellite_id: Satellite identifier (e.g., 'm7')
            sensor_group: Sensor group (e.g., '0X11')
            
        Returns:
            DataFrame with filtered data
        """
        logger.info(f"Loading data for {satellite_id} - {sensor_group}...")
        
        # Find matching files
        pattern = f"{satellite_id}_{sensor_group}_*.csv"
        matching_files = list(self.data_dir.glob(pattern))
        
        if not matching_files:
            logger.warning(f"No files found for {satellite_id} - {sensor_group}")
            return pd.DataFrame()
        
        dataframes = []
        for file_path in matching_files:
            df = self.load_single_file(file_path)
            if not df.empty:
                dataframes.append(df)
        
        if not dataframes:
            return pd.DataFrame()
        
        combined_df = pd.concat(dataframes, ignore_index=True)
        combined_df = combined_df.sort_values('timestamp').reset_index(drop=True)
        
        logger.info(f"Loaded {len(combined_df)} rows")
        
        return combined_df
    
    def get_data_summary(self, df: pd.DataFrame) -> Dict:
        """
        Generate summary statistics for loaded data
        
        Args:
            df: DataFrame to summarize
            
        Returns:
            Dictionary with summary statistics
        """
        if df.empty:
            return {}
        
        summary = {
            'total_rows': len(df),
            'satellites': df['satellite_id'].unique().tolist(),
            'num_satellites': df['satellite_id'].nunique(),
            'date_range': {
                'start': df['timestamp'].min(),
                'end': df['timestamp'].max(),
                'duration_days': (df['timestamp'].max() - df['timestamp'].min()).days
            },
            'channels': {}
        }
        
        # Get available channels (excluding metadata columns)
        metadata_cols = ['timestamp', 'channel_id', 'delay_flag', 'parse_status', 
                        'satellite_id', 'sensor_group', 'data_end_time']
        channel_cols = [col for col in df.columns if col not in metadata_cols and not col.endswith('源码')]
        
        # Channel statistics
        for channel in channel_cols:
            if channel in df.columns and pd.api.types.is_numeric_dtype(df[channel]):
                summary['channels'][channel] = {
                    'count': df[channel].notna().sum(),
                    'mean': df[channel].mean(),
                    'std': df[channel].std(),
                    'min': df[channel].min(),
                    'max': df[channel].max(),
                    'missing_pct': (df[channel].isna().sum() / len(df)) * 100
                }
        
        return summary
    
    def extract_channel_data(self, df: pd.DataFrame, channels: List[str]) -> pd.DataFrame:
        """
        Extract specific channels from dataframe
        
        Args:
            df: Source dataframe
            channels: List of channel names to extract
            
        Returns:
            DataFrame with timestamp and specified channels only
        """
        # Get metadata columns
        meta_cols = ['timestamp', 'satellite_id']
        
        # Get available channels
        available_channels = [ch for ch in channels if ch in df.columns]
        
        if not available_channels:
            logger.warning(f"None of the requested channels found in dataframe")
            return pd.DataFrame()
        
        # Select columns
        selected_cols = meta_cols + available_channels
        result_df = df[selected_cols].copy()
        
        logger.info(f"Extracted {len(available_channels)} channels: {available_channels}")
        
        return result_df


def demonstrate_loader():
    """Demonstration of data loader functionality"""
    
    # Initialize loader
    loader = TelemetryDataLoader(TRAIN_DIR)
    
    # Load all data
    all_data = loader.load_all_files()
    
    if all_data.empty:
        logger.error("No data loaded. Check if CSV files exist in data/train directory")
        return
    
    # Print summary
    summary = loader.get_data_summary(all_data)
    print("\n" + "="*80)
    print("DATA SUMMARY")
    print("="*80)
    print(f"Total rows: {summary['total_rows']:,}")
    print(f"Satellites: {', '.join(summary['satellites'])}")
    print(f"Date range: {summary['date_range']['start']} to {summary['date_range']['end']}")
    print(f"Duration: {summary['date_range']['duration_days']} days")
    print(f"\nChannels found: {len(summary['channels'])}")
    
    for channel, stats in list(summary['channels'].items())[:5]:  # Show first 5
        print(f"\n{channel}:")
        print(f"  Count: {stats['count']:,}")
        print(f"  Mean: {stats['mean']:.6f}")
        print(f"  Std: {stats['std']:.6f}")
        print(f"  Range: [{stats['min']:.6f}, {stats['max']:.6f}]")
    
    # Extract key channels
    key_data = loader.extract_channel_data(all_data, KEY_CHANNELS)
    print(f"\nExtracted key channels: {key_data.shape}")
    
    return all_data, key_data


if __name__ == "__main__":
    # Run demonstration
    demonstrate_loader()