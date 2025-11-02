"""
Enhanced Standalone Model Training Script
Train anomaly detection models with detailed progress tracking
"""

import numpy as np
import pandas as pd
import torch
from pathlib import Path
import logging
import json
from datetime import datetime
import argparse
import sys

from config import *
from model import create_model
from trainer import EnhancedModelTrainer  # Use enhanced trainer
from visualizer import Visualizer

# Setup logging
logging.basicConfig(
    level=LOG_LEVEL,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(OUTPUT_DIR / 'train_enhanced.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def print_banner(text: str, char: str = '='):
    """Print a banner"""
    print(f"\n{char*80}")
    print(f"  {text}")
    print(f"{char*80}\n")


def train_model_enhanced(
    data_path: str,
    satellite_id: str = 'm7',
    model_type: str = 'LSTM',
    epochs: int = None,
    batch_size: int = None,
    learning_rate: float = None,
    seq_length: int = None,
    save_model: bool = True,
    verbose: bool = True
) -> dict:
    """
    Enhanced standalone training function with detailed progress
    
    Args:
        data_path: Path to normalized data file (.npy or .csv)
        satellite_id: Satellite identifier
        model_type: Model type ('TCN', 'LSTM', 'GRU')
        epochs: Number of training epochs (None = use config)
        batch_size: Batch size (None = use config)
        learning_rate: Learning rate (None = use config)
        seq_length: Sequence length (None = use config)
        save_model: Whether to save trained model
        verbose: Whether to show detailed progress
        
    Returns:
        Dictionary with training results
    """
    
    if verbose:
        print_banner("🚀 ENHANCED MODEL TRAINING", '=')
        print(f"📋 Configuration:")
        print(f"   Satellite:     {satellite_id}")
        print(f"   Model:         {model_type}")
        print(f"   Data:          {data_path}")
        print(f"   Verbose:       {verbose}")
    
    logger.info("="*80)
    logger.info("ENHANCED MODEL TRAINING")
    logger.info("="*80)
    logger.info(f"Satellite: {satellite_id}")
    logger.info(f"Model type: {model_type}")
    logger.info(f"Data path: {data_path}")
    
    # Set parameters
    epochs = epochs or TRAINING_CONFIG['epochs']
    batch_size = batch_size or TRAINING_CONFIG['batch_size']
    learning_rate = learning_rate or TRAINING_CONFIG['learning_rate']
    seq_length = seq_length or SEQUENCE_LENGTH
    
    if verbose:
        print(f"\n⚙️  Training Parameters:")
        print(f"   Epochs:          {epochs}")
        print(f"   Batch size:      {batch_size}")
        print(f"   Learning rate:   {learning_rate}")
        print(f"   Sequence length: {seq_length}")
    
    logger.info(f"Training parameters:")
    logger.info(f"  Epochs: {epochs}")
    logger.info(f"  Batch size: {batch_size}")
    logger.info(f"  Learning rate: {learning_rate}")
    logger.info(f"  Sequence length: {seq_length}")
    
    # ========================================================================
    # STEP 1: LOADING DATA
    # ========================================================================
    if verbose:
        print_banner("📂 STEP 1: LOADING DATA", '─')
    
    logger.info("STEP 1: LOADING DATA")
    
    data_path = Path(data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")
    
    if verbose:
        print(f"Loading from: {data_path.name}")
    
    if data_path.suffix == '.npy':
        data = np.load(data_path)
        if verbose:
            print(f"✓ Loaded NumPy array")
        logger.info(f"Loaded NumPy array from {data_path.name}")
    elif data_path.suffix == '.csv':
        df = pd.read_csv(data_path)
        # Remove non-numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        data = df[numeric_cols].values
        if verbose:
            print(f"✓ Loaded CSV with {len(numeric_cols)} numeric columns")
        logger.info(f"Loaded CSV from {data_path.name}")
        logger.info(f"  Using {len(numeric_cols)} numeric columns")
    else:
        raise ValueError(f"Unsupported file format: {data_path.suffix}")
    
    if verbose:
        print(f"\n📊 Data Statistics:")
        print(f"   Shape:       {data.shape}")
        print(f"   Samples:     {data.shape[0]:,}")
        print(f"   Features:    {data.shape[1]}")
        print(f"   Data range:  [{np.min(data):.6f}, {np.max(data):.6f}]")
        print(f"   Mean:        {np.mean(data):.6f}")
        print(f"   Std:         {np.std(data):.6f}")
    
    logger.info(f"Data shape: {data.shape}")
    logger.info(f"Data range: [{np.min(data):.6f}, {np.max(data):.6f}]")
    
    # Data quality checks
    nan_count = np.sum(np.isnan(data))
    inf_count = np.sum(np.isinf(data))
    
    if nan_count > 0 or inf_count > 0:
        if verbose:
            print(f"\n⚠️  Data Quality Issues:")
        if nan_count > 0:
            if verbose:
                print(f"   NaN values:  {nan_count:,} ({nan_count/data.size*100:.2f}%)")
            logger.warning(f"Found {nan_count} NaN values, replacing with 0")
            data = np.nan_to_num(data, nan=0.0)
        
        if inf_count > 0:
            if verbose:
                print(f"   Inf values:  {inf_count:,} ({inf_count/data.size*100:.2f}%)")
            logger.warning(f"Found {inf_count} infinite values, replacing")
            data = np.nan_to_num(data, posinf=1e10, neginf=-1e10)
        
        if verbose:
            print(f"   ✓ Issues resolved")
    else:
        if verbose:
            print(f"\n✓ Data quality: No NaN or Inf values")
    
    # ========================================================================
    # STEP 2: CREATING MODEL
    # ========================================================================
    if verbose:
        print_banner("🧠 STEP 2: CREATING MODEL", '─')
    
    logger.info("STEP 2: CREATING MODEL")
    
    input_dim = data.shape[1]
    
    if verbose:
        print(f"Model Configuration:")
        print(f"   Type:         {model_type}")
        print(f"   Input dim:    {input_dim}")
    
    logger.info(f"Input dimension: {input_dim}")
    
    device = 'cuda' if torch.cuda.is_available() and USE_GPU else 'cpu'
    
    if verbose:
        print(f"   Device:       {device}")
        if device == 'cuda':
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"   GPU:          {gpu_name}")
            print(f"   GPU Memory:   {gpu_memory:.2f} GB")
    
    logger.info(f"Device: {device}")
    if device == 'cuda':
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    model = create_model(
        model_type, 
        input_dim, 
        TCN_CONFIG if model_type == 'TCN' else LSTM_CONFIG
    )
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    if verbose:
        print(f"\n📐 Model Architecture:")
        print(f"   Total params:      {total_params:,}")
        print(f"   Trainable params:  {trainable_params:,}")
        print(f"   Model size:        ~{total_params * 4 / 1024 / 1024:.2f} MB")
    
    # ========================================================================
    # STEP 3: PREPARING DATA LOADERS
    # ========================================================================
    if verbose:
        print_banner("🔄 STEP 3: PREPARING DATA", '─')
    
    logger.info("STEP 3: PREPARING DATA LOADERS")
    
    trainer = EnhancedModelTrainer(model, device, verbose=verbose)
    
    train_loader, val_loader = trainer.prepare_data(
        data,
        seq_length=seq_length,
        train_split=TRAIN_VAL_SPLIT,
        batch_size=batch_size,
        stride=1
    )
    
    logger.info(f"Train sequences: {len(train_loader.dataset)}")
    logger.info(f"Val sequences: {len(val_loader.dataset)}")
    
    # ========================================================================
    # STEP 4: TRAINING MODEL
    # ========================================================================
    if verbose:
        print_banner("🏋️  STEP 4: TRAINING MODEL", '─')
    
    logger.info("STEP 4: TRAINING MODEL")
    
    start_time = datetime.now()
    
    model_save_path = None
    if save_model:
        model_save_path = str(MODEL_DIR / f"{satellite_id}_{model_type}_model.pth")
    
    history = trainer.train(
        train_loader,
        val_loader,
        epochs=epochs,
        learning_rate=learning_rate,
        model_type=model_type,
        save_path=model_save_path
    )
    
    end_time = datetime.now()
    training_duration = (end_time - start_time).total_seconds()
    
    logger.info(f"Training completed in {training_duration:.2f} seconds")
    logger.info(f"Best validation loss: {history['best_val_loss']:.6f}")
    logger.info(f"Final epoch: {history['final_epoch']}")
    
    # ========================================================================
    # STEP 5: SAVING RESULTS
    # ========================================================================
    if verbose:
        print_banner("💾 STEP 5: SAVING RESULTS", '─')
    
    logger.info("STEP 5: SAVING RESULTS")
    
    # Save training history
    history_file = OUTPUT_DIR / f"{satellite_id}_{model_type}_training_history.json"
    history_data = {
        'satellite_id': satellite_id,
        'model_type': model_type,
        'train_losses': [float(x) for x in history['train_losses']],
        'val_losses': [float(x) for x in history['val_losses']],
        'learning_rates': [float(x) for x in history['learning_rates']],
        'epoch_times': [float(x) for x in history['epoch_times']],
        'best_val_loss': float(history['best_val_loss']),
        'best_epoch': int(history['best_epoch']),
        'final_epoch': int(history['final_epoch']),
        'total_time_seconds': float(training_duration),
        'hyperparameters': {
            'epochs': epochs,
            'batch_size': batch_size,
            'learning_rate': learning_rate,
            'seq_length': seq_length,
            'input_dim': input_dim,
            'total_parameters': total_params,
            'trainable_parameters': trainable_params
        },
        'timestamp': datetime.now().isoformat()
    }
    
    with open(history_file, 'w') as f:
        json.dump(history_data, f, indent=2)
    
    if verbose:
        print(f"✓ Training history saved to:")
        print(f"  {history_file}")
    
    logger.info(f"Saved training history to {history_file}")
    
    if save_model and model_save_path:
        if verbose:
            print(f"✓ Model saved to:")
            print(f"  {model_save_path}")
        logger.info(f"Saved model to {model_save_path}")
    
    # ========================================================================
    # STEP 6: GENERATING PLOTS
    # ========================================================================
    if verbose:
        print_banner("📊 STEP 6: GENERATING PLOTS", '─')
    
    logger.info("STEP 6: GENERATING PLOTS")
    
    viz = Visualizer()
    
    # Training history plot
    plot_file = f"{satellite_id}_{model_type}_training_history.png"
    viz.plot_training_history(
        history['train_losses'],
        history['val_losses'],
        filename=plot_file
    )
    
    if verbose:
        print(f"✓ Training plot saved to:")
        print(f"  {viz.output_dir / plot_file}")
    
    logger.info(f"Saved training plot to {viz.output_dir}")
    
    # ========================================================================
    # FINAL SUMMARY
    # ========================================================================
    if verbose:
        print_banner("✅ TRAINING COMPLETE", '=')
        print(f"📈 Final Results:")
        print(f"   Satellite:           {satellite_id}")
        print(f"   Model:               {model_type}")
        print(f"   Input dimensions:    {input_dim}")
        print(f"   Training samples:    {len(train_loader.dataset):,}")
        print(f"   Validation samples:  {len(val_loader.dataset):,}")
        print(f"   Epochs completed:    {history['final_epoch']}/{epochs}")
        print(f"   Best epoch:          {history['best_epoch']}")
        print(f"   Training duration:   {training_duration/60:.2f} minutes")
        print(f"   Avg time per epoch:  {training_duration/history['final_epoch']:.2f}s")
        print(f"\n📊 Loss Metrics:")
        print(f"   Best val loss:       {history['best_val_loss']:.6f}")
        print(f"   Final train loss:    {history['train_losses'][-1]:.6f}")
        print(f"   Final val loss:      {history['val_losses'][-1]:.6f}")
        print(f"   Improvement:         {(1 - history['val_losses'][-1]/history['val_losses'][0])*100:.2f}%")
        print(f"\n💾 Outputs:")
        print(f"   Model:               {model_save_path if save_model else 'Not saved'}")
        print(f"   Training history:    {history_file}")
        print(f"   Plot:                {viz.output_dir / plot_file}")
        print(f"\n{'='*80}\n")
    
    logger.info("="*80)
    logger.info("TRAINING SUMMARY")
    logger.info("="*80)
    logger.info(f"Satellite: {satellite_id}")
    logger.info(f"Model: {model_type}")
    logger.info(f"Epochs: {history['final_epoch']}/{epochs}")
    logger.info(f"Best epoch: {history['best_epoch']}")
    logger.info(f"Duration: {training_duration/60:.2f} minutes")
    logger.info(f"Best val loss: {history['best_val_loss']:.6f}")
    logger.info("="*80)
    
    return {
        'success': True,
        'history': history,
        'training_duration': training_duration,
        'model_path': model_save_path if save_model else None,
        'history_path': str(history_file),
        'plot_path': str(viz.output_dir / plot_file)
    }


def main():
    """
    Main function for command-line usage
    """
    parser = argparse.ArgumentParser(
        description='Enhanced Model Training Script with Detailed Progress',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train with detailed progress (default)
  python train_model_enhanced.py --data outputs/processed_data/m7_normalized_data.npy --satellite m7
  
  # Train quietly (minimal output)
  python train_model_enhanced.py --data outputs/processed_data/m7_normalized_data.npy --satellite m7 --quiet
  
  # Train with custom parameters
  python train_model_enhanced.py --data outputs/processed_data/m7_normalized_data.npy \\
      --satellite m7 --model TCN --epochs 50 --batch-size 128 --learning-rate 0.0001
  
  # Quick test (10 epochs, don't save)
  python train_model_enhanced.py --data outputs/processed_data/m7_normalized_data.npy \\
      --satellite m7 --epochs 10 --no-save
        """
    )
    
    parser.add_argument('--data', type=str, required=True,
                       help='Path to data file (.npy or .csv)')
    parser.add_argument('--satellite', type=str, default='m7',
                       help='Satellite ID for naming output files')
    parser.add_argument('--model', type=str, default='LSTM',
                       choices=['TCN', 'LSTM', 'GRU'],
                       help='Model type to train')
    parser.add_argument('--epochs', type=int, default=None,
                       help='Number of training epochs (default: from config)')
    parser.add_argument('--batch-size', type=int, default=None,
                       help='Batch size (default: from config)')
    parser.add_argument('--learning-rate', type=float, default=None,
                       help='Learning rate (default: from config)')
    parser.add_argument('--seq-length', type=int, default=None,
                       help='Sequence length (default: from config)')
    parser.add_argument('--no-save', action='store_true',
                       help='Do not save the trained model (for testing)')
    parser.add_argument('--quiet', action='store_true',
                       help='Minimal console output (still logs to file)')
    
    args = parser.parse_args()
    
    try:
        result = train_model_enhanced(
            data_path=args.data,
            satellite_id=args.satellite,
            model_type=args.model,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            seq_length=args.seq_length,
            save_model=not args.no_save,
            verbose=not args.quiet
        )
        
        if result['success']:
            if not args.quiet:
                print("✅ Training completed successfully!")
                print(f"📊 Training history: {result['history_path']}")
                print(f"📈 Training plot: {result['plot_path']}")
                if result['model_path']:
                    print(f"💾 Model saved: {result['model_path']}")
        
        return 0
        
    except Exception as e:
        logger.error(f"Training failed: {str(e)}", exc_info=True)
        print(f"\n❌ Training failed: {str(e)}")
        if not args.quiet:
            print("\nCheck the log file for details:")
            print(f"  {OUTPUT_DIR / 'train_enhanced.log'}")
        return 1


if __name__ == "__main__":
    sys.exit(main())