"""
Enhanced Trainer Module with Detailed Progress Tracking
Handles model training, validation, and evaluation with comprehensive progress display
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from tqdm import tqdm
import time
from datetime import datetime, timedelta
import platform  # 添加这行

from config import *

logger = logging.getLogger(__name__)

# Windows 多进程设置 - 添加这段
if platform.system() == 'Windows':
    try:
        import torch.multiprocessing as mp
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass  # 已经设置过了


class TimeSeriesDataset(Dataset):
    """
    Custom dataset for time series sequences
    优化了 Windows 多进程兼容性
    支持segment边界，避免跨segment创建序列
    """

    def __init__(self, data: np.ndarray, seq_length: int, stride: int = 1,
                 segment_boundaries: Optional[List[int]] = None):
        """
        Args:
            data: Time series data (n_samples, n_features)
            seq_length: Length of sequences
            stride: Stride between sequences
            segment_boundaries: List of segment end indices (exclusive).
                               例如 [100, 250, 400] 表示三个segment: [0:100], [100:250], [250:400]
                               如果为None，则视为单一连续segment
        """
        # 转换为 PyTorch 张量并使用共享内存（避免多进程复制）
        self.data = torch.from_numpy(data).float()

        # Windows 下使用共享内存
        if platform.system() == 'Windows':
            self.data = self.data.share_memory_()

        self.seq_length = seq_length
        self.stride = stride

        # ===== 新增：处理segment边界 =====
        if segment_boundaries is None:
            # 如果没有提供segment边界，视为整个数据是一个segment
            self.segment_boundaries = [0, len(data)]
        else:
            # 确保边界从0开始，到len(data)结束
            self.segment_boundaries = [0] + sorted(segment_boundaries)
            if self.segment_boundaries[-1] != len(data):
                self.segment_boundaries.append(len(data))

        # 为每个segment创建有效的序列起始索引
        self.valid_indices = []

        for i in range(len(self.segment_boundaries) - 1):
            seg_start = self.segment_boundaries[i]
            seg_end = self.segment_boundaries[i + 1]
            seg_length = seg_end - seg_start

            # 只有当segment长度 >= seq_length时才创建序列
            if seg_length >= seq_length:
                # 在这个segment内创建序列起始索引
                for start_idx in range(seg_start, seg_end - seq_length + 1, stride):
                    self.valid_indices.append(start_idx)

        self.n_sequences = len(self.valid_indices)

    def __len__(self):
        return self.n_sequences

    def __getitem__(self, idx):
        start = self.valid_indices[idx]
        end = start + self.seq_length
        sequence = self.data[start:end]
        return sequence


class TrainingMetrics:
    """
    Track and compute training metrics
    """
    def __init__(self):
        self.batch_losses = []
        self.batch_times = []
        self.epoch_start_time = None
        
    def start_epoch(self):
        """Mark the start of an epoch"""
        self.epoch_start_time = time.time()
        self.batch_losses = []
        self.batch_times = []
        
    def add_batch(self, loss: float, batch_time: float):
        """Add metrics for a batch"""
        self.batch_losses.append(loss)
        self.batch_times.append(batch_time)
        
    def get_current_metrics(self) -> Dict:
        """Get current metrics"""
        if not self.batch_losses:
            return {}
        
        return {
            'avg_loss': np.mean(self.batch_losses),
            'recent_loss': np.mean(self.batch_losses[-10:]) if len(self.batch_losses) >= 10 else np.mean(self.batch_losses),
            'avg_batch_time': np.mean(self.batch_times),
            'samples_per_sec': 1.0 / np.mean(self.batch_times) if self.batch_times else 0
        }
    
    def get_eta(self, current_batch: int, total_batches: int) -> str:
        """Estimate time remaining"""
        if not self.batch_times or current_batch == 0:
            return "calculating..."
        
        avg_batch_time = np.mean(self.batch_times)
        remaining_batches = total_batches - current_batch
        eta_seconds = avg_batch_time * remaining_batches
        
        return str(timedelta(seconds=int(eta_seconds)))


class EnhancedModelTrainer:
    """
    Enhanced trainer with detailed progress tracking
    """
    
    def __init__(self, model: nn.Module, device: str = 'cpu', verbose: bool = True):
        self.model = model.to(device)
        self.device = device
        self.verbose = verbose
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')
        self.metrics = TrainingMetrics()
        
        logger.info(f"Initialized enhanced trainer on device: {device}")
        if verbose:
            print(f"🔧 Model loaded on: {device}")
            if device == 'cuda':
                print(f"   GPU: {torch.cuda.get_device_name(0)}")
                print(f"   GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    def prepare_data(self, data: np.ndarray,
                     seq_length: int = SEQUENCE_LENGTH,
                     train_split: float = TRAIN_VAL_SPLIT,
                     batch_size: int = TRAINING_CONFIG['batch_size'],
                     stride: int = 1,
                     segment_boundaries: Optional[List[int]] = None) -> Tuple[DataLoader, DataLoader]:
        """
        Prepare data loaders
        跨平台兼容的数据加载器配置
        支持segment边界，确保序列不跨segment

        Args:
            data: 输入数据 (n_samples, n_features)
            seq_length: 序列长度
            train_split: 训练集比例
            batch_size: batch大小
            stride: 滑动窗口步长
            segment_boundaries: segment边界索引列表，例如 [100, 250, 400]
                               表示segment为 [0:100], [100:250], [250:400]
        """
        # ===== 新增：处理segment边界用于train/val split =====
        if segment_boundaries is None:
            # 传统方式：按比例简单分割
            split_idx = int(len(data) * train_split)
            train_data = data[:split_idx]
            val_data = data[split_idx:]
            train_segment_boundaries = None
            val_segment_boundaries = None

        else:
            # 新方式：考虑segment边界的分割
            # 确保边界格式正确
            boundaries = [0] + sorted(segment_boundaries)
            if boundaries[-1] != len(data):
                boundaries.append(len(data))

            # 按segment数量分割（而不是按样本数量）
            n_segments = len(boundaries) - 1
            n_train_segments = max(1, int(n_segments * train_split))

            # 找到第n_train_segments个segment的结束位置作为分割点
            split_idx = boundaries[n_train_segments]

            train_data = data[:split_idx]
            val_data = data[split_idx:]

            # 为train和val分别创建segment边界
            train_segment_boundaries = [b for b in boundaries[1:n_train_segments + 1] if b <= split_idx]

            # val的segment边界需要调整（相对于val_data的起始位置）
            val_segment_boundaries = [b - split_idx for b in boundaries[n_train_segments + 1:] if b > split_idx]

        if self.verbose:
            print(f"\n📊 Data Preparation:")
            print(f"   Train samples: {len(train_data):,}")
            print(f"   Val samples: {len(val_data):,}")
            print(f"   Sequence length: {seq_length}")
            print(f"   Batch size: {batch_size}")
            if segment_boundaries is not None:
                print(f"   Segment mode: ENABLED")
                print(f"   Train segments: {len(train_segment_boundaries) if train_segment_boundaries else 1}")
                print(f"   Val segments: {len(val_segment_boundaries) if val_segment_boundaries else 1}")

        logger.info(f"Data split: {len(train_data)} train, {len(val_data)} validation")

        # ===== 修改：传递segment边界信息 =====
        train_dataset = TimeSeriesDataset(train_data, seq_length, stride,
                                          segment_boundaries=train_segment_boundaries)
        val_dataset = TimeSeriesDataset(val_data, seq_length, stride,
                                        segment_boundaries=val_segment_boundaries)

        if self.verbose:
            print(f"   Train sequences: {len(train_dataset):,}")
            print(f"   Val sequences: {len(val_dataset):,}")
            print(f"   Train batches per epoch: {len(train_dataset) // batch_size}")

        logger.info(f"Sequences: {len(train_dataset)} train, {len(val_dataset)} validation")

        # 检测操作系统并配置 DataLoader
        is_windows = platform.system() == 'Windows'

        if is_windows:
            # Windows: 使用单进程避免序列化问题
            if self.verbose:
                print(f"   Platform: Windows (using single-process data loading)")
            logger.info("Windows detected: using num_workers=0")

            common_loader_args = dict(
                num_workers=0,
                pin_memory=True if self.device == 'cuda' else False
            )
        else:
            # Linux/Mac: 可以使用多进程
            num_workers = 4 if self.device == 'cuda' else 0

            if self.verbose:
                print(f"   Platform: {platform.system()} (using {num_workers} workers)")
            logger.info(f"{platform.system()} detected: using num_workers={num_workers}")

            if num_workers > 0:
                common_loader_args = dict(
                    num_workers=num_workers,
                    pin_memory=True,
                    persistent_workers=True,
                    prefetch_factor=2
                )
            else:
                common_loader_args = dict(
                    num_workers=0,
                    pin_memory=False
                )

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=True,
            **common_loader_args
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            **common_loader_args
        )

        return train_loader, val_loader

    def train_epoch(self, train_loader: DataLoader,
                   optimizer: optim.Optimizer,
                   criterion: nn.Module,
                   model_type: str = 'LSTM',
                   epoch: int = 0,
                   total_epochs: int = 0) -> Tuple[float, Dict]:
        """
        Train for one epoch with detailed progress
        """
        self.model.train()
        self.metrics.start_epoch()
        
        total_batches = len(train_loader)
        
        # Create progress bar
        if self.verbose:
            pbar = tqdm(train_loader, 
                       desc=f"Epoch {epoch}/{total_epochs} [Train]",
                       ncols=120,
                       bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]')
        else:
            pbar = train_loader
        
        batch_losses = []
        
        for batch_idx, batch in enumerate(pbar):
            batch_start_time = time.time()
            
            batch = batch.to(self.device, non_blocking=True)
            optimizer.zero_grad()
            
            # Forward pass
            if model_type.upper() == 'TCN':
                batch_perm = batch.permute(0, 2, 1)        # (B, C, L)
                reconstructed, _ = self.model(batch_perm)
                loss = criterion(reconstructed, batch_perm)
            else:
                reconstructed, _ = self.model(batch)       # (B, L, C)
                loss = criterion(reconstructed, batch)
            
            # Backward pass
            loss.backward()
            if TRAINING_CONFIG['gradient_clip'] > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), 
                    TRAINING_CONFIG['gradient_clip']
                )
            optimizer.step()
            
            # Record metrics
            batch_time = time.time() - batch_start_time
            batch_loss = loss.item()
            batch_losses.append(batch_loss)
            self.metrics.add_batch(batch_loss, batch_time)
            
            # Update progress bar with detailed info
            if self.verbose and isinstance(pbar, tqdm):
                current_metrics = self.metrics.get_current_metrics()
                eta = self.metrics.get_eta(batch_idx + 1, total_batches)
                
                pbar.set_postfix({
                    'loss': f"{batch_loss:.6f}",
                    'avg_loss': f"{current_metrics['avg_loss']:.6f}",
                    'recent': f"{current_metrics['recent_loss']:.6f}",
                    'eta': eta
                })
                
                # Log every N batches
                if (batch_idx + 1) % max(1, total_batches // 10) == 0:
                    progress_pct = (batch_idx + 1) / total_batches * 100
                    logger.info(
                        f"  [{progress_pct:.1f}%] Batch {batch_idx+1}/{total_batches} - "
                        f"Loss: {batch_loss:.6f} - "
                        f"Avg: {current_metrics['avg_loss']:.6f} - "
                        f"ETA: {eta}"
                    )
        
        avg_loss = np.mean(batch_losses)
        epoch_metrics = self.metrics.get_current_metrics()
        
        return avg_loss, epoch_metrics
    
    def validate(self, val_loader: DataLoader, 
                criterion: nn.Module,
                model_type: str = 'LSTM',
                epoch: int = 0,
                total_epochs: int = 0) -> Tuple[float, Dict]:
        """
        Validate model with progress tracking
        """
        self.model.eval()
        batch_losses = []
        
        if self.verbose:
            pbar = tqdm(val_loader, 
                       desc=f"Epoch {epoch}/{total_epochs} [Val]  ",
                       ncols=120,
                       bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}]')
        else:
            pbar = val_loader
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(pbar):
                batch = batch.to(self.device, non_blocking=True)
                
                if model_type.upper() == 'TCN':
                    batch_perm = batch.permute(0, 2, 1)
                    reconstructed, _ = self.model(batch_perm)
                    loss = criterion(reconstructed, batch_perm)
                else:
                    reconstructed, _ = self.model(batch)
                    loss = criterion(reconstructed, batch)
                
                batch_loss = loss.item()
                batch_losses.append(batch_loss)
                
                # Update progress bar
                if self.verbose and isinstance(pbar, tqdm):
                    pbar.set_postfix({
                        'val_loss': f"{batch_loss:.6f}",
                        'avg': f"{np.mean(batch_losses):.6f}"
                    })
        
        avg_loss = np.mean(batch_losses)
        metrics = {
            'avg_loss': avg_loss,
            'std_loss': np.std(batch_losses),
            'min_loss': np.min(batch_losses),
            'max_loss': np.max(batch_losses)
        }
        
        return avg_loss, metrics
    
    def train(self, train_loader: DataLoader, 
             val_loader: DataLoader,
             epochs: int = TRAINING_CONFIG['epochs'],
             learning_rate: float = TRAINING_CONFIG['learning_rate'],
             model_type: str = 'LSTM',
             save_path: Optional[str] = None) -> Dict:
        """
        Complete training loop with comprehensive progress tracking
        """
        if self.verbose:
            print(f"\n{'='*80}")
            print(f"🚀 TRAINING START")
            print(f"{'='*80}")
            print(f"Configuration:")
            print(f"   Model type: {model_type}")
            print(f"   Epochs: {epochs}")
            print(f"   Learning rate: {learning_rate}")
            print(f"   Batch size: {train_loader.batch_size}")
            print(f"   Device: {self.device}")
            if save_path:
                print(f"   Save path: {save_path}")
            print(f"{'='*80}\n")
        
        logger.info(f"Starting training for {epochs} epochs...")
        
        # Setup optimizer and scheduler
        optimizer = optim.Adam(
            self.model.parameters(), 
            lr=learning_rate,
            weight_decay=TRAINING_CONFIG['weight_decay']
        )
        criterion = nn.MSELoss()
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=TRAINING_CONFIG['lr_scheduler_factor'],
            patience=TRAINING_CONFIG['lr_scheduler_patience'],
            verbose=True
        )
        
        best_val_loss = float('inf')
        best_epoch = 0
        patience_counter = 0
        training_start_time = time.time()
        
        # Training history
        history = {
            'train_losses': [],
            'val_losses': [],
            'learning_rates': [],
            'epoch_times': []
        }
        
        for epoch in range(1, epochs + 1):
            epoch_start_time = time.time()
            
            # Train
            train_loss, train_metrics = self.train_epoch(
                train_loader, optimizer, criterion, model_type, epoch, epochs
            )
            
            # Validate
            val_loss, val_metrics = self.validate(
                val_loader, criterion, model_type, epoch, epochs
            )
            
            # Update scheduler
            scheduler.step(val_loss)
            current_lr = optimizer.param_groups[0]['lr']
            
            # Record history
            history['train_losses'].append(train_loss)
            history['val_losses'].append(val_loss)
            history['learning_rates'].append(current_lr)
            
            epoch_time = time.time() - epoch_start_time
            history['epoch_times'].append(epoch_time)
            
            # Check for improvement
            improved = val_loss < best_val_loss
            if improved:
                best_val_loss = val_loss
                best_epoch = epoch
                patience_counter = 0
                
                if save_path:
                    torch.save(self.model.state_dict(), save_path)
                    if self.verbose:
                        print(f"   💾 Model saved (new best!)")
                    logger.info(f"  Model saved to {save_path}")
            else:
                patience_counter += 1
            
            # Calculate statistics
            elapsed_time = time.time() - training_start_time
            avg_epoch_time = elapsed_time / epoch
            eta = timedelta(seconds=int(avg_epoch_time * (epochs - epoch)))
            
            # Print epoch summary
            if self.verbose:
                improvement_indicator = "↓" if improved else "↑"
                print(f"\n{'─'*80}")
                print(f"📈 Epoch {epoch}/{epochs} Summary:")
                print(f"   Train Loss:      {train_loss:.6f}")
                print(f"   Val Loss:        {val_loss:.6f} {improvement_indicator}")
                print(f"   Best Val Loss:   {best_val_loss:.6f} (epoch {best_epoch})")
                print(f"   Learning Rate:   {current_lr:.2e}")
                print(f"   Epoch Time:      {epoch_time:.2f}s")
                print(f"   Patience:        {patience_counter}/{TRAINING_CONFIG['early_stopping_patience']}")
                print(f"   Total Elapsed:   {str(timedelta(seconds=int(elapsed_time)))}")
                print(f"   ETA:             {eta}")
                print(f"{'─'*80}\n")
            
            # Log to file
            logger.info(
                f"Epoch {epoch}/{epochs} - "
                f"Train: {train_loss:.6f} - "
                f"Val: {val_loss:.6f} - "
                f"Best: {best_val_loss:.6f} - "
                f"LR: {current_lr:.2e} - "
                f"Time: {epoch_time:.2f}s - "
                f"Patience: {patience_counter}/{TRAINING_CONFIG['early_stopping_patience']}"
            )
            
            # Early stopping
            if patience_counter >= TRAINING_CONFIG['early_stopping_patience']:
                if self.verbose:
                    print(f"\n⚠️  Early stopping triggered at epoch {epoch}")
                    print(f"   Best validation loss: {best_val_loss:.6f} (epoch {best_epoch})")
                logger.info(f"Early stopping triggered at epoch {epoch}")
                break
        
        # Training complete
        total_time = time.time() - training_start_time
        
        if self.verbose:
            print(f"\n{'='*80}")
            print(f"✅ TRAINING COMPLETE")
            print(f"{'='*80}")
            print(f"Summary:")
            print(f"   Total epochs:        {epoch}")
            print(f"   Best epoch:          {best_epoch}")
            print(f"   Best val loss:       {best_val_loss:.6f}")
            print(f"   Final train loss:    {train_loss:.6f}")
            print(f"   Final val loss:      {val_loss:.6f}")
            print(f"   Total time:          {str(timedelta(seconds=int(total_time)))}")
            print(f"   Avg time per epoch:  {total_time/epoch:.2f}s")
            if save_path:
                print(f"   Model saved to:      {save_path}")
            print(f"{'='*80}\n")
        
        logger.info(f"Training completed. Best validation loss: {best_val_loss:.6f}")
        
        return {
            'train_losses': history['train_losses'],
            'val_losses': history['val_losses'],
            'learning_rates': history['learning_rates'],
            'epoch_times': history['epoch_times'],
            'best_val_loss': best_val_loss,
            'best_epoch': best_epoch,
            'final_epoch': epoch,
            'total_time': total_time
        }