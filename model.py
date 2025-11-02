"""
Model Module
TCN and LSTM-based autoencoder models for anomaly detection
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging

from config import *

logger = logging.getLogger(__name__)


# ============================================================================
# Temporal Convolutional Network (TCN) Components
# ============================================================================

class Chomp1d(nn.Module):
    """Remove padding from the end of sequence"""
    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    """
    Temporal convolutional block with residual connection
    """
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super(TemporalBlock, self).__init__()
        
        self.conv1 = nn.Conv1d(n_inputs, n_outputs, kernel_size,
                              stride=stride, padding=padding, dilation=dilation)
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size,
                              stride=stride, padding=padding, dilation=dilation)
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(self.conv1, self.chomp1, self.relu1, self.dropout1,
                                self.conv2, self.chomp2, self.relu2, self.dropout2)
        
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class TemporalConvNet(nn.Module):
    """
    Temporal Convolutional Network
    """
    def __init__(self, num_inputs, num_channels, kernel_size=2, dropout=0.2):
        super(TemporalConvNet, self).__init__()
        layers = []
        num_levels = len(num_channels)
        
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = num_inputs if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            padding = (kernel_size - 1) * dilation_size
            
            layers += [TemporalBlock(in_channels, out_channels, kernel_size, 
                                    stride=1, dilation=dilation_size,
                                    padding=padding, dropout=dropout)]

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class TCNAutoencoder(nn.Module):
    """
    TCN-based Autoencoder for time series reconstruction
    """
    def __init__(self, input_dim, num_channels, kernel_size=3, dropout=0.2, latent_dim=32):
        super(TCNAutoencoder, self).__init__()
        
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        
        # Encoder
        self.encoder = TemporalConvNet(input_dim, num_channels, kernel_size, dropout)
        
        # Bottleneck to latent space
        self.encoder_fc = nn.Linear(num_channels[-1], latent_dim)
        
        # Decoder
        decoder_channels = num_channels[::-1]  # Reverse channel list
        self.decoder_fc = nn.Linear(latent_dim, decoder_channels[0])
        self.decoder = TemporalConvNet(decoder_channels[0], decoder_channels[1:] + [input_dim], 
                                      kernel_size, dropout)
        
    def encode(self, x):
        """Encode input to latent representation"""
        # x shape: (batch, channels, seq_len)
        encoded = self.encoder(x)
        # Take the last time step
        encoded = encoded[:, :, -1]
        latent = self.encoder_fc(encoded)
        return latent
    
    def decode(self, latent, seq_len):
        """Decode latent representation back to time series"""
        decoded = self.decoder_fc(latent)
        # Repeat for sequence length
        decoded = decoded.unsqueeze(2).repeat(1, 1, seq_len)
        output = self.decoder(decoded)
        return output
    
    def forward(self, x):
        """Forward pass through autoencoder"""
        seq_len = x.shape[2]
        latent = self.encode(x)
        reconstructed = self.decode(latent, seq_len)
        return reconstructed, latent


# ============================================================================
# LSTM Autoencoder
# ============================================================================

class LSTMAutoencoder(nn.Module):
    """
    LSTM-based Autoencoder for time series reconstruction
    """
    def __init__(self, input_dim, hidden_size=128, num_layers=2, dropout=0.2, 
                 bidirectional=True, latent_dim=32):
        super(LSTMAutoencoder, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.latent_dim = latent_dim
        
        # Encoder
        self.encoder_lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # Calculate encoder output size
        encoder_output_size = hidden_size * 2 if bidirectional else hidden_size
        
        # Bottleneck to latent space
        self.encoder_fc = nn.Linear(encoder_output_size, latent_dim)
        
        # Decoder
        self.decoder_fc = nn.Linear(latent_dim, hidden_size)
        
        self.decoder_lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.output_layer = nn.Linear(hidden_size, input_dim)
        
    def encode(self, x):
        """Encode input to latent representation"""
        # x shape: (batch, seq_len, features)
        encoder_output, (hidden, cell) = self.encoder_lstm(x)
        
        # Use the last hidden state
        if self.bidirectional:
            # Concatenate forward and backward hidden states
            hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)
        else:
            hidden = hidden[-1]
        
        latent = self.encoder_fc(hidden)
        return latent
    
    def decode(self, latent, seq_len):
        """Decode latent representation back to time series"""
        batch_size = latent.shape[0]
        
        # Expand latent to hidden size
        decoded = self.decoder_fc(latent)
        
        # Repeat for sequence length
        decoded = decoded.unsqueeze(1).repeat(1, seq_len, 1)
        
        # Pass through decoder LSTM
        decoder_output, _ = self.decoder_lstm(decoded)
        
        # Project to output dimension
        output = self.output_layer(decoder_output)
        
        return output
    
    def forward(self, x):
        """Forward pass through autoencoder"""
        seq_len = x.shape[1]
        latent = self.encode(x)
        reconstructed = self.decode(latent, seq_len)
        return reconstructed, latent


# ============================================================================
# GRU Autoencoder (Alternative)
# ============================================================================

class GRUAutoencoder(nn.Module):
    """
    GRU-based Autoencoder (lighter alternative to LSTM)
    """
    def __init__(self, input_dim, hidden_size=128, num_layers=2, dropout=0.2, 
                 bidirectional=True, latent_dim=32):
        super(GRUAutoencoder, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.latent_dim = latent_dim
        
        # Encoder
        self.encoder_gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        encoder_output_size = hidden_size * 2 if bidirectional else hidden_size
        self.encoder_fc = nn.Linear(encoder_output_size, latent_dim)
        
        # Decoder
        self.decoder_fc = nn.Linear(latent_dim, hidden_size)
        
        self.decoder_gru = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.output_layer = nn.Linear(hidden_size, input_dim)
        
    def encode(self, x):
        """Encode input to latent representation"""
        encoder_output, hidden = self.encoder_gru(x)
        
        if self.bidirectional:
            hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)
        else:
            hidden = hidden[-1]
        
        latent = self.encoder_fc(hidden)
        return latent
    
    def decode(self, latent, seq_len):
        """Decode latent representation back to time series"""
        decoded = self.decoder_fc(latent)
        decoded = decoded.unsqueeze(1).repeat(1, seq_len, 1)
        decoder_output, _ = self.decoder_gru(decoded)
        output = self.output_layer(decoder_output)
        return output
    
    def forward(self, x):
        """Forward pass through autoencoder"""
        seq_len = x.shape[1]
        latent = self.encode(x)
        reconstructed = self.decode(latent, seq_len)
        return reconstructed, latent


# ============================================================================
# Model Factory
# ============================================================================

def create_model(model_type: str, input_dim: int, config: Dict) -> nn.Module:
    """
    Factory function to create models
    
    Args:
        model_type: Type of model ('TCN', 'LSTM', 'GRU')
        input_dim: Input feature dimension
        config: Model configuration dictionary
        
    Returns:
        PyTorch model
    """
    if model_type.upper() == 'TCN':
        model = TCNAutoencoder(
            input_dim=input_dim,
            num_channels=TCN_CONFIG['num_channels'],
            kernel_size=TCN_CONFIG['kernel_size'],
            dropout=TCN_CONFIG['dropout'],
            latent_dim=32
        )
        logger.info(f"Created TCN Autoencoder with {sum(p.numel() for p in model.parameters())} parameters")
        
    elif model_type.upper() == 'LSTM':
        model = LSTMAutoencoder(
            input_dim=input_dim,
            hidden_size=LSTM_CONFIG['hidden_size'],
            num_layers=LSTM_CONFIG['num_layers'],
            dropout=LSTM_CONFIG['dropout'],
            bidirectional=LSTM_CONFIG['bidirectional'],
            latent_dim=32
        )
        logger.info(f"Created LSTM Autoencoder with {sum(p.numel() for p in model.parameters())} parameters")
        
    elif model_type.upper() == 'GRU':
        model = GRUAutoencoder(
            input_dim=input_dim,
            hidden_size=LSTM_CONFIG['hidden_size'],
            num_layers=LSTM_CONFIG['num_layers'],
            dropout=LSTM_CONFIG['dropout'],
            bidirectional=LSTM_CONFIG['bidirectional'],
            latent_dim=32
        )
        logger.info(f"Created GRU Autoencoder with {sum(p.numel() for p in model.parameters())} parameters")
        
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    return model


def demonstrate_models():
    """Demonstrate model architectures"""
    
    print("\n" + "="*80)
    print("MODEL ARCHITECTURE DEMONSTRATION")
    print("="*80)
    
    batch_size = 32
    seq_len = 100
    input_dim = 10
    
    # Create dummy input
    x_tcn = torch.randn(batch_size, input_dim, seq_len)  # TCN format: (batch, channels, seq)
    x_lstm = torch.randn(batch_size, seq_len, input_dim)  # LSTM format: (batch, seq, channels)
    
    # Test TCN
    print("\n1. TCN Autoencoder")
    tcn_model = create_model('TCN', input_dim, TCN_CONFIG)
    reconstructed, latent = tcn_model(x_tcn)
    print(f"   Input shape: {x_tcn.shape}")
    print(f"   Latent shape: {latent.shape}")
    print(f"   Output shape: {reconstructed.shape}")
    
    # Test LSTM
    print("\n2. LSTM Autoencoder")
    lstm_model = create_model('LSTM', input_dim, LSTM_CONFIG)
    reconstructed, latent = lstm_model(x_lstm)
    print(f"   Input shape: {x_lstm.shape}")
    print(f"   Latent shape: {latent.shape}")
    print(f"   Output shape: {reconstructed.shape}")
    
    # Test GRU
    print("\n3. GRU Autoencoder")
    gru_model = create_model('GRU', input_dim, LSTM_CONFIG)
    reconstructed, latent = gru_model(x_lstm)
    print(f"   Input shape: {x_lstm.shape}")
    print(f"   Latent shape: {latent.shape}")
    print(f"   Output shape: {reconstructed.shape}")
    
    print("\nAll models tested successfully!")


if __name__ == "__main__":
    demonstrate_models()