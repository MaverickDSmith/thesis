"""
1D Sequence Models for Voxel Classification.

These models process voxel grids as 1D sequences (linearized via space-filling curves).
The space-filling curve ordering preserves spatial locality, allowing sequence models
to learn spatial relationships as sequential patterns.

Benefits of this approach:
1. Smaller memory footprint enables larger batch sizes
2. Sequence models can leverage positional/temporal patterns
3. Compatible with Transformers, RNNs, SSMs (Mamba), and SNNs
4. Binary sequences are efficient for storage and computation

Models included:
- VoxelTransformer: Transformer encoder for sequence classification
- VoxelMamba: State-space model (simplified Mamba-like architecture)
- VoxelLSTM: Bidirectional LSTM for sequence processing
- Voxel1DCNN: 1D CNN treating sequence as 1D signal
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import torchmetrics
import math


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for transformer."""

    def __init__(self, d_model, max_len=32768, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)

        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class VoxelTransformer(pl.LightningModule):
    """
    Transformer encoder for 1D voxel sequence classification.

    The input sequence (from space-filling curve) is embedded, processed through
    transformer encoder layers, and classified via a CLS token or mean pooling.
    """

    def __init__(
        self,
        num_classes=40,
        seq_len=32768,  # 32^3 voxels
        d_model=128,
        nhead=8,
        num_layers=4,
        dim_feedforward=512,
        dropout=0.1,
        pooling='mean',  # 'cls' or 'mean'
        learning_rate=1e-4,
        weight_decay=1e-4,
        patch_size=64,  # Group voxels into patches for efficiency
    ):
        super().__init__()
        self.save_hyperparameters()

        self.seq_len = seq_len
        self.d_model = d_model
        self.pooling = pooling
        self.patch_size = patch_size
        self.num_patches = seq_len // patch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay

        # Patch embedding: group consecutive voxels into patches
        # This reduces sequence length and adds capacity
        self.patch_embed = nn.Linear(patch_size, d_model)

        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model, max_len=self.num_patches + 1, dropout=dropout)

        # CLS token for classification (if using cls pooling)
        if pooling == 'cls':
            self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Classification head
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, num_classes)
        )

        # Metrics
        self.train_accuracy = torchmetrics.Accuracy(task='multiclass', num_classes=num_classes)
        self.val_accuracy = torchmetrics.Accuracy(task='multiclass', num_classes=num_classes)
        self.test_accuracy = torchmetrics.Accuracy(task='multiclass', num_classes=num_classes)

    def forward(self, x):
        # x: (batch, seq_len) - 1D voxel sequence
        batch_size = x.size(0)

        # Reshape into patches: (batch, num_patches, patch_size)
        x = x.view(batch_size, self.num_patches, self.patch_size)

        # Embed patches: (batch, num_patches, d_model)
        x = self.patch_embed(x)

        # Add CLS token if using cls pooling
        if self.pooling == 'cls':
            cls_tokens = self.cls_token.expand(batch_size, -1, -1)
            x = torch.cat([cls_tokens, x], dim=1)

        # Add positional encoding
        x = self.pos_encoding(x)

        # Transformer encoding
        x = self.transformer(x)

        # Pooling
        if self.pooling == 'cls':
            x = x[:, 0]  # CLS token
        else:
            x = x.mean(dim=1)  # Mean pooling

        # Classification
        logits = self.classifier(x)
        return logits

    def get_embeddings(self, x):
        """Extract embeddings before classification layer."""
        batch_size = x.size(0)
        x = x.view(batch_size, self.num_patches, self.patch_size)
        x = self.patch_embed(x)

        if self.pooling == 'cls':
            cls_tokens = self.cls_token.expand(batch_size, -1, -1)
            x = torch.cat([cls_tokens, x], dim=1)

        x = self.pos_encoding(x)
        x = self.transformer(x)

        if self.pooling == 'cls':
            return x[:, 0]
        else:
            return x.mean(dim=1)

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y)
        preds = torch.argmax(logits, dim=1)

        self.train_accuracy(preds, y)
        self.log('train/loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log('train/acc', self.train_accuracy, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y)
        preds = torch.argmax(logits, dim=1)

        self.val_accuracy(preds, y)
        self.log('val/loss', loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log('val/acc', self.val_accuracy, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def test_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y)
        preds = torch.argmax(logits, dim=1)

        self.test_accuracy(preds, y)
        self.log('test/loss', loss, on_step=False, on_epoch=True)
        self.log('test/acc', self.test_accuracy, on_step=False, on_epoch=True)
        return loss

    def configure_optimizers(self):
        optimizer = AdamW(self.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=100, eta_min=1e-6)
        return {'optimizer': optimizer, 'lr_scheduler': {'scheduler': scheduler, 'interval': 'epoch'}}


class Voxel1DCNN(pl.LightningModule):
    """
    1D CNN for voxel sequence classification.

    Treats the voxel sequence as a 1D signal and applies 1D convolutions.
    Efficient and fast, good baseline for sequence-based classification.
    """

    def __init__(
        self,
        num_classes=40,
        seq_len=32768,
        channels=[32, 64, 128, 256],
        kernel_size=7,
        dropout=0.3,
        learning_rate=1e-3,
        weight_decay=1e-4,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.learning_rate = learning_rate
        self.weight_decay = weight_decay

        # Build 1D CNN layers
        layers = []
        in_channels = 1

        for out_channels in channels:
            layers.extend([
                nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(kernel_size=4, stride=4)  # Aggressive downsampling
            ])
            in_channels = out_channels

        self.features = nn.Sequential(*layers)

        # Calculate output size after convolutions
        # After 4 pooling layers with stride 4: seq_len / (4^4) = seq_len / 256
        feature_size = seq_len // (4 ** len(channels))

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(channels[-1], 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )

        # Metrics
        self.train_accuracy = torchmetrics.Accuracy(task='multiclass', num_classes=num_classes)
        self.val_accuracy = torchmetrics.Accuracy(task='multiclass', num_classes=num_classes)
        self.test_accuracy = torchmetrics.Accuracy(task='multiclass', num_classes=num_classes)

    def forward(self, x):
        # x: (batch, seq_len)
        x = x.unsqueeze(1)  # (batch, 1, seq_len) - add channel dim
        x = self.features(x)
        logits = self.classifier(x)
        return logits

    def get_embeddings(self, x):
        """Extract embeddings before classification layer."""
        x = x.unsqueeze(1)
        x = self.features(x)
        x = F.adaptive_avg_pool1d(x, 1)
        return x.flatten(1)

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y)
        preds = torch.argmax(logits, dim=1)

        self.train_accuracy(preds, y)
        self.log('train/loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log('train/acc', self.train_accuracy, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y)
        preds = torch.argmax(logits, dim=1)

        self.val_accuracy(preds, y)
        self.log('val/loss', loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log('val/acc', self.val_accuracy, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def test_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y)
        preds = torch.argmax(logits, dim=1)

        self.test_accuracy(preds, y)
        self.log('test/loss', loss, on_step=False, on_epoch=True)
        self.log('test/acc', self.test_accuracy, on_step=False, on_epoch=True)
        return loss

    def configure_optimizers(self):
        optimizer = AdamW(self.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=100, eta_min=1e-6)
        return {'optimizer': optimizer, 'lr_scheduler': {'scheduler': scheduler, 'interval': 'epoch'}}


class VoxelLSTM(pl.LightningModule):
    """
    Bidirectional LSTM for voxel sequence classification.

    Uses patch-based input to handle long sequences efficiently.
    """

    def __init__(
        self,
        num_classes=40,
        seq_len=32768,
        hidden_size=256,
        num_layers=2,
        dropout=0.3,
        bidirectional=True,
        learning_rate=1e-3,
        weight_decay=1e-4,
        patch_size=64,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.patch_size = patch_size
        self.num_patches = seq_len // patch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay

        # Patch embedding
        self.patch_embed = nn.Linear(patch_size, hidden_size)

        # LSTM
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )

        # Classifier
        lstm_output_size = hidden_size * 2 if bidirectional else hidden_size
        self.classifier = nn.Sequential(
            nn.Linear(lstm_output_size, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )

        # Metrics
        self.train_accuracy = torchmetrics.Accuracy(task='multiclass', num_classes=num_classes)
        self.val_accuracy = torchmetrics.Accuracy(task='multiclass', num_classes=num_classes)
        self.test_accuracy = torchmetrics.Accuracy(task='multiclass', num_classes=num_classes)

    def forward(self, x):
        # x: (batch, seq_len)
        batch_size = x.size(0)

        # Reshape into patches
        x = x.view(batch_size, self.num_patches, self.patch_size)

        # Embed patches
        x = self.patch_embed(x)

        # LSTM
        lstm_out, (h_n, c_n) = self.lstm(x)

        # Use last hidden state (concatenate forward and backward if bidirectional)
        if self.lstm.bidirectional:
            # h_n shape: (num_layers * 2, batch, hidden_size)
            h_forward = h_n[-2, :, :]
            h_backward = h_n[-1, :, :]
            h = torch.cat([h_forward, h_backward], dim=1)
        else:
            h = h_n[-1, :, :]

        # Classification
        logits = self.classifier(h)
        return logits

    def get_embeddings(self, x):
        """Extract embeddings before classification layer."""
        batch_size = x.size(0)
        x = x.view(batch_size, self.num_patches, self.patch_size)
        x = self.patch_embed(x)
        lstm_out, (h_n, c_n) = self.lstm(x)

        if self.lstm.bidirectional:
            h_forward = h_n[-2, :, :]
            h_backward = h_n[-1, :, :]
            return torch.cat([h_forward, h_backward], dim=1)
        else:
            return h_n[-1, :, :]

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y)
        preds = torch.argmax(logits, dim=1)

        self.train_accuracy(preds, y)
        self.log('train/loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log('train/acc', self.train_accuracy, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y)
        preds = torch.argmax(logits, dim=1)

        self.val_accuracy(preds, y)
        self.log('val/loss', loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log('val/acc', self.val_accuracy, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def test_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y)
        preds = torch.argmax(logits, dim=1)

        self.test_accuracy(preds, y)
        self.log('test/loss', loss, on_step=False, on_epoch=True)
        self.log('test/acc', self.test_accuracy, on_step=False, on_epoch=True)
        return loss

    def configure_optimizers(self):
        optimizer = AdamW(self.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=100, eta_min=1e-6)
        return {'optimizer': optimizer, 'lr_scheduler': {'scheduler': scheduler, 'interval': 'epoch'}}


class VoxelMamba(pl.LightningModule):
    """
    Simplified Mamba-like State Space Model for voxel sequence classification.

    This is a simplified version inspired by Mamba's selective state space approach.
    For production use, consider using the official mamba-ssm library.

    State space models are particularly good for long sequences and can
    capture long-range dependencies efficiently.
    """

    def __init__(
        self,
        num_classes=40,
        seq_len=32768,
        d_model=128,
        d_state=16,
        num_layers=4,
        dropout=0.1,
        learning_rate=1e-3,
        weight_decay=1e-4,
        patch_size=64,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.patch_size = patch_size
        self.num_patches = seq_len // patch_size
        self.d_model = d_model
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay

        # Patch embedding
        self.patch_embed = nn.Linear(patch_size, d_model)

        # Simplified SSM layers (using 1D conv + gating as approximation)
        self.ssm_layers = nn.ModuleList()
        for _ in range(num_layers):
            self.ssm_layers.append(
                nn.Sequential(
                    nn.LayerNorm(d_model),
                    nn.Linear(d_model, d_model * 2),  # Expand
                    nn.GELU(),
                    nn.Conv1d(d_model * 2, d_model * 2, kernel_size=3, padding=1, groups=d_model * 2),
                    nn.GELU(),
                    nn.Linear(d_model * 2, d_model),  # Project back
                    nn.Dropout(dropout)
                )
            )

        # Classification head
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, num_classes)
        )

        # Metrics
        self.train_accuracy = torchmetrics.Accuracy(task='multiclass', num_classes=num_classes)
        self.val_accuracy = torchmetrics.Accuracy(task='multiclass', num_classes=num_classes)
        self.test_accuracy = torchmetrics.Accuracy(task='multiclass', num_classes=num_classes)

    def forward(self, x):
        # x: (batch, seq_len)
        batch_size = x.size(0)

        # Reshape into patches: (batch, num_patches, patch_size)
        x = x.view(batch_size, self.num_patches, self.patch_size)

        # Embed patches: (batch, num_patches, d_model)
        x = self.patch_embed(x)

        # Apply SSM layers with residual connections
        for layer in self.ssm_layers:
            # Need to handle the Conv1d which expects (batch, channels, seq)
            residual = x
            x = layer[0](x)  # LayerNorm
            x = layer[1](x)  # Linear expand
            x = layer[2](x)  # GELU
            x = x.transpose(1, 2)  # (batch, d_model*2, seq)
            x = layer[3](x)  # Conv1d
            x = x.transpose(1, 2)  # (batch, seq, d_model*2)
            x = layer[4](x)  # GELU
            x = layer[5](x)  # Linear project
            x = layer[6](x)  # Dropout
            x = x + residual

        # Mean pooling
        x = x.mean(dim=1)

        # Classification
        logits = self.classifier(x)
        return logits

    def get_embeddings(self, x):
        """Extract embeddings before classification layer."""
        batch_size = x.size(0)
        x = x.view(batch_size, self.num_patches, self.patch_size)
        x = self.patch_embed(x)

        for layer in self.ssm_layers:
            residual = x
            x = layer[0](x)
            x = layer[1](x)
            x = layer[2](x)
            x = x.transpose(1, 2)
            x = layer[3](x)
            x = x.transpose(1, 2)
            x = layer[4](x)
            x = layer[5](x)
            x = layer[6](x)
            x = x + residual

        return x.mean(dim=1)

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y)
        preds = torch.argmax(logits, dim=1)

        self.train_accuracy(preds, y)
        self.log('train/loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log('train/acc', self.train_accuracy, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y)
        preds = torch.argmax(logits, dim=1)

        self.val_accuracy(preds, y)
        self.log('val/loss', loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log('val/acc', self.val_accuracy, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def test_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y)
        preds = torch.argmax(logits, dim=1)

        self.test_accuracy(preds, y)
        self.log('test/loss', loss, on_step=False, on_epoch=True)
        self.log('test/acc', self.test_accuracy, on_step=False, on_epoch=True)
        return loss

    def configure_optimizers(self):
        optimizer = AdamW(self.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=100, eta_min=1e-6)
        return {'optimizer': optimizer, 'lr_scheduler': {'scheduler': scheduler, 'interval': 'epoch'}}


# Model factory for easy instantiation
SEQUENCE_MODELS = {
    'transformer': VoxelTransformer,
    '1dcnn': Voxel1DCNN,
    'lstm': VoxelLSTM,
    'mamba': VoxelMamba,
}


def get_sequence_model(model_type, num_classes=40, seq_len=32768, **kwargs):
    """
    Factory function to create sequence models.

    Args:
        model_type: One of 'transformer', '1dcnn', 'lstm', 'mamba'
        num_classes: Number of output classes
        seq_len: Input sequence length (slices^3)
        **kwargs: Additional model-specific arguments

    Returns:
        PyTorch Lightning model
    """
    if model_type not in SEQUENCE_MODELS:
        raise ValueError(f"Unknown model type: {model_type}. Choose from {list(SEQUENCE_MODELS.keys())}")

    return SEQUENCE_MODELS[model_type](num_classes=num_classes, seq_len=seq_len, **kwargs)


if __name__ == "__main__":
    print("Testing Sequence Models")
    print("=" * 80)

    # Test configuration
    batch_size = 4
    seq_len = 32 ** 3  # 32768
    num_classes = 40

    # Create dummy input
    dummy_input = torch.randn(batch_size, seq_len)

    # Test each model
    for model_name, ModelClass in SEQUENCE_MODELS.items():
        print(f"\nTesting {model_name}...")
        model = ModelClass(num_classes=num_classes, seq_len=seq_len)

        # Forward pass
        output = model(dummy_input)
        print(f"  Input shape: {dummy_input.shape}")
        print(f"  Output shape: {output.shape}")
        print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

        # Test embeddings
        embeddings = model.get_embeddings(dummy_input)
        print(f"  Embedding shape: {embeddings.shape}")

    print("\n" + "=" * 80)
    print("All models tested successfully!")

    # Memory comparison
    print("\nMemory Comparison (per sample):")
    print("-" * 40)
    print(f"3D Grid (32^3 float32):  {32**3 * 4 / 1024:.2f} KB")
    print(f"1D Sequence (32^3 float32): {32**3 * 4 / 1024:.2f} KB")
    print(f"1D Sequence (32^3 binary): {32**3 / 8 / 1024:.2f} KB")
    print("\nNote: Actual memory savings come from:")
    print("  - Larger batch sizes due to simpler operations")
    print("  - Compressed storage on disk")
    print("  - Binary operations in SNNs")
