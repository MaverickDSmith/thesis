"""
3D Voxel Classification Models using PyTorch Lightning.
Includes: 3D CNN, 2D Multi-View CNN, and Hybrid CNN architectures.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
import torchmetrics


class VoxelNet3D(pl.LightningModule):
    """
    3D CNN for voxel grid classification.
    Processes the full 3D voxel grid with 3D convolutions.
    """

    def __init__(
        self,
        num_classes=40,
        input_size=32,  # 32x32x32 for slices=32
        learning_rate=1e-3,
        weight_decay=1e-4,
        dropout=0.5
    ):
        super().__init__()
        self.save_hyperparameters()
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay

        # 3D Convolutional layers
        self.conv1 = nn.Sequential(
            nn.Conv3d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2, stride=2)  # 32 -> 16
        )

        self.conv2 = nn.Sequential(
            nn.Conv3d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.Conv3d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2, stride=2)  # 16 -> 8
        )

        self.conv3 = nn.Sequential(
            nn.Conv3d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),
            nn.Conv3d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2, stride=2)  # 8 -> 4
        )

        self.conv4 = nn.Sequential(
            nn.Conv3d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm3d(256),
            nn.ReLU(inplace=True),
            nn.Conv3d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm3d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d(1)  # Global average pooling
        )

        # Classifier
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )

        # Metrics
        self.train_accuracy = torchmetrics.Accuracy(task='multiclass', num_classes=num_classes)
        self.val_accuracy = torchmetrics.Accuracy(task='multiclass', num_classes=num_classes)
        self.test_accuracy = torchmetrics.Accuracy(task='multiclass', num_classes=num_classes)

    def forward(self, x):
        # x: (B, D, H, W) -> add channel dim: (B, 1, D, H, W)
        if x.dim() == 4:
            x = x.unsqueeze(1)

        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.classifier(x)
        return x

    def get_embeddings(self, x):
        """Extract feature embeddings before final classification layer."""
        if x.dim() == 4:
            x = x.unsqueeze(1)

        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = x.flatten(1)  # Flatten spatial dims
        return x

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
        optimizer = AdamW(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )
        scheduler = CosineAnnealingLR(optimizer, T_max=100, eta_min=1e-6)

        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'epoch'
            }
        }


class VoxelNet2DMultiView(pl.LightningModule):
    """
    2D Multi-View CNN for voxel classification.
    Projects 3D voxel grid to 2D views and processes with 2D convolutions.
    More memory efficient than full 3D processing.
    """

    def __init__(
        self,
        num_classes=40,
        input_size=32,
        learning_rate=1e-3,
        weight_decay=1e-4,
        dropout=0.5,
        num_views=6  # front, back, left, right, top, bottom
    ):
        super().__init__()
        self.save_hyperparameters()
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.num_views = num_views

        # 2D CNN for each view (shared weights across views)
        self.view_encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1)
        )

        # Fusion layer to combine all views
        self.fusion = nn.Sequential(
            nn.Linear(256 * num_views, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )

        # Metrics
        self.train_accuracy = torchmetrics.Accuracy(task='multiclass', num_classes=num_classes)
        self.val_accuracy = torchmetrics.Accuracy(task='multiclass', num_classes=num_classes)
        self.test_accuracy = torchmetrics.Accuracy(task='multiclass', num_classes=num_classes)

    def extract_views(self, x):
        """
        Extract 6 orthogonal views from 3D voxel grid.
        x: (B, D, H, W)
        Returns: (B, 6, D, H) or similar
        """
        B, D, H, W = x.shape

        views = []

        # Front/Back (XY plane, vary Z)
        front = x.sum(dim=1)  # Sum along depth -> (B, H, W)
        back = front  # Same as front for binary occupancy
        views.append(front.unsqueeze(1))  # (B, 1, H, W)

        # Top/Bottom (XZ plane, vary Y)
        top = x.sum(dim=2)  # Sum along height -> (B, D, W)
        bottom = top
        views.append(top.unsqueeze(1))  # (B, 1, D, W)

        # Left/Right (YZ plane, vary X)
        left = x.sum(dim=3)  # Sum along width -> (B, D, H)
        right = left
        views.append(left.unsqueeze(1))  # (B, 1, D, H)

        # Alternative: use max projection instead of sum
        views.append(x.max(dim=1)[0].unsqueeze(1))  # front max
        views.append(x.max(dim=2)[0].unsqueeze(1))  # top max
        views.append(x.max(dim=3)[0].unsqueeze(1))  # left max

        # Stack all views: (B, 6, H, W) - may need to pad to same size
        return views

    def forward(self, x):
        # x: (B, D, H, W)
        views = self.extract_views(x)  # List of 6 tensors

        # Process each view through the 2D CNN
        view_features = []
        for view in views:
            feat = self.view_encoder(view)  # (B, 256, 1, 1)
            feat = feat.flatten(1)  # (B, 256)
            view_features.append(feat)

        # Concatenate all view features
        combined = torch.cat(view_features, dim=1)  # (B, 256*6)

        # Final classification
        logits = self.fusion(combined)
        return logits

    def get_embeddings(self, x):
        """Extract combined view features before classification."""
        views = self.extract_views(x)
        view_features = []
        for view in views:
            feat = self.view_encoder(view)
            feat = feat.flatten(1)
            view_features.append(feat)
        combined = torch.cat(view_features, dim=1)
        return combined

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
        optimizer = AdamW(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )
        scheduler = CosineAnnealingLR(optimizer, T_max=100, eta_min=1e-6)

        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'epoch'
            }
        }


class VoxelNetHybrid(pl.LightningModule):
    """
    Hybrid 3D + MLP architecture.
    Uses lighter 3D convolutions for feature extraction, then flattens and uses MLP.
    Balances between full 3D processing and memory efficiency.
    """

    def __init__(
        self,
        num_classes=40,
        input_size=32,
        learning_rate=1e-3,
        weight_decay=1e-4,
        dropout=0.5
    ):
        super().__init__()
        self.save_hyperparameters()
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay

        # Lighter 3D convolutions (fewer filters, more aggressive pooling)
        self.features = nn.Sequential(
            nn.Conv3d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2, stride=2),  # 33 -> 16

            nn.Conv3d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2, stride=2),  # 16 -> 8

            nn.Conv3d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2, stride=2),  # 8 -> 4
        )

        # Calculate flattened size after convolutions
        # After 3 pooling layers: 33 -> 16 -> 8 -> 4
        # Feature maps: 64
        # Total: 64 * 4 * 4 * 4 = 4096
        self.flatten_size = 64 * 4 * 4 * 4

        # MLP classifier
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.flatten_size, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )

        # Metrics
        self.train_accuracy = torchmetrics.Accuracy(task='multiclass', num_classes=num_classes)
        self.val_accuracy = torchmetrics.Accuracy(task='multiclass', num_classes=num_classes)
        self.test_accuracy = torchmetrics.Accuracy(task='multiclass', num_classes=num_classes)

    def forward(self, x):
        # x: (B, D, H, W) -> add channel dim: (B, 1, D, H, W)
        if x.dim() == 4:
            x = x.unsqueeze(1)

        x = self.features(x)
        x = self.classifier(x)
        return x

    def get_embeddings(self, x):
        """Extract features before final classification."""
        if x.dim() == 4:
            x = x.unsqueeze(1)

        x = self.features(x)
        x = x.flatten(1)
        return x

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
        optimizer = AdamW(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )
        scheduler = CosineAnnealingLR(optimizer, T_max=100, eta_min=1e-6)

        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'epoch'
            }
        }


if __name__ == "__main__":
    # Test models with 32^3 voxel grids (slices=32 means exactly 32 voxels per axis)
    print("Testing VoxelNet3D...")
    model_3d = VoxelNet3D(num_classes=40)
    dummy_input = torch.randn(2, 32, 32, 32)
    output = model_3d(dummy_input)
    print(f"  Input shape: {dummy_input.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Parameters: {sum(p.numel() for p in model_3d.parameters()):,}")

    print("\nTesting VoxelNet2DMultiView...")
    model_2d = VoxelNet2DMultiView(num_classes=40)
    output = model_2d(dummy_input)
    print(f"  Input shape: {dummy_input.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Parameters: {sum(p.numel() for p in model_2d.parameters()):,}")

    print("\nTesting VoxelNetHybrid...")
    model_hybrid = VoxelNetHybrid(num_classes=40)
    output = model_hybrid(dummy_input)
    print(f"  Input shape: {dummy_input.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Parameters: {sum(p.numel() for p in model_hybrid.parameters()):,}")

    print("\nAll models tested successfully!")
