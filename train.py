"""
Training script for 3D voxel classification on ModelNet40.
Supports multiple model architectures with TensorBoard logging and embedding visualization.
"""
import os
import sys
import argparse
from pathlib import Path

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger
# Add project paths
sys.path.append(os.path.dirname(__file__))
from models.voxel_models import VoxelNet3D, VoxelNet2DMultiView, VoxelNetHybrid
from loaders.voxel_dataloader import get_dataloader
from callbacks.resource_monitoring_callback import ResourceMonitoringCallback


class EmbeddingVisualizationCallback(pl.Callback):
    """
    Callback to visualize embeddings in TensorBoard.

    Logs embeddings from the validation set at the end of training (either at
    max_epochs or when early stopping is triggered).

    Args:
        num_samples: Number of validation samples to use for embeddings.
                    Set to "all" to use entire validation set.
        tag_name: Name to use for the embedding tag in TensorBoard.
                 If None, uses the experiment name from the logger.
        log_intermediate: If True, also logs embeddings every N epochs during training.
        log_every_n_epochs: How often to log intermediate embeddings (if enabled).
    """

    def __init__(self, num_samples="all", tag_name=None, log_intermediate=False, log_every_n_epochs=10):
        super().__init__()
        self.num_samples = num_samples
        self.tag_name = tag_name
        self.log_intermediate = log_intermediate
        self.log_every_n_epochs = log_every_n_epochs
        self._final_embeddings_logged = False

    def _log_embeddings(self, trainer, pl_module, tag_suffix=""):
        """Helper method to log embeddings to TensorBoard."""
        val_loader = trainer.val_dataloaders
        embeddings = []
        labels = []
        samples_collected = 0

        # Determine how many samples to collect
        if self.num_samples == "all":
            max_samples = len(val_loader.dataset)
        else:
            max_samples = self.num_samples

        pl_module.eval()
        with torch.no_grad():
            for x, y in val_loader:
                if samples_collected >= max_samples:
                    break

                x = x.to(pl_module.device)
                y = y.to(pl_module.device)

                emb = pl_module.get_embeddings(x)
                embeddings.append(emb.cpu())
                labels.append(y.cpu())
                samples_collected += x.shape[0]

        if len(embeddings) > 0:
            embeddings = torch.cat(embeddings, dim=0)[:max_samples]
            labels = torch.cat(labels, dim=0)[:max_samples]

            # Get class names for metadata
            if hasattr(trainer.datamodule, 'classes'):
                class_names = trainer.datamodule.classes
                label_names = [class_names[l.item()] for l in labels]
            else:
                label_names = labels.tolist()

            # Determine tag name
            if self.tag_name is not None:
                tag = self.tag_name
            elif hasattr(trainer.logger, 'name') and trainer.logger.name:
                tag = trainer.logger.name
            else:
                tag = "embeddings"

            # Add suffix if provided (for intermediate logging)
            if tag_suffix:
                tag = f"{tag}_{tag_suffix}"

            # Log to TensorBoard
            trainer.logger.experiment.add_embedding(
                embeddings,
                metadata=label_names,
                global_step=trainer.global_step,
                tag=tag
            )

            print(f"\nLogged {len(embeddings)} embeddings to TensorBoard with tag '{tag}'")

        pl_module.train()

    def on_validation_epoch_end(self, trainer, pl_module):
        """
        Log intermediate embeddings during training if enabled.
        This allows tracking how embeddings evolve during training.
        """
        if not self.log_intermediate:
            return

        # Only log every N epochs
        if (trainer.current_epoch + 1) % self.log_every_n_epochs != 0:
            return

        # Log with epoch suffix
        self._log_embeddings(trainer, pl_module, tag_suffix=f"epoch_{trainer.current_epoch + 1}")

    def on_train_end(self, trainer, pl_module):
        """
        Log final embeddings at the end of training.
        This is called regardless of whether training ended due to max_epochs or early stopping.
        """
        if self._final_embeddings_logged:
            return

        print(f"\n{'='*70}")
        print("Generating final embeddings visualization...")
        print(f"{'='*70}")

        self._log_embeddings(trainer, pl_module, tag_suffix="final")
        self._final_embeddings_logged = True


class ModelNet40DataModule(pl.LightningDataModule):
    """
    DataModule for ModelNet40 voxelized dataset.
    """

    def __init__(
        self,
        data_dir,
        batch_size=32,
        num_workers=4,
        slices=32,
        on_the_fly=False
    ):
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.slices = slices
        self.on_the_fly = on_the_fly
        self.classes = None

    def setup(self, stage=None):
        """Setup train and val datasets."""
        # For now, we use test set as validation (ModelNet40 standard)
        # stage parameter for Lightning compatibility
        _ = stage  # unused

    def train_dataloader(self):
        loader = get_dataloader(
            root_dir=self.data_dir,
            split='train',
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=True,
            slices=self.slices,
            on_the_fly=self.on_the_fly
        )

        # Store class information
        if self.classes is None and hasattr(loader.dataset, 'classes'):
            self.classes = loader.dataset.classes

        return loader

    def val_dataloader(self):
        loader = get_dataloader(
            root_dir=self.data_dir,
            split='test',
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=False,
            slices=self.slices,
            on_the_fly=self.on_the_fly
        )
        return loader

    def test_dataloader(self):
        return self.val_dataloader()


def train_model(args):
    """Train a single model with given configuration."""

    print("="*80)
    print(f"Training {args.model_type.upper()} on ModelNet40")
    print("="*80)
    print(f"Configuration:")
    print(f"  Data directory: {args.data_dir}")
    print(f"  Model: {args.model_type}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {args.learning_rate}")
    print(f"  Max epochs: {args.max_epochs}")
    print(f"  GPUs: {args.gpus}")
    print("="*80)

    # Set random seed for reproducibility
    pl.seed_everything(args.seed)

    # Create data module
    datamodule = ModelNet40DataModule(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        slices=args.slices,
        on_the_fly=args.on_the_fly
    )

    # Create model
    model_classes = {
        '3d': VoxelNet3D,
        '2d': VoxelNet2DMultiView,
        'hybrid': VoxelNetHybrid
    }

    ModelClass = model_classes[args.model_type]
    model = ModelClass(
        num_classes=args.num_classes,
        input_size=args.slices + 1,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        dropout=args.dropout
    )

    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel Statistics:")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    print()

    # Setup logging
    logger = TensorBoardLogger(
        save_dir=args.log_dir,
        name=f'voxelnet_{args.model_type}',
        version=args.version
    )

    # Callbacks
    callbacks = [
        ModelCheckpoint(
            monitor='val/acc',
            mode='max',
            save_top_k=3,
            filename='epoch={epoch:02d}-val_acc={val/acc:.4f}',
            auto_insert_metric_name=False
        ),
        EarlyStopping(
            monitor='val/acc',
            mode='max',
            patience=args.patience,
            verbose=True
        ),
        LearningRateMonitor(logging_interval='epoch'),
        EmbeddingVisualizationCallback(
            num_samples=args.num_embedding_samples if args.num_embedding_samples != -1 else "all",
            tag_name=None,  # Will use experiment name from logger
            log_intermediate=False,  # Only log final embeddings
            log_every_n_epochs=args.log_embeddings_every
        ),
        ResourceMonitoringCallback(
            log_every_n_steps=50,
            log_gpu_memory=True,
            log_cpu_memory=True,
            log_throughput=True,
            log_epoch_summary=True,
            print_system_info=True
        )
    ]

    # Trainer
    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator='gpu' if args.gpus > 0 else 'cpu',
        devices=args.gpus if args.gpus > 0 else 1,
        logger=logger,
        callbacks=callbacks,
        log_every_n_steps=50,
        deterministic=False,
        precision=args.precision
    )

    # Train
    print("\nStarting training...")
    trainer.fit(model, datamodule=datamodule)

    # Test
    print("\nRunning final evaluation on test set...")
    test_results = trainer.test(model, datamodule=datamodule, ckpt_path='best')

    print("\n" + "="*80)
    print("Training Complete!")
    print(f"Best model saved to: {trainer.checkpoint_callback.best_model_path}")
    print(f"Test Accuracy: {test_results[0]['test/acc']:.4f}")
    print(f"TensorBoard logs: {logger.log_dir}")
    print("="*80)

    return model, trainer


def main():
    parser = argparse.ArgumentParser(description='Train 3D Voxel Classification Models')

    # Data arguments
    parser.add_argument('--data_dir', type=str,
                        default='data/VoxelizedModelNet40',
                        help='Path to voxelized ModelNet40 dataset')
    parser.add_argument('--num_classes', type=int, default=40,
                        help='Number of classes')
    parser.add_argument('--slices', type=int, default=32,
                        help='Voxel grid resolution')
    parser.add_argument('--on_the_fly', action='store_true',
                        help='Voxelize on-the-fly (slower but saves disk space)')

    # Model arguments
    parser.add_argument('--model_type', type=str, default='3d',
                        choices=['3d', '2d', 'hybrid', 'all'],
                        help='Model architecture to train')
    parser.add_argument('--dropout', type=float, default=0.5,
                        help='Dropout rate')

    # Training arguments
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=1e-3,
                        help='Initial learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='Weight decay')
    parser.add_argument('--max_epochs', type=int, default=100,
                        help='Maximum number of epochs')
    parser.add_argument('--patience', type=int, default=15,
                        help='Early stopping patience')

    # System arguments
    parser.add_argument('--gpus', type=int, default=1,
                        help='Number of GPUs to use (0 for CPU)')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--precision', type=str, default='32',
                        choices=['16', '32', 'bf16'],
                        help='Training precision')

    # Logging arguments
    parser.add_argument('--log_dir', type=str, default='logs',
                        help='Directory for TensorBoard logs')
    parser.add_argument('--version', type=str, default=None,
                        help='Experiment version name')
    parser.add_argument('--log_embeddings_every', type=int, default=5,
                        help='Log embeddings every N epochs')
    parser.add_argument('--num_embedding_samples', type=int, default=500,
                        help='Number of samples to visualize in embedding space')

    args = parser.parse_args()

    # Verify data directory exists
    if not Path(args.data_dir).exists():
        print(f"ERROR: Data directory not found: {args.data_dir}")
        print("Please run utils/pointcloud_sampling.py first to generate voxelized data")
        sys.exit(1)

    # Train model(s)
    if args.model_type == 'all':
        # Train all three models
        for model_type in ['3d', '2d', 'hybrid']:
            args_copy = argparse.Namespace(**vars(args))
            args_copy.model_type = model_type
            args_copy.version = f'{model_type}_model'
            train_model(args_copy)
            print("\n" + "="*80 + "\n")
    else:
        # Train single model
        train_model(args)

    print("\nAll training complete!")
    print(f"View results with: tensorboard --logdir {args.log_dir}")


if __name__ == "__main__":
    main()
