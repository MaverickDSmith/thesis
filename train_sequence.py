"""
Training script for 1D sequence models on voxelized ModelNet40 data.

Trains sequence models (Transformer, 1D CNN, LSTM, Mamba) on voxel data
linearized with space-filling curves (Morton or Hilbert).

Logs to TensorBoard:
- Train/val loss and accuracy
- Resource usage (GPU memory, CPU, RAM, throughput)
- Epoch timing
- Embedding visualizations at end of training

Usage:
    # Train transformer with Morton curve (default)
    python train_sequence.py --model transformer --curve morton

    # Train 1D CNN with Hilbert curve, 100 epochs
    python train_sequence.py --model 1dcnn --curve hilbert --epochs 100

    # Train LSTM with larger batch size
    python train_sequence.py --model lstm --curve morton --batch_size 128

    # Compare row-major vs Morton vs Hilbert for same model
    python train_sequence.py --model 1dcnn --curve row_major
    python train_sequence.py --model 1dcnn --curve morton
    python train_sequence.py --model 1dcnn --curve hilbert

    # Quick test (5 epochs)
    python train_sequence.py --model mamba --curve morton --epochs 5 --fast_dev_run

    # Use compressed pkl files instead of .voxel files
    python train_sequence.py --model transformer --curve morton \\
        --data_dir compressed_pointclouds/spacefilling_morton_approx
"""

import os
import sys
import argparse
import time

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger

# Add project paths
sys.path.append(os.path.dirname(__file__))

from models.sequence_models import get_sequence_model, SEQUENCE_MODELS
from loaders.sequence_dataloader import SequenceVoxelDataset
from torch.utils.data import DataLoader
from callbacks.resource_monitoring_callback import ResourceMonitoringCallback


class EmbeddingVisualizationCallback(pl.Callback):
    """
    Callback to visualize sequence model embeddings in TensorBoard.

    Logs embeddings from the validation set at the end of training.
    Compatible with sequence models that accept 1D input.
    """

    def __init__(self, num_samples="all", tag_name=None):
        super().__init__()
        self.num_samples = num_samples
        self.tag_name = tag_name
        self._logged = False

    def _log_embeddings(self, trainer, pl_module, tag_suffix=""):
        val_loader = trainer.val_dataloaders
        embeddings = []
        labels = []
        samples_collected = 0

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
                emb = pl_module.get_embeddings(x)
                embeddings.append(emb.cpu())
                labels.append(y.cpu())
                samples_collected += x.shape[0]

        if len(embeddings) > 0:
            embeddings = torch.cat(embeddings, dim=0)[:max_samples]
            labels = torch.cat(labels, dim=0)[:max_samples]

            # Try to get class names
            if hasattr(trainer.datamodule, 'classes'):
                class_names = trainer.datamodule.classes
                label_names = [class_names[l.item()] for l in labels]
            elif hasattr(val_loader.dataset, 'classes'):
                class_names = val_loader.dataset.classes
                label_names = [class_names[l.item()] for l in labels]
            else:
                label_names = labels.tolist()

            tag = self.tag_name or trainer.logger.name or "embeddings"
            if tag_suffix:
                tag = f"{tag}_{tag_suffix}"

            trainer.logger.experiment.add_embedding(
                embeddings,
                metadata=label_names,
                global_step=trainer.global_step,
                tag=tag
            )
            print(f"\nLogged {len(embeddings)} embeddings to TensorBoard with tag '{tag}'")

        pl_module.train()

    def on_train_end(self, trainer, pl_module):
        if self._logged:
            return
        print(f"\n{'='*70}")
        print("Generating final embeddings visualization...")
        print(f"{'='*70}")
        self._log_embeddings(trainer, pl_module, tag_suffix="final")
        self._logged = True


class SequenceDataModule(pl.LightningDataModule):
    """DataModule for sequence-based voxel data."""

    def __init__(
        self,
        data_dir,
        slices=32,
        curve_type='morton',
        reorder_to_curve=True,
        batch_size=64,
        num_workers=4,
        pin_memory=True,
        persistent_workers=False,
        prefetch_factor=2,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.slices = slices
        self.curve_type = curve_type
        self.reorder_to_curve = reorder_to_curve
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.persistent_workers = persistent_workers
        self.prefetch_factor = prefetch_factor
        self.classes = None

    def setup(self, stage=None):
        pass

    def _make_dataset(self, split):
        dataset = SequenceVoxelDataset(
            root_dir=self.data_dir,
            split=split,
            slices=self.slices,
            output_mode='1d',
            curve_type=self.curve_type,
            reorder_to_curve=self.reorder_to_curve,
            return_float=True,
        )
        if self.classes is None and hasattr(dataset, 'classes'):
            self.classes = dataset.classes
        return dataset

    def _make_loader(self, dataset, shuffle):
        kwargs = {
            'batch_size': self.batch_size,
            'shuffle': shuffle,
            'num_workers': self.num_workers,
            'pin_memory': self.pin_memory,
            'drop_last': False,
        }
        if self.num_workers > 0:
            kwargs['persistent_workers'] = self.persistent_workers
            kwargs['prefetch_factor'] = self.prefetch_factor

        return DataLoader(dataset, **kwargs)

    def train_dataloader(self):
        return self._make_loader(self._make_dataset('train'), shuffle=True)

    def val_dataloader(self):
        return self._make_loader(self._make_dataset('test'), shuffle=False)

    def test_dataloader(self):
        return self.val_dataloader()


def train_sequence_model(args):
    """Train a sequence model with the given arguments."""

    # Determine experiment name
    exp_name = f"seq_{args.model}_{args.curve}"
    if args.name:
        exp_name = args.name

    print("=" * 80)
    print(f"Sequence Model Training: {exp_name}")
    print("=" * 80)
    print(f"  Model:       {args.model}")
    print(f"  Ordering:    {args.curve}")
    print(f"  Data dir:    {args.data_dir}")
    print(f"  Batch size:  {args.batch_size}")
    print(f"  Max epochs:  {args.epochs}")
    print(f"  Slices:      {args.slices}")
    print(f"  Seq length:  {args.slices ** 3}")
    print(f"  Device:      {'GPU' if args.gpus > 0 else 'CPU'}")
    print("=" * 80)

    # Set seed
    pl.seed_everything(args.seed)

    # Determine curve settings
    if args.curve == 'row_major':
        reorder_to_curve = False
        # For row_major, data is already in row-major order from binary_encoder.
        # curve_type is unused when reorder_to_curve=False, but set a valid value.
        curve_type = 'morton'
    else:
        reorder_to_curve = True
        curve_type = args.curve

    # Create data module
    datamodule = SequenceDataModule(
        data_dir=args.data_dir,
        slices=args.slices,
        curve_type=curve_type,
        reorder_to_curve=reorder_to_curve,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=2,
    )

    # Build model kwargs from args
    seq_len = args.slices ** 3
    model_kwargs = {
        'num_classes': args.num_classes,
        'seq_len': seq_len,
        'learning_rate': args.lr,
        'weight_decay': args.weight_decay,
        'dropout': args.dropout,
    }

    # Model-specific kwargs
    if args.model == 'transformer':
        model_kwargs.update({
            'd_model': args.d_model,
            'nhead': args.nhead,
            'num_layers': args.num_layers,
            'dim_feedforward': args.dim_feedforward,
            'patch_size': args.patch_size,
            'pooling': args.pooling,
        })
    elif args.model == '1dcnn':
        model_kwargs.update({
            'channels': [32, 64, 128, 256],
            'kernel_size': 7,
        })
    elif args.model == 'lstm':
        model_kwargs.update({
            'hidden_size': args.hidden_size,
            'num_layers': args.num_layers,
            'bidirectional': True,
            'patch_size': args.patch_size,
        })
    elif args.model == 'mamba':
        model_kwargs.update({
            'd_model': args.d_model,
            'd_state': 16,
            'num_layers': args.num_layers,
            'patch_size': args.patch_size,
        })

    model = get_sequence_model(args.model, **model_kwargs)

    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel: {args.model.upper()}")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print()

    # Setup TensorBoard logger
    logger = TensorBoardLogger(
        save_dir=args.log_dir,
        name=exp_name,
    )

    # Callbacks
    callbacks = []

    # Model checkpoint
    callbacks.append(ModelCheckpoint(
        monitor='val/acc',
        mode='max',
        save_top_k=3,
        save_last=True,
        filename='epoch{epoch:02d}-val_acc{val/acc:.4f}',
        auto_insert_metric_name=False,
    ))

    # Early stopping
    if args.patience > 0:
        callbacks.append(EarlyStopping(
            monitor='val/acc',
            mode='max',
            patience=args.patience,
            min_delta=0.001,
            verbose=True,
        ))

    # Learning rate monitor
    callbacks.append(LearningRateMonitor(logging_interval='epoch'))

    # Resource monitoring
    callbacks.append(ResourceMonitoringCallback(
        log_every_n_steps=args.log_every_n_steps,
        log_gpu_memory=True,
        log_cpu_memory=True,
        log_throughput=True,
        log_epoch_summary=True,
        print_system_info=True,
    ))

    # Embedding visualization
    callbacks.append(EmbeddingVisualizationCallback(
        num_samples=args.embedding_samples,
        tag_name=exp_name,
    ))

    # Trainer
    trainer_kwargs = {
        'max_epochs': args.epochs,
        'accelerator': 'gpu' if args.gpus > 0 else 'cpu',
        'devices': args.gpus if args.gpus > 0 else 'auto',
        'logger': logger,
        'callbacks': callbacks,
        'log_every_n_steps': args.log_every_n_steps,
        'deterministic': False,
        'precision': args.precision,
        'gradient_clip_val': args.gradient_clip,
    }

    if args.fast_dev_run:
        trainer_kwargs['fast_dev_run'] = True

    trainer = pl.Trainer(**trainer_kwargs)

    # Train
    print(f"\nStarting training...")
    print(f"Logs will be saved to: {logger.log_dir}\n")

    start_time = time.time()
    trainer.fit(model, datamodule=datamodule)
    train_time = time.time() - start_time

    # Test
    print("\nRunning final evaluation on test set...")
    # fast_dev_run doesn't save checkpoints, so use current weights
    if args.fast_dev_run:
        test_results = trainer.test(model, datamodule=datamodule)
    else:
        test_results = trainer.test(model, datamodule=datamodule, ckpt_path='best')

    # Summary
    print("\n" + "=" * 80)
    print("Training Complete!")
    print(f"  Experiment:     {exp_name}")
    print(f"  Model:          {args.model}")
    print(f"  Ordering:       {args.curve}")
    print(f"  Total time:     {train_time / 60:.1f} minutes")
    if not args.fast_dev_run:
        print(f"  Best model:     {trainer.checkpoint_callback.best_model_path}")
    print(f"  Test Accuracy:  {test_results[0]['test/acc']:.4f}")
    print(f"  Logs:           {logger.log_dir}")
    print("=" * 80)

    print(f"\nView results: tensorboard --logdir {args.log_dir}")

    return model, trainer, test_results


def main():
    parser = argparse.ArgumentParser(
        description='Train sequence models on space-filling curve voxel data',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Quick test
    python train_sequence.py --model 1dcnn --curve morton --epochs 5 --fast_dev_run

    # Train transformer with Morton curve
    python train_sequence.py --model transformer --curve morton --epochs 100

    # Compare all curve types for 1D CNN
    python train_sequence.py --model 1dcnn --curve row_major --epochs 50
    python train_sequence.py --model 1dcnn --curve morton --epochs 50
    python train_sequence.py --model 1dcnn --curve hilbert --epochs 50

    # Train all models with Hilbert curve
    python train_sequence.py --model transformer --curve hilbert
    python train_sequence.py --model 1dcnn --curve hilbert
    python train_sequence.py --model lstm --curve hilbert
    python train_sequence.py --model mamba --curve hilbert

    # Custom experiment name and larger batch size
    python train_sequence.py --model transformer --curve morton \\
        --name my_experiment --batch_size 128 --epochs 200
        """
    )

    # Required
    parser.add_argument('--model', type=str, required=True,
                        choices=list(SEQUENCE_MODELS.keys()),
                        help='Sequence model type')
    parser.add_argument('--curve', type=str, default='morton',
                        choices=['morton', 'hilbert', 'row_major'],
                        help='Space-filling curve type (default: morton)')

    # Data
    parser.add_argument('--data_dir', type=str,
                        default=None,
                        help='Root directory of data. Auto-selects from data/compressed_pointclouds/ based on --curve if not specified')
    parser.add_argument('--slices', type=int, default=32,
                        help='Voxel grid resolution (default: 32)')
    parser.add_argument('--num_classes', type=int, default=40,
                        help='Number of output classes (default: 40)')

    # Training
    parser.add_argument('--epochs', type=int, default=100,
                        help='Maximum training epochs (default: 100)')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size (default: 64)')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate (default: 1e-3)')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='Weight decay (default: 1e-4)')
    parser.add_argument('--dropout', type=float, default=0.1,
                        help='Dropout rate (default: 0.1)')
    parser.add_argument('--gradient_clip', type=float, default=1.0,
                        help='Gradient clipping value (default: 1.0)')
    parser.add_argument('--patience', type=int, default=15,
                        help='Early stopping patience (0 to disable, default: 15)')
    parser.add_argument('--precision', type=str, default='32-true',
                        help='Training precision (default: 32-true)')

    # Model architecture
    parser.add_argument('--d_model', type=int, default=128,
                        help='Model dimension for transformer/mamba (default: 128)')
    parser.add_argument('--nhead', type=int, default=8,
                        help='Number of attention heads for transformer (default: 8)')
    parser.add_argument('--num_layers', type=int, default=4,
                        help='Number of layers (default: 4)')
    parser.add_argument('--dim_feedforward', type=int, default=512,
                        help='Feedforward dimension for transformer (default: 512)')
    parser.add_argument('--hidden_size', type=int, default=256,
                        help='Hidden size for LSTM (default: 256)')
    parser.add_argument('--patch_size', type=int, default=64,
                        help='Patch size for transformer/lstm/mamba (default: 64)')
    parser.add_argument('--pooling', type=str, default='mean',
                        choices=['mean', 'cls'],
                        help='Pooling strategy for transformer (default: mean)')

    # System
    parser.add_argument('--gpus', type=int, default=1,
                        help='Number of GPUs (0 for CPU, default: 1)')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='DataLoader workers (default: 4)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')

    # Logging
    parser.add_argument('--log_dir', type=str, default='logs',
                        help='TensorBoard log directory (default: logs)')
    parser.add_argument('--name', type=str, default=None,
                        help='Experiment name (default: seq_{model}_{curve})')
    parser.add_argument('--log_every_n_steps', type=int, default=50,
                        help='Log metrics every N steps (default: 50)')
    parser.add_argument('--embedding_samples', type=str, default='all',
                        help='Number of embedding samples or "all" (default: all)')

    # Debug
    parser.add_argument('--fast_dev_run', action='store_true',
                        help='Quick validation run (1 train + 1 val batch)')

    args = parser.parse_args()

    # Parse embedding_samples
    if args.embedding_samples != 'all':
        args.embedding_samples = int(args.embedding_samples)

    # Auto-select data directory based on curve type if not specified
    if args.data_dir is None:
        if args.curve == 'row_major':
            # row_major uses binary_encoder data (already in row-major order)
            args.data_dir = os.path.join('data', 'compressed_pointclouds', 'binary_encoder_approx')
        else:
            # morton/hilbert use their respective spacefilling data
            args.data_dir = os.path.join('data', 'compressed_pointclouds', f'spacefilling_{args.curve}_approx')

    # Validate data directory exists
    if not os.path.exists(args.data_dir):
        print(f"ERROR: Data directory not found: {args.data_dir}")
        print()
        print("To generate compressed data, run:")
        print("  1. python sample_pointclouds.py --output_dir data/sampled_pointclouds")
        print("  2. python compress_dataset.py --sampled_dir data/sampled_pointclouds")
        sys.exit(1)

    train_sequence_model(args)


if __name__ == "__main__":
    main()
