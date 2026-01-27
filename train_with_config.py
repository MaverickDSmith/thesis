"""
Training script with YAML configuration support for reproducible experiments.
Supports all features from train.py with config-based parameter management.
"""
import os
import sys
import argparse
from pathlib import Path
import shutil

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger

# Add project paths
sys.path.append(os.path.dirname(__file__))
from models.voxel_models import VoxelNet3D, VoxelNet2DMultiView, VoxelNetHybrid
from loaders.voxel_dataloader import get_dataloader
from configs.config_loader import load_config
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
    """DataModule for ModelNet40 voxelized dataset."""

    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        self.data_config = config['data']
        self.dataloader_config = config['data']['dataloader']
        self.classes = None

    def setup(self, stage=None):
        """Setup train and val datasets."""
        _ = stage  # unused

    def train_dataloader(self):
        loader = get_dataloader(
            root_dir=self.data_config['data_dir'],
            split='train',
            batch_size=self.dataloader_config['batch_size'],
            num_workers=self.dataloader_config['num_workers'],
            shuffle=self.dataloader_config['shuffle_train'],
            slices=self.data_config['slices'],
            on_the_fly=self.data_config['on_the_fly'],
            pin_memory=self.dataloader_config.get('pin_memory', True),
            persistent_workers=self.dataloader_config.get('persistent_workers', False),
            prefetch_factor=self.dataloader_config.get('prefetch_factor', 2),
            drop_last=self.dataloader_config.get('drop_last', False)
        )

        if self.classes is None and hasattr(loader.dataset, 'classes'):
            self.classes = loader.dataset.classes

        return loader

    def val_dataloader(self):
        # Use get_dataloader for consistency
        loader = get_dataloader(
            root_dir=self.data_config['data_dir'],
            split='test',
            batch_size=self.dataloader_config['batch_size'],
            num_workers=self.dataloader_config['num_workers'],
            shuffle=self.dataloader_config['shuffle_val'],
            slices=self.data_config['slices'],
            on_the_fly=self.data_config['on_the_fly'],
            pin_memory=self.dataloader_config.get('pin_memory', True),
            persistent_workers=self.dataloader_config.get('persistent_workers', False),
            prefetch_factor=self.dataloader_config.get('prefetch_factor', 2),
            drop_last=self.dataloader_config.get('drop_last', False)
        )
        return loader

    def test_dataloader(self):
        return self.val_dataloader()


def create_model_from_config(config: dict):
    """Create model based on configuration."""
    model_type = config['model']['type']
    arch_config = config['model']['architecture']
    num_classes = config['data']['num_classes']

    model_classes = {
        '3d': VoxelNet3D,
        '2d': VoxelNet2DMultiView,
        'hybrid': VoxelNetHybrid
    }

    if model_type not in model_classes:
        raise ValueError(f"Unknown model type: {model_type}")

    # Common parameters
    model_params = {
        'num_classes': num_classes,
        'input_size': arch_config['input_size'],
        'learning_rate': config['training']['optimizer']['learning_rate'],
        'weight_decay': config['training']['optimizer']['weight_decay'],
        'dropout': arch_config['dropout']
    }

    ModelClass = model_classes[model_type]
    model = ModelClass(**model_params)

    return model


def train_with_config(config: dict, config_path: str = None):
    """Train a model using configuration dictionary."""

    exp_config = config['experiment']
    print("=" * 80)
    print(f"Training: {exp_config['name']}")
    print("=" * 80)
    print(f"Description: {exp_config['description']}")
    if exp_config.get('tags'):
        print(f"Tags: {', '.join(exp_config['tags'])}")
    print("=" * 80)

    # Set random seed
    pl.seed_everything(config['seed'])

    # Create data module
    datamodule = ModelNet40DataModule(config)

    # Create model
    model = create_model_from_config(config)

    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel: {config['model']['type'].upper()}")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print()

    # Setup logging
    logger = TensorBoardLogger(
        save_dir=config['logging']['log_dir'],
        name=exp_config['name'],
        version=exp_config['version']
    )

    # Save config to log directory
    if config_path:
        log_dir = Path(logger.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy(config_path, log_dir / 'config.yaml')

        # Also save the full resolved config
        from configs.config_loader import ConfigLoader
        loader = ConfigLoader()
        loader.save_config(config, log_dir / 'config_resolved.yaml')

    # Callbacks
    callbacks = []

    # Model checkpoint
    ckpt_config = config['training']['checkpoint']
    callbacks.append(ModelCheckpoint(
        monitor=ckpt_config['monitor'],
        mode=ckpt_config['mode'],
        save_top_k=ckpt_config['save_top_k'],
        save_last=ckpt_config['save_last'],
        filename=ckpt_config['filename'],
        auto_insert_metric_name=ckpt_config['auto_insert_metric_name']
    ))

    # Early stopping
    if config['training']['early_stopping']['enabled']:
        es_config = config['training']['early_stopping']
        callbacks.append(EarlyStopping(
            monitor=es_config['monitor'],
            mode=es_config['mode'],
            patience=es_config['patience'],
            min_delta=es_config['min_delta'],
            verbose=True
        ))

    # Learning rate monitor
    if config['logging'].get('log_learning_rate', True):
        callbacks.append(LearningRateMonitor(logging_interval='epoch'))

    # Embedding visualization
    if config['logging']['embeddings']['enabled']:
        emb_config = config['logging']['embeddings']
        callbacks.append(EmbeddingVisualizationCallback(
            num_samples=emb_config['num_samples'],
            tag_name=emb_config.get('tag_name', None),
            log_intermediate=emb_config.get('log_intermediate', False),
            log_every_n_epochs=emb_config.get('log_every_n_epochs', 10)
        ))

    # Resource monitoring
    if config['logging'].get('resource_monitoring', {}).get('enabled', True):
        monitor_config = config['logging'].get('resource_monitoring', {})
        callbacks.append(ResourceMonitoringCallback(
            log_every_n_steps=monitor_config.get('log_every_n_steps', config['logging']['log_every_n_steps']),
            log_gpu_memory=monitor_config.get('log_gpu_memory', True),
            log_cpu_memory=monitor_config.get('log_cpu_memory', True),
            log_throughput=monitor_config.get('log_throughput', True),
            log_epoch_summary=monitor_config.get('log_epoch_summary', True),
            print_system_info=monitor_config.get('print_system_info', True)
        ))

    # Trainer configuration
    trainer_config = {
        'max_epochs': config['training']['max_epochs'],
        'accelerator': config['system']['accelerator'],
        'devices': config['system']['devices'],
        'logger': logger,
        'callbacks': callbacks,
        'log_every_n_steps': config['logging']['log_every_n_steps'],
        'deterministic': config['system']['deterministic'],
        'precision': config['system']['precision'],
        'gradient_clip_val': config['training']['gradient_clip_val'],
        'accumulate_grad_batches': config['training']['accumulate_grad_batches'],
        'val_check_interval': config['training']['val_check_interval'],
        'check_val_every_n_epoch': config['training']['check_val_every_n_epoch'],
    }

    # Add debugging options if set
    if config['system'].get('fast_dev_run', False):
        trainer_config['fast_dev_run'] = True
    if config['system'].get('overfit_batches', 0) > 0:
        trainer_config['overfit_batches'] = config['system']['overfit_batches']
    if config['system'].get('limit_train_batches', 1.0) < 1.0:
        trainer_config['limit_train_batches'] = config['system']['limit_train_batches']
    if config['system'].get('limit_val_batches', 1.0) < 1.0:
        trainer_config['limit_val_batches'] = config['system']['limit_val_batches']

    # Enable benchmarking if requested
    if config['system'].get('benchmark', False):
        torch.backends.cudnn.benchmark = True

    trainer = pl.Trainer(**trainer_config)

    # Train
    print("\nStarting training...")
    print(f"Logs will be saved to: {logger.log_dir}\n")
    trainer.fit(model, datamodule=datamodule)

    # Test
    print("\nRunning final evaluation on test set...")
    test_results = trainer.test(model, datamodule=datamodule, ckpt_path='best')

    print("\n" + "=" * 80)
    print("Training Complete!")
    print(f"Best model: {trainer.checkpoint_callback.best_model_path}")
    print(f"Test Accuracy: {test_results[0]['test/acc']:.4f}")
    print(f"Logs: {logger.log_dir}")
    print("=" * 80)

    return model, trainer, test_results


def main():
    parser = argparse.ArgumentParser(
        description='Train voxel classification models with YAML configs'
    )

    parser.add_argument('--config', '-c', type=str, required=True,
                        help='Path to config file (e.g., configs/3d_cnn.yaml)')
    parser.add_argument('--override', '-o', nargs='*', default=[],
                        help='Override config values (e.g., training.max_epochs=50)')

    args = parser.parse_args()

    # Parse overrides
    overrides = {}
    for override in args.override:
        if '=' not in override:
            print(f"Warning: Invalid override format '{override}', skipping")
            continue
        key, value = override.split('=', 1)

        # Try to parse value as int, float, or bool
        try:
            if value.lower() in ['true', 'false']:
                value = value.lower() == 'true'
            elif '.' in value:
                value = float(value)
            else:
                value = int(value)
        except ValueError:
            pass  # Keep as string

        overrides[key] = value

    # Load config
    print(f"Loading config: {args.config}")
    if overrides:
        print(f"Overrides: {overrides}")

    config = load_config(args.config, overrides)

    # Verify data directory exists
    if not Path(config['data']['data_dir']).exists():
        print(f"ERROR: Data directory not found: {config['data']['data_dir']}")
        print("Please run utils/pointcloud_sampling.py first to generate voxelized data")
        sys.exit(1)

    # Train
    train_with_config(config, args.config)

    print(f"\nView results: tensorboard --logdir {config['logging']['log_dir']}")


if __name__ == "__main__":
    main()
