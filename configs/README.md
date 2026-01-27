# Configuration System

This directory contains YAML configuration files for reproducible experiments.

## Quick Start

```bash
# Train with a config file
python train_with_config.py --config configs/3d_cnn.yaml

# Override specific values
python train_with_config.py --config configs/base.yaml \
    --override training.max_epochs=50 data.dataloader.batch_size=16

# Quick test run
python train_with_config.py --config configs/quick_test.yaml
```

## Available Configs

### Base Configs

- **`base.yaml`** - Base configuration with all available options and documentation
  - Use this as a template for creating new configs
  - Contains detailed comments explaining each parameter

### Model-Specific Configs

- **`3d_cnn.yaml`** - 3D CNN configuration
  - Full 3D voxel processing
  - Batch size: 16 (memory intensive)
  - Best for: Maximum accuracy

- **`2d_multiview.yaml`** - 2D Multi-View CNN configuration
  - Projects 3D to 6 orthogonal views
  - Batch size: 32 (memory efficient)
  - Best for: Resource-constrained environments

- **`hybrid.yaml`** - Hybrid 3D + MLP configuration
  - Lightweight 3D conv + MLP
  - Batch size: 24 (balanced)
  - Best for: Balance between speed and accuracy

### Special Configs

- **`quick_test.yaml`** - Quick test configuration
  - 5 epochs, small batches
  - Reduced logging
  - Best for: Debugging and rapid iteration

## Config File Structure

```yaml
# Experiment metadata
experiment:
  name: "experiment_name"
  version: null  # Auto-generated timestamp if null
  description: "Description of this experiment"
  tags: ["tag1", "tag2"]
  notes: "Additional notes"

# Random seed
seed: 42

# Data configuration
data:
  data_dir: "path/to/data"
  num_classes: 40
  slices: 32
  on_the_fly: false

  dataloader:
    batch_size: 32
    num_workers: 4
    persistent_workers: true
    pin_memory: true
    prefetch_factor: 2
    drop_last: false
    shuffle_train: true
    shuffle_val: false
    shuffle_test: false

# Model configuration
model:
  type: "3d"  # or "2d", "hybrid"
  architecture:
    input_size: 33
    dropout: 0.5
    # Model-specific settings...

# Training configuration
training:
  optimizer:
    type: "adamw"
    learning_rate: 0.001
    weight_decay: 0.0001

  lr_scheduler:
    type: "cosine"
    # Scheduler-specific settings...

  max_epochs: 100
  gradient_clip_val: 1.0
  accumulate_grad_batches: 1

  early_stopping:
    enabled: true
    monitor: "val/acc"
    patience: 15

  checkpoint:
    monitor: "val/acc"
    save_top_k: 3

# System configuration
system:
  accelerator: "gpu"
  devices: 1
  precision: "32"
  deterministic: false
  benchmark: true

# Logging configuration
logging:
  log_dir: "logs"
  log_every_n_steps: 50
  embeddings:
    enabled: true
    log_every_n_epochs: 5
```

## Config Inheritance

Configs support inheritance using the `_base_` key:

```yaml
# my_experiment.yaml
_base_: "base.yaml"  # Inherit from base

# Override only what you need
experiment:
  name: "my_experiment"

training:
  max_epochs: 200  # Override just this value
```

## Command-Line Overrides

Override any config value from the command line:

```bash
# Override single values
python train_with_config.py --config configs/3d_cnn.yaml \
    --override training.max_epochs=200

# Override multiple values
python train_with_config.py --config configs/base.yaml \
    --override \
        model.type=hybrid \
        training.max_epochs=50 \
        data.dataloader.batch_size=16 \
        system.precision=16
```

Use dot notation to access nested values:
- `training.optimizer.learning_rate`
- `data.dataloader.num_workers`
- `model.architecture.dropout`

## DataLoader Configuration

The config system exposes all PyTorch DataLoader parameters:

```yaml
data:
  dataloader:
    batch_size: 32             # Samples per batch
    num_workers: 4             # Parallel data loading workers
    persistent_workers: true   # Keep workers alive between epochs
    pin_memory: true           # Pin memory for faster GPU transfer
    prefetch_factor: 2         # Batches to prefetch per worker
    drop_last: false           # Drop incomplete batches
    shuffle_train: true        # Shuffle training data
    shuffle_val: false         # Don't shuffle validation
    shuffle_test: false        # Don't shuffle test
```

### Performance Tips

**For Maximum Speed:**
```yaml
num_workers: 8
persistent_workers: true
pin_memory: true
prefetch_factor: 4
```

**For Debugging:**
```yaml
num_workers: 0  # Single-threaded for easier debugging
persistent_workers: false
```

**For Limited RAM:**
```yaml
num_workers: 2
persistent_workers: false
prefetch_factor: 1
```

## Reproducibility

For fully reproducible experiments:

1. **Set fixed seed:**
   ```yaml
   seed: 42
   ```

2. **Enable deterministic mode:**
   ```yaml
   system:
     deterministic: true  # Note: This may be slower
     benchmark: false
   ```

3. **Use fixed number of workers:**
   ```yaml
   data:
     dataloader:
       num_workers: 0  # Or use deterministic worker seeding
   ```

4. **Save the config:**
   - Config is automatically saved to the experiment log directory
   - Both original and resolved configs are saved

5. **Document everything:**
   ```yaml
   experiment:
     description: "Detailed description of what you're testing"
     notes: "Important observations, hardware used, etc."
   ```

## Creating New Configs

### Method 1: Inherit from Base

```yaml
# my_config.yaml
_base_: "base.yaml"

experiment:
  name: "my_experiment"

# Override specific values
training:
  max_epochs: 150
```

### Method 2: Copy and Modify

```bash
cp configs/3d_cnn.yaml configs/my_experiment.yaml
# Edit my_experiment.yaml
```

### Method 3: Start from Scratch

Use `base.yaml` as reference for all available options.

## Testing Configs

Validate a config without training:

```python
from configs.config_loader import load_config

# Load and print config
config = load_config('configs/3d_cnn.yaml')
print(config)
```

Or use the config loader directly:

```bash
python configs/config_loader.py configs/3d_cnn.yaml
```

## Experiment Tracking

Each experiment automatically saves:

1. **Original config** - The config file you provided
2. **Resolved config** - Full config after inheritance and defaults
3. **TensorBoard logs** - Training metrics and embeddings
4. **Model checkpoints** - Best models based on validation accuracy

All saved to: `logs/{experiment_name}/{version}/`

## Tips and Best Practices

1. **Start with quick_test.yaml** for new experiments
2. **Use descriptive names** for experiments
3. **Add tags** to organize related experiments
4. **Document in notes** what you're testing
5. **Version your configs** in git alongside code
6. **Use overrides** for quick parameter sweeps
7. **Keep base.yaml** updated with new options

## Example Workflow

```bash
# 1. Quick test to verify setup
python train_with_config.py --config configs/quick_test.yaml

# 2. Full training run
python train_with_config.py --config configs/3d_cnn.yaml

# 3. Hyperparameter sweep
for lr in 0.001 0.0001 0.00001; do
    python train_with_config.py --config configs/3d_cnn.yaml \
        --override training.optimizer.learning_rate=$lr
done

# 4. View results
tensorboard --logdir logs
```

## Advanced Usage

### Custom Learning Rate Schedules

```yaml
training:
  lr_scheduler:
    type: "cosine"
    warmup_epochs: 10
    cosine:
      T_max: 100
      eta_min: 0.000001
```

### Debugging Options

```yaml
system:
  fast_dev_run: true        # Run 1 batch for quick debugging
  overfit_batches: 10       # Overfit on 10 batches to test model capacity
  limit_train_batches: 0.1  # Use only 10% of training data
```

### Multiple GPU Training

```yaml
system:
  accelerator: "gpu"
  devices: 2  # Use 2 GPUs
```

## Troubleshooting

**Config file not found:**
- Use full path: `--config /full/path/to/config.yaml`
- Or relative to project root: `--config configs/base.yaml`

**Override not working:**
- Check dot notation: `training.optimizer.learning_rate` not `training/optimizer/learning_rate`
- Use quotes for strings: `--override model.type=3d`

**Inheritance issues:**
- Check `_base_` path is correct
- Base configs are relative to `configs/` directory

## Config Schema Reference

See `base.yaml` for complete documentation of all available options.
