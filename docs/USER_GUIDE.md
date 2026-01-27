# User Guide

Complete usage guide for the 3D Voxel Classification pipeline on ModelNet40.

## Installation

```bash
# Create virtual environment
python -m venv .venv
.venv\Scripts\activate  # Windows
source .venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

## Data Pipeline

### 1. Fix Malformed .OFF Files (if needed)

```bash
python utils/clean_modelnet40.py
```

### 2. Voxelize Dataset

Ensure ModelNet40 is downloaded to `data/ModelNet40/`, then:

```bash
python utils/pointcloud_sampling.py \
  --input_dir data/ModelNet40 \
  --output_dir data/VoxelizedModelNet40 \
  --num_points 2048 \
  --slices 32 \
  --method distance \
  --device cpu
```

| Argument | Description | Default |
|----------|-------------|---------|
| `--num_points` | Points to sample per mesh | 2048 |
| `--slices` | Voxel grid resolution (32 creates a 33x33x33 grid) | 32 |
| `--method` | `distance` (accurate, slower) or `approx` (fast) | distance |
| `--device` | `cpu` or `cuda` | cpu |
| `--voxel_size` | Scaling factor | 1.0 |
| `--occupancy_threshold` | Min points per voxel | 1 |

Output: compressed `.voxel` files with SC-encoded binary grids (~30x compression).

### 3. Test Voxelization

```bash
python test_voxelization.py          # With 3D visualization
python test_voxelization.py --no-viz  # Without visualization
```

The visualization displays 5 sequential Open3D windows:
1. **Original mesh** -- input geometry
2. **Sampled point cloud** (gray) -- 2048 surface points
3. **Distance method** (red) vs original (gray)
4. **Approx method** (blue) vs original (gray)
5. **Comparison** -- both methods overlaid (red vs blue)

Close each window to advance. Controls: left-drag = rotate, scroll = zoom, right-drag = pan, Q/ESC = close.

## Training

### Config-Based Training (Recommended)

```bash
python train_with_config.py --config configs/3d_cnn.yaml

# Quick 5-epoch test
python train_with_config.py --config configs/quick_test.yaml

# Override parameters
python train_with_config.py --config configs/base.yaml \
  --override training.max_epochs=50 model.type=hybrid
```

**Available configs:** `3d_cnn.yaml` (best accuracy), `2d_multiview.yaml` (memory efficient), `hybrid.yaml` (balanced), `quick_test.yaml` (5-epoch debug), `base.yaml` (template).

See `configs/README.md` for the full configuration reference.

### Legacy Training

```bash
python train.py --data_dir data/VoxelizedModelNet40 --model_type 3d --gpus 1
python train.py --model_type all --gpus 1  # Train all three models
```

### Monitoring with TensorBoard

```bash
tensorboard --logdir logs
```

Navigate to `http://localhost:6006`:
- **Scalars tab** -- loss, accuracy, learning rate, resource metrics
- **Projector tab** -- embedding visualizations

## Configuration System

YAML-based configs with inheritance and command-line overrides. Full reference in `configs/README.md`.

### Inheritance

```yaml
# my_experiment.yaml
_base_: "base.yaml"
experiment:
  name: "my_experiment"
training:
  max_epochs: 200  # Override only what changes
```

### Command-Line Overrides

```bash
python train_with_config.py --config configs/base.yaml \
  --override training.optimizer.learning_rate=0.001 \
             data.dataloader.batch_size=16 \
             system.precision=16
```

### DataLoader Performance Tuning

```yaml
data:
  dataloader:
    batch_size: 32
    num_workers: 4
    persistent_workers: true    # Keep workers alive between epochs
    pin_memory: true            # Faster GPU transfer
    prefetch_factor: 2          # Batches to prefetch per worker
    drop_last: false
    shuffle_train: true
    shuffle_val: false
    shuffle_test: false
```

| Preset | num_workers | persistent_workers | pin_memory | prefetch_factor |
|--------|-------------|-------------------|------------|-----------------|
| Max speed | 8 | true | true | 4 |
| Balanced | 4 | true | true | 2 |
| Debugging | 0 | false | true | -- |
| Low RAM | 2 | false | false | 1 |

### Reproducibility

```yaml
seed: 42
system:
  deterministic: true   # Slower but reproducible
  benchmark: false
```

## Resource Monitoring

Enabled by default. Tracks GPU memory, CPU/RAM usage, and throughput in TensorBoard under `resources/`.

### Key Metrics

| Metric | Description |
|--------|-------------|
| `resources/gpu_memory_allocated_mb` | Current GPU memory |
| `resources/gpu_memory_utilization_percent` | GPU usage % |
| `resources/cpu_percent` | CPU utilization |
| `resources/ram_used_mb` | Process RAM |
| `resources/samples_per_second` | Training throughput |
| `resources/epoch_time_minutes` | Epoch duration |
| `resources/epoch_gpu_memory_peak_mb` | Peak GPU per epoch |

### Configuration

```yaml
logging:
  resource_monitoring:
    enabled: true
    log_every_n_steps: 50
    log_gpu_memory: true
    log_cpu_memory: true
    log_throughput: true
    log_epoch_summary: true
    print_system_info: true
```

Disable via override: `--override logging.resource_monitoring.enabled=false`

### Comparing Runs

Train multiple configs and select them side-by-side in TensorBoard:

```bash
python train_with_config.py --config configs/3d_cnn.yaml
python train_with_config.py --config configs/2d_multiview.yaml
python train_with_config.py --config configs/hybrid.yaml
tensorboard --logdir logs
```

## Embedding Visualization

Embeddings are logged at the end of training (whether from reaching `max_epochs` or early stopping), tagged with the experiment name.

### Configuration

```yaml
logging:
  embeddings:
    enabled: true
    num_samples: "all"           # Or a number like 500
    tag_name: null               # null = auto-use experiment.name
    log_intermediate: false      # Only log at end (recommended)
    log_every_n_epochs: 10       # Only used if log_intermediate=true
```

### Viewing Embeddings

1. Start TensorBoard: `tensorboard --logdir logs`
2. Open the **PROJECTOR** tab
3. Select an embedding from the dropdown (e.g., `voxelnet_3d_cnn_final`)
4. Choose visualization: PCA, t-SNE, or UMAP
5. Color by "label" to see class clustering

Each run produces a uniquely tagged embedding. Switch between them in the dropdown to compare models.

### Optional: Track Evolution

```yaml
logging:
  embeddings:
    log_intermediate: true
    log_every_n_epochs: 5
```

Creates tags: `{name}_epoch_5`, `{name}_epoch_10`, ..., `{name}_final`.

## Compression Study

Compares 11 compression methods for 3D point cloud data.

### Quick Test

```bash
python test_compression_pipeline.py
```

### Full Pipeline

```bash
# Step 1: Compress dataset
python compress_dataset.py

# Step 2: Compare methods
python compare_methods.py

# Step 3: View results
cat compression_comparison/comparison_summary.txt
```

Or use: `run_compression_study.bat` (Windows) / `./run_compression_study.sh` (Linux/Mac).

### Custom Configuration

```bash
# Specific methods only
python compress_dataset.py --methods binary_encoder_approx octree kdtree

# GPU acceleration (binary_encoder methods)
python compress_dataset.py --device cuda

# Higher resolution
python compress_dataset.py --num_points 4096 --slices 64 --octree_depth 10

# Lower resolution (faster)
python compress_dataset.py --num_points 1024 --slices 16 --octree_depth 6
```

### Understanding Results

- **Compression Ratio**: Higher is better. `(raw_size) / (compressed_size)`
- **Chamfer Distance**: Lower is better. <0.01 excellent, 0.01-0.05 good, >0.05 poor
- **Speed**: Seconds per file. <0.1s very fast, 0.1-0.5s fast, >2s slow

Output is in `compression_comparison/` with JSON results, text summary, and PNG figures.

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Missing voxelized data | Run `python utils/pointcloud_sampling.py` first |
| Out of memory | Reduce `batch_size`, use `2d`/`hybrid` model, or reduce `slices` |
| Slow voxelization | Use `--method approx`, `--device cuda`, or reduce `--num_points` |
| Config override not working | Use dot notation: `training.max_epochs=50` |
| Embeddings not appearing | Verify `embeddings.enabled: true`, check PROJECTOR tab, refresh browser |
| `ModuleNotFoundError: psutil` | `pip install psutil>=5.9.0` |
| GPU metrics showing zeros | Verify CUDA is available and `accelerator: "gpu"` in config |
| Import errors | Run from project root, not subdirectories |
| Visualization won't open | `pip install open3d`, requires display (not headless) |
| `persistent_workers` error | Handled automatically when `num_workers=0` |
| Compression too slow | Use `--device cuda`, fewer methods, or lower resolution |
