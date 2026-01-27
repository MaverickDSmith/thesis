# Technical Reference

Architecture, data formats, compression methods, APIs, and performance characteristics.

## Project Structure

```
voxelization_code/
├── encoders/
│   ├── binary_encoder.py           # Voxelization and SC encoding
│   ├── compression_methods.py      # 9 additional compression methods
│   └── spike_encoding.py           # Neuromorphic spike encoding
├── loaders/
│   └── voxel_dataloader.py         # PyTorch DataLoaders
├── models/
│   └── voxel_models.py             # CNN model architectures
├── callbacks/
│   └── resource_monitoring_callback.py
├── configs/
│   ├── config_loader.py            # Config inheritance and loading
│   ├── base.yaml                   # Template with all options
│   └── *.yaml                      # Model-specific configs
├── utils/
│   ├── pointcloud_sampling.py      # Dataset processing
│   ├── resource_monitor.py         # Resource monitoring utility
│   ├── utils.py                    # Normalization utilities
│   └── clean_modelnet40.py         # Fix malformed .OFF files
├── train_with_config.py            # Config-based training (recommended)
├── train.py                        # Legacy training script
├── compress_dataset.py             # Compression pipeline
├── compare_methods.py              # Compression analysis
└── test_compression_pipeline.py    # Compression tests
```

## Data Flow

```
3D Mesh (.off)
  → Sample Point Cloud (2048 points)
  → Normalize to Unit Sphere
  → Voxelize (33x33x33 binary grid)
  → SC Encode (~30x compression)
  → Save to Disk (.voxel file)
  → DataLoader (decode to tensor)
  → CNN Model
  → Classification (40 classes)
```

## Model Architectures

All models use PyTorch Lightning with `get_embeddings()` for feature extraction, `torchmetrics.Accuracy`, and AdamW optimizer with Cosine Annealing LR.

### VoxelNet3D (3D CNN)

- 4 3D conv blocks: Conv3d + BatchNorm + ReLU + MaxPool
- Global average pooling, 2-layer MLP classifier
- Input: `(B, 33, 33, 33)` -- adds channel dim to `(B, 1, 33, 33, 33)`
- ~2-3M parameters

### VoxelNet2DMultiView

- Extracts 6 orthogonal views: front, back, top, bottom, left, right
- Shared 2D CNN encoder per view, concatenation, MLP fusion
- Processes as `(B*6, 1, 33, 33)`
- ~1-2M parameters

### VoxelNetHybrid

- 3 lighter 3D conv blocks with aggressive pooling
- 3-layer MLP classifier
- Input: `(B, 33, 33, 33)` -- adds channel dim to `(B, 1, 33, 33, 33)`
- ~1-2M parameters

## Data Formats

### .voxel File (pickle)

```python
{
    'grid_encoded': bitarray,      # SC-encoded binary occupancy grid
    'label': int,                  # Class index (0-39)
    'bounds_binary': list[str],    # Min/max bounds as IEEE 754 binary strings
    'metadata': {
        'method': str,             # 'distance' or 'approx'
        'slices': int,             # Grid resolution
        'voxel_size': float,
        'num_occupied': int,       # Count of occupied voxels
        'compression_ratio': float
    }
}
```

### Metadata JSON

```json
{
    "classes": ["airplane", "bathtub", "..."],
    "num_samples": 9843,
    "method": "distance",
    "slices": 32
}
```

### Compression Pickle (.pkl)

```python
{
    'data': {
        'method': 'method_name',
        'num_points': N,
        # method-specific compressed data
    },
    'time': float  # compression time in seconds
}
```

### Compression Log (compression_log.json)

```json
{
    "config": {},
    "results": {
        "train": {
            "classes": {
                "airplane": {
                    "binary_encoder_distance": {
                        "total_time": 45.3,
                        "total_size": 1234567,
                        "num_files": 100,
                        "errors": 0
                    }
                }
            },
            "summary": {}
        },
        "test": {}
    }
}
```

## Data Loading Pipeline

1. `.voxel` file -- `pickle.load()` -- dict with `grid_encoded`, `label`, `metadata`
2. `sc_decoder()` -- decompress SC-encoded bitarray to binary occupancy grid
3. Convert to `torch.BoolTensor`, cast to `torch.float32`
4. Shape: `(33, 33, 33)` for slices=32
5. DataLoader batches: `(B, 33, 33, 33)`

## Compression Methods

### Existing Methods (binary_encoder.py)

| Method | Process | Output | Decompression |
|--------|---------|--------|---------------|
| `binary_encoder_distance` | Point-to-voxel distance checks, SC encode | Compressed bitarray + bounds | Supported |
| `binary_encoder_approx` | Grid-based binning, SC encode | Compressed bitarray + bounds | Supported |

### Additional Methods (compression_methods.py)

| Method | Process | Key Properties |
|--------|---------|----------------|
| `octree` | Recursive 8-child spatial subdivision | Stores points in leaf nodes |
| `binary_octree` | Occupancy-only octree | Smaller, no point storage |
| `binary_octree_sc` | Binary octree + SC encoding | Smallest octree variant |
| `voxel_grid` | Dense occupancy grid | No compression (baseline) |
| `kdtree` | Binary tree, axis-aligned splits | Stores exact points, lossless |
| `bsp_tree` | Binary tree, PCA-based splitting planes | Lossless, more flexible than K-D |
| `rle_voxel` | Voxelize, flatten, run-length encode | Decompression supported |
| `quantized_points` | Normalize, quantize to 16-bit integers | Decompression supported |
| `adaptive_voxel` | Base grid + subdivide dense regions | Variable resolution |

### Comparison Metrics

- **Compression Ratio**: `(num_points * 3 * 4 bytes) / compressed_size`. Higher is better.
- **Chamfer Distance**: `mean(min_dist(orig->recon)) + mean(min_dist(recon->orig))`. Lower is better.
- **Modified Hausdorff Distance**: `max(mean(min_dist(orig->recon)), mean(min_dist(recon->orig)))`. Lower is better.

## Configuration System

`ConfigLoader` in `configs/config_loader.py`:

- YAML parsing with `_base_` inheritance (child values override parent)
- Command-line overrides with dot notation (`training.optimizer.learning_rate=0.001`)
- Type inference: `true/false` to bool, decimals to float, integers to int
- Auto-saves original and resolved configs to experiment log directory

## API Reference

### ResourceMonitor (`utils/resource_monitor.py`)

| Method | Returns |
|--------|---------|
| `get_gpu_memory_stats()` | Dict: `gpu_memory_allocated_mb`, `gpu_memory_reserved_mb`, `gpu_memory_max_allocated_mb`, `gpu_memory_utilization_percent` |
| `get_cpu_memory_stats()` | Dict: `cpu_percent`, `cpu_percent_per_core`, `ram_used_mb`, `ram_percent` |
| `get_all_stats()` | Combined GPU + CPU + RAM dict |
| `get_throughput_stats(batch_size)` | Dict: `batch_time_ms`, `samples_per_second` |
| `start_epoch_timer()` / `get_epoch_time()` | Epoch timing (seconds) |
| `start_batch_timer()` / `get_batch_time()` | Batch timing (seconds) |
| `reset_peak_stats()` | Resets PyTorch peak memory statistics |
| `get_system_info()` | Dict with platform, Python/PyTorch/CUDA versions, GPU info |
| `print_system_info()` | Prints formatted system info to console |

### ResourceMonitoringCallback (`callbacks/resource_monitoring_callback.py`)

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `log_every_n_steps` | int | 50 | Logging frequency |
| `log_gpu_memory` | bool | True | GPU memory tracking |
| `log_cpu_memory` | bool | True | CPU/RAM tracking |
| `log_throughput` | bool | True | Throughput tracking |
| `log_epoch_summary` | bool | True | Epoch-level summaries |
| `print_system_info` | bool | True | Print system info at training start |

Logs all metrics to TensorBoard under `resources/` namespace. Overhead: <1%.

### EmbeddingVisualizationCallback (in training scripts)

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `num_samples` | int/"all" | "all" | Validation samples to use |
| `tag_name` | str/None | None | Custom tag (None = experiment name) |
| `log_intermediate` | bool | False | Log embeddings during training |
| `log_every_n_epochs` | int | 10 | Intermediate logging frequency |

**Tag naming**: `{tag_name or experiment.name or "embeddings"}_{suffix}` where suffix is `final` or `epoch_N`.

**Hooks**: `on_train_end()` always logs final embeddings. `on_validation_epoch_end()` logs intermediate if enabled.

## Performance Characteristics

### Voxelization (ModelNet40, 12,311 samples)

| Method | CPU Time | With GPU |
|--------|----------|----------|
| Distance | 30-60 min | ~2-5x faster |
| Approx | 10-20 min | ~2-5x faster |

### Training (100 epochs, single GPU)

| Model | Time | Expected Accuracy | GPU Memory |
|-------|------|-------------------|------------|
| 3D CNN | ~3-4 hours | ~85-90% | ~8GB |
| 2D Multi-View | ~2-3 hours | ~80-85% | ~4GB |
| Hybrid | ~2-3 hours | ~82-87% | ~6GB |

### Compression Methods (Expected)

| Method | Size | Speed | Accuracy |
|--------|------|-------|----------|
| binary_encoder_distance | Very small | Slow | High |
| binary_encoder_approx | Very small | Fast | High |
| octree | Medium | Medium | Medium |
| binary_octree_sc | Very small | Medium | Medium |
| voxel_grid | Large | Very fast | High |
| kdtree | Large | Fast | Lossless |
| bsp_tree | Medium | Medium | Lossless |
| rle_voxel | Small-Medium | Fast | High |
| quantized_points | Medium | Very fast | High |
| adaptive_voxel | Medium | Medium | High |

## File Organization

```
data/VoxelizedModelNet40/
├── {class_name}/
│   ├── train/{filename}_0001.voxel
│   └── test/{filename}_0001.voxel
├── train_metadata.json
└── test_metadata.json

data/compressed_modelnet40/
├── {method_name}/
│   ├── {class_name}/train/*.pkl
│   ├── {class_name}/test/*.pkl
│   ├── train_metadata.json
│   └── test_metadata.json
└── compression_log.json

logs/{experiment_name}/{version}/
├── config.yaml
├── config_resolved.yaml
├── events.out.tfevents.*
└── checkpoints/*.ckpt

compression_comparison/
├── comparison_results.json
├── comparison_summary.txt
└── figures/*.png
```

## Key Implementation Details

- `slices=32` creates `(slices+1)^3 = 33^3 = 35,937` voxels. Models expect input shape `(B, 33, 33, 33)`.
- Binary encoding uses IEEE 754 float32 for bounds and bitarray SC compression.
- `float_to_binary32_torch()` uses `uint32` (not `int32`) to handle negative floats correctly.
- `get_dataloader()` only passes `persistent_workers` and `prefetch_factor` when `num_workers > 0`.
- Resource monitoring overhead is <1% of training time.
