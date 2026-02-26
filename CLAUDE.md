# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a 3D voxel classification pipeline for ModelNet40 dataset. The project converts 3D meshes to compressed voxel representations and trains CNN models (3D CNN, 2D Multi-View, Hybrid) using PyTorch Lightning. Key features include binary voxel encoding with ~30x compression, TensorBoard integration for embeddings visualization, and resource monitoring.

**NEW: Compression Study** - The project now includes a comprehensive compression comparison framework to evaluate different 3D point cloud compression methods. See [docs/USER_GUIDE.md](docs/USER_GUIDE.md) and [docs/TECHNICAL_REFERENCE.md](docs/TECHNICAL_REFERENCE.md) for details.


## Claude Behavior Guidelines

### File Creation Rules
**ONLY create new files when:**
- User explicitly requests a new file ("create a file for X")
- Implementing a new module that needs its own file
- Adding a test file for new functionality
- Creating required config files (YAML, JSON)

**NEVER create files for:**
- Explanations (explain in chat instead)
- Examples (show in chat with code blocks)
- Summaries or "decision logs" (use git commits)
- Tracking changes (that's what git history is for)
- Documentation unless explicitly requested

**Markdown files are expensive:**
- Each .md file costs tokens when I read it
- Only create .md files when user specifically asks
- Don't create docs/guides/notes/logs unless requested

### Code Modification Rules
**When reviewing/debugging code:**
1. Identify the issue
2. Explain the problem in chat
3. Suggest a fix in chat
4. Wait for user to say "implement that" before writing code

**Don't preemptively:**
- Rewrite entire files
- Create multiple solution attempts
- Refactor unless asked

### Communication Style
- Be concise by default
- Use chat for explanations, not new files
- Ask clarifying questions before substantial work
- If explanation requires >3 paragraphs, ask if user wants more detail


## Restricted Operations

### Never Run Without Permission
- `rm -rf` or mass file deletion
- `pip install` without updating requirements.txt
- Modifications to `data/ModelNet40/` (original dataset)
- GPU training commands (expensive - ask about compute budget first)
- Full dataset compression (2-4 hours - confirm first)

### Safe Operations (Always OK)
- `git status`, `git diff`, `git log`
- Reading files with `cat`, `type`, or Python scripts
- Running test scripts (e.g., `test_voxelization.py --no-viz`)
- Quick validation commands

### Ask First
- `git push` (user may want to review commits)
- Training runs >10 epochs (time/resource cost)
- Creating new experiment configs
- Modifying existing configs (suggest changes, don't edit directly)


## Development Commands

### Running Python in the Environment
**ALWAYS use the virtual environment for all Python commands:**
```bash
# Windows (REQUIRED)
.venv\Scripts\python.exe script.py
.venv\Scripts\python.exe -m pytest

# DO NOT use system Python
python script.py  # WRONG
py script.py      # WRONG
```

**Installing packages:**
```bash
# Correct workflow
1. Add package to requirements.txt
2. .venv\Scripts\pip install -r requirements.txt

# NEVER install without updating requirements.txt
```

**Running specific commands:**
```bash
# Training
.venv\Scripts\python.exe train_with_config.py --config configs/3d_cnn.yaml

# Testing
.venv\Scripts\python.exe test_voxelization.py

# Compression study
.venv\Scripts\python.exe test_compression_pipeline.py
```

### Setup
```bash
# Create virtual environment
python -m venv .venv
.venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### Data Pipeline
```bash
# Step 1: Fix malformed .OFF files (if needed)
python utils/clean_modelnet40.py

# Step 2: Voxelize dataset (required before training)
python utils/pointcloud_sampling.py \
  --input_dir data/ModelNet40 \
  --output_dir data/VoxelizedModelNet40 \
  --num_points 2048 \
  --slices 32 \
  --method distance \
  --device cpu

# Step 3: Test voxelization (with visualization)
python test_voxelization.py
python test_voxelization.py --no-viz  # Skip visualization
```

### Training
```bash
# Recommended: Config-based training
python train_with_config.py --config configs/3d_cnn.yaml
python train_with_config.py --config configs/quick_test.yaml  # 5 epochs for testing

# Override config values
python train_with_config.py --config configs/base.yaml \
  --override training.max_epochs=50 model.type=hybrid

# Legacy: Command-line args
python train.py --data_dir data/VoxelizedModelNet40 --model_type 3d --gpus 1
```

### Monitoring
```bash
# View training metrics and embeddings
tensorboard --logdir logs
```

### Compression Study
```bash
# Quick test (5 min)
python test_compression_pipeline.py

# Full compression comparison (2-4 hours) - RECOMMENDED WORKFLOW
# Step 1: Pre-sample point clouds (ensures fair comparison)
python sample_pointclouds.py --output_dir data/sampled_pointclouds

# Step 2: Compress using pre-sampled points (--slices controls ALL methods)
python compress_dataset.py --sampled_dir data/sampled_pointclouds --slices 32

# Step 3: Compare methods using same pre-sampled points
python compare_methods.py --sampled_dir data/sampled_pointclouds

# Change resolution (all methods adapt automatically):
python compress_dataset.py --sampled_dir data/sampled_pointclouds --slices 64

# Legacy workflow (not recommended - random sampling affects IoU):
# python compress_dataset.py --input_dir data/ModelNet40
# python compare_methods.py --original_dir data/ModelNet40
```

**Resolution handling:**
- `compress_dataset.py` uses a single `--slices` parameter for ALL methods
  - Octree depth derived automatically: `depth = log2(slices)`
  - Adaptive voxel params derived: `base * sub = slices`
  - Must be a power of 2 for octree methods
- `compare_methods.py` reads resolution from compressed file metadata — no hardcoded resolution
  - Per-class fidelity metrics (Chamfer, Hausdorff, IoU) and per-class timing are stored in results
  - Volumetric IoU evaluation uses the method's actual resolution from metadata
- Timing uses `time.perf_counter()` for high-resolution measurement (compression time only, no I/O)

**Outputs (`data/comparisons/`):**
- `comparison_results.json` — per-method and per-class metrics
- `comparison_summary.txt` — human-readable report with:
  - Method tables (compression ratio, Chamfer, Hausdorff, IoU)
  - Fidelity tiers based on Chamfer Distance
  - Pareto-optimal methods
  - Per-class compression analysis (class wins, spread, easiest/hardest classes, R^2 correlation)
  - Per-class fidelity analysis (best/worst class per method)
  - Compression speed by method (avg/min/max/std ms per file)
- `figures/` — PNG visualizations:
  - `file_size_comparison.png` — side-by-side file size + compression ratio
  - `fidelity_comparison.png` — 3-panel (Chamfer, Hausdorff, IoU) with error bars
  - `pareto_frontier.png` — Chamfer Distance vs Compression Ratio tradeoff
  - `fidelity_vs_filesize.png` — scatter plot
  - `class_wins.png` — which method wins most classes
  - `compression_heatmap.png` — methods × classes compression ratio matrix
  - `compression_vs_complexity.png` — scatter with R² regression lines
  - `compression_spread.png` — box plot of per-class ratio distribution
  - `fidelity_heatmap.png` — 3-panel per-class fidelity (Chamfer, Hausdorff, IoU)
  - `compression_timing.png` — per-class speed distribution box plot

### Testing Configuration
```bash
# Test dataloader config system
python test_dataloader_config.py

# Validate a config file
python configs/config_loader.py configs/3d_cnn.yaml
```

## Architecture Overview

### Data Flow
1. **Raw Data**: ModelNet40 meshes (.off files) in `data/ModelNet40/`
2. **Voxelization**: `utils/pointcloud_sampling.py` → samples points → voxelizes → SC-encodes → `.voxel` files
3. **Loading**: `loaders/voxel_dataloader.py` → decodes `.voxel` files → PyTorch DataLoader
4. **Training**: `models/voxel_models.py` → 3 model architectures → PyTorch Lightning training loop
5. **Logging**: TensorBoard logs (metrics, embeddings, resources) in `logs/`

### Key Components

**Encoders** (`encoders/`):
- `binary_encoder.py`: Core voxelization with two methods:
  - `distance`: Accurate point-to-voxel distance checks (slower, ~30-60 min)
  - `approx`: Grid-based binning (faster, ~10-20 min)
- Produces binary occupancy grids compressed with Sparse Coding (SC) encoding (~30x compression)
- IEEE 754 float32 encoding for bounds

**Models** (`models/voxel_models.py`):
- `VoxelNet3D`: Full 3D CNN (4 conv blocks, ~2-3M params, highest accuracy)
- `VoxelNet2DMultiView`: Projects to 6 orthogonal views (memory efficient, ~1-2M params)
- `VoxelNetHybrid`: Lightweight 3D conv + MLP (balanced, ~1-2M params)
- All use PyTorch Lightning with built-in training/validation/test loops

**DataLoader** (`loaders/voxel_dataloader.py`):
- `VoxelModelNet40Dataset`: Loads pre-processed `.voxel` files
- Supports both disk-based and on-the-fly voxelization
- Returns (voxel_grid, label) pairs as torch tensors
- Metadata stored in JSON files (`train_metadata.json`, `test_metadata.json`)

**Configuration System** (`configs/`):
- YAML-based with inheritance support (use `_base_: "base.yaml"`)
- Command-line overrides with dot notation: `training.optimizer.learning_rate=0.001`
- Saves both original and resolved configs to experiment log directory
- See `configs/README.md` for full documentation

**Callbacks** (`callbacks/`):
- `ResourceMonitoringCallback`: Tracks GPU/CPU/RAM usage, logs to TensorBoard under `resources/` namespace
- `EmbeddingVisualizationCallback`: In training scripts, logs final validation embeddings to TensorBoard Projector

### Training Scripts

**`train_with_config.py`** (recommended):
- YAML config-based training for reproducibility
- Automatic config saving to log directory
- Supports inheritance and command-line overrides
- Includes: ModelCheckpoint, EarlyStopping, LearningRateMonitor, ResourceMonitoring, Embedding callbacks

**`train.py`** (legacy):
- Command-line argument based
- Same model support, less flexible configuration

Both scripts use PyTorch Lightning Trainer with:
- Automatic logging to TensorBoard
- GPU/CPU support
- Model checkpointing (top-3 by val accuracy)
- Early stopping (configurable patience)
- Learning rate monitoring

### Embeddings System

**Current Behavior** (as of recent updates):
- Embeddings are logged **only at end of training** (max_epochs or early stop)
- Tagged automatically with experiment name (e.g., `voxelnet_3d_cnn_final`)
- Uses entire validation set by default (`num_samples: "all"`)
- Optional intermediate logging during training (disabled by default)

**Configuration**:
```yaml
logging:
  embeddings:
    enabled: true
    num_samples: "all"         # Or number like 500
    tag_name: null             # null = auto-use experiment.name
    log_intermediate: false    # Only log at end (recommended)
    log_every_n_epochs: 10     # Ignored if log_intermediate=false
```

View in TensorBoard → PROJECTOR tab → Select embedding by name

### Resource Monitoring

Tracks and logs to TensorBoard (`resources/` namespace):
- GPU: memory allocated/reserved/peak/utilization %
- CPU: overall and per-core usage
- RAM: process and system memory
- Throughput: batch time, samples/sec, epoch duration

Configured in `logging.resource_monitoring` section. Minimal overhead (<1%).

## File Organization Patterns

**Voxel Files** (`.voxel` format):
```
data/VoxelizedModelNet40/
├── {class_name}/
│   ├── train/
│   │   ├── {filename}_0001.voxel
│   │   └── ...
│   └── test/
│       └── ...
├── train_metadata.json  # Classes list, counts
└── test_metadata.json
```

**Logs** (TensorBoard):
```
logs/
└── {experiment_name}/
    └── {version}/
        ├── config.yaml           # Original config
        ├── config_resolved.yaml  # Full resolved config
        ├── events.out.tfevents   # TensorBoard logs
        └── checkpoints/          # Model checkpoints
```

**Config Inheritance**:
```yaml
# configs/my_experiment.yaml
_base_: "base.yaml"  # Inherit from base
experiment:
  name: "my_experiment"
training:
  max_epochs: 200  # Override only what changes
```

## Important Implementation Details

### Voxel Grid Resolution
- `slices=32` creates exactly `32³ = 32,768` voxels (32 voxels per axis)
- Models expect input shape `(batch, 32, 32, 32)` for slices=32
- Voxels fully tile the bounding box with no edge shaving
- Change `slices` in both preprocessing and training config

### Model Input Shapes
- 3D CNN: Expects `(B, 32, 32, 32)`, adds channel dim → `(B, 1, 32, 32, 32)`
- 2D Multi-View: Extracts 6 views, processes as `(B*6, 1, 32, 32)`
- Hybrid: Like 3D CNN but lighter conv blocks

### Memory Considerations
- 3D CNN: ~8GB GPU for batch_size=16, slices=32
- 2D Multi-View: ~4GB GPU for batch_size=32
- Hybrid: ~6GB GPU for batch_size=24
- Reduce batch_size or slices if OOM errors occur

### PyTorch Lightning Integration
- Models inherit from `pl.LightningModule`
- Implement: `forward()`, `training_step()`, `validation_step()`, `test_step()`, `configure_optimizers()`
- Metrics tracked via `torchmetrics.Accuracy`
- Logging via `self.log()` (appears in TensorBoard)
- Embeddings via `get_embeddings()` method (returns pre-classifier features)

### Configuration System Mechanics
- `ConfigLoader` in `configs/config_loader.py` handles inheritance and validation
- Dot notation for nested overrides: `data.dataloader.batch_size=16`
- Type inference: `true/false` → bool, decimals → float, integers → int
- Configs auto-saved to experiment log directory

### Data Loading Pipeline
1. `.voxel` file → pickle.load() → dict with 'grid_encoded', 'label', 'metadata'
2. `sc_decoder()` → decompress SC-encoded bitarray → binary occupancy grid
3. Convert to `torch.BoolTensor` → cast to `torch.float32`
4. Shape: `(32, 32, 32)` for slices=32
5. DataLoader batches → `(B, 32, 32, 32)`

### Embedding Visualization Workflow
1. At end of training, callback extracts embeddings from validation set
2. `model.get_embeddings(x)` returns features before final classifier
3. Logged to TensorBoard with tag: `{experiment_name}_final`
4. View in TensorBoard → PROJECTOR tab → Select embedding → Visualize with t-SNE/PCA/UMAP
5. Color by class label to see clustering quality

## Common Issues and Solutions

**Missing voxelized data**: Must run `utils/pointcloud_sampling.py` before training. Check `data/VoxelizedModelNet40/` exists and contains `.voxel` files.

**Out of memory**: Reduce `batch_size` in config or use 2D/Hybrid models. Check GPU memory with resource monitoring.

**Config override not working**: Use correct dot notation (`training.max_epochs=50` not `training/max_epochs/50`). Quotes not needed for most values.

**Embeddings not appearing**: Check `embeddings.enabled: true` in config. Embeddings log at END of training. Refresh TensorBoard browser. Look in PROJECTOR tab (not SCALARS).

**Slow voxelization**: Use `--method approx` instead of `distance`. Use `--device cuda` if available. Reduce `--num_points` from 2048.

**Import errors**: Ensure proper paths. Most scripts use `sys.path.append()` to add parent dir. Run from project root, not subdirectories.

## Data Format Specifications

**`.voxel` File Structure** (pickle):
```python
{
    'grid_encoded': bitarray,      # SC-encoded binary occupancy grid
    'label': int,                  # Class index (0-39)
    'bounds_binary': list[str],    # Min/max bounds as binary IEEE 754 strings
    'metadata': {
        'method': str,             # 'distance' or 'approx'
        'slices': int,             # Grid resolution
        'voxel_size': float,       # Size of each voxel
        'num_occupied': int,       # Count of occupied voxels
        'compression_ratio': float # Original bits / encoded bits
    }
}
```

**Metadata JSON**:
```json
{
    "classes": ["airplane", "bathtub", ...],
    "num_samples": 9843,
    "method": "distance",
    "slices": 32
}
```

## Performance Expectations

**Dataset Processing** (ModelNet40, 12,311 samples):
- Distance method: 30-60 minutes on CPU
- Approx method: 10-20 minutes on CPU
- GPU acceleration available with `--device cuda`

**Training** (100 epochs, GPU):
- 3D CNN: 3-4 hours, ~85-90% accuracy
- 2D Multi-View: 2-3 hours, ~80-85% accuracy
- Hybrid: 2-3 hours, ~82-87% accuracy

**Resource Usage** (typical):
- 3D CNN: 8GB GPU, 85% GPU utilization, 2-3M params
- 2D Multi-View: 4GB GPU, 75% GPU utilization, 1-2M params
- Hybrid: 6GB GPU, 80% GPU utilization, 1-2M params
