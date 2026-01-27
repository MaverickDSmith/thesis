# 3D Voxel Classification on ModelNet40

A pipeline for converting 3D meshes to compressed voxel representations and training CNN models for 3D object classification.

## Features

- **Voxelization Pipeline**: Meshes to compressed voxel grids via binary encoding and sparse coding (~30x compression)
- **3 CNN Architectures**: 3D CNN, 2D Multi-View, and Hybrid models built with PyTorch Lightning
- **Config-Based Training**: YAML configs with inheritance, overrides, and experiment tracking
- **TensorBoard Integration**: Metrics, resource monitoring, and embedding visualization
- **Compression Study**: Framework comparing 11 compression methods for 3D point cloud data

## Quick Start

```bash
# Setup
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# Voxelize dataset
python utils/pointcloud_sampling.py \
  --input_dir data/ModelNet40 \
  --output_dir data/VoxelizedModelNet40 \
  --num_points 2048 --slices 32 --method distance

# Train
python train_with_config.py --config configs/3d_cnn.yaml

# Monitor
tensorboard --logdir logs
```

## Model Comparison

| Model | Expected Accuracy | GPU Memory | Best For |
|-------|-------------------|------------|----------|
| 3D CNN | ~85-90% | ~8GB | Maximum accuracy |
| 2D Multi-View | ~80-85% | ~4GB | Memory efficiency |
| Hybrid | ~82-87% | ~6GB | Balanced |

## Documentation

- **[docs/USER_GUIDE.md](docs/USER_GUIDE.md)** -- Setup, training, configuration, monitoring, compression study
- **[docs/TECHNICAL_REFERENCE.md](docs/TECHNICAL_REFERENCE.md)** -- Architecture, data formats, APIs, performance
- **[configs/README.md](configs/README.md)** -- Configuration system reference

## License

MIT License
