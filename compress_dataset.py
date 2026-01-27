"""
Compress ModelNet40 dataset using all compression methods.

This script processes the raw ModelNet40 dataset and creates compressed versions
using all available compression methods, including the binary_encoder methods
('distance' and 'approx') and all methods from compression_methods.py.

Output structure:
data/compressed_modelnet40/
    {method_name}/
        {class_name}/
            train/
                {filename}.pkl
            test/
                {filename}.pkl
        train_metadata.json
        test_metadata.json
        compression_log.json
"""

import os
import sys
import time
import json
import pickle
import argparse
import numpy as np
import open3d as o3d
import torch
from tqdm import tqdm
from pathlib import Path

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.utils import normalize
from encoders.binary_encoder import binary_encoder_torch, sc_encoder
from encoders.compression_methods import COMPRESSION_METHODS


def sample_and_normalize_mesh(mesh_file, num_points):
    """
    Sample and normalize mesh to unit sphere.

    Returns:
        points_normalized (np.ndarray): Normalized point cloud
        min_bound (np.ndarray): Minimum bounds after normalization
        max_bound (np.ndarray): Maximum bounds after normalization
    """
    try:
        mesh = o3d.io.read_triangle_mesh(mesh_file)

        if mesh.triangles is None or len(mesh.triangles) == 0:
            return None, None, None

        sampled_pcd = mesh.sample_points_uniformly(number_of_points=num_points)
        points = np.asarray(sampled_pcd.points)

        points_normalized = normalize(points)
        min_bound = np.min(points_normalized, axis=0)
        max_bound = np.max(points_normalized, axis=0)

        voxel_size = (max_bound - min_bound)
        if voxel_size[0] == 0 or voxel_size[1] == 0 or voxel_size[2] == 0:
            return None, None, None

        return points_normalized, min_bound, max_bound

    except Exception as e:
        return None, None, None


def compress_with_binary_encoder(
    points, min_bound, max_bound, method, slices=32, device='cpu'
):
    """
    Compress using binary_encoder methods ('distance' or 'approx').

    Returns:
        dict with compressed data and metadata
    """
    pcd_tensor = torch.from_numpy(points).float().to(device)
    min_bound_tensor = torch.from_numpy(min_bound).float().to(device)
    max_bound_tensor = torch.from_numpy(max_bound).float().to(device)

    grid, num_ones, min_bound_binary, max_bound_binary = binary_encoder_torch(
        pcd=pcd_tensor,
        slices=slices,
        min_bound=min_bound_tensor,
        max_bound=max_bound_tensor,
        voxel_size=1.0,
        occupancy_threshold=1,
        method=method,
        return_tensor=False
    )

    encoded = sc_encoder(grid, min_bound_binary, max_bound_binary)

    return {
        'encoded': encoded,
        'num_ones': num_ones,
        'num_points': len(points),
        'slices': slices,
        'method': f'binary_encoder_{method}'
    }


def compress_mesh_all_methods(
    mesh_file, num_points, methods_config, device='cpu'
):
    """
    Compress a single mesh using all specified methods.

    Args:
        mesh_file: path to mesh file
        num_points: number of points to sample
        methods_config: dict mapping method names to parameters
        device: 'cpu' or 'cuda'

    Returns:
        tuple: (results_dict, sampled_points) where results_dict maps method
        names to compressed data and timing info, and sampled_points is the
        normalized point cloud used as input (for reproducible accuracy evaluation).
        Returns (None, None) if sampling fails.
    """
    # Sample and normalize
    points, min_bound, max_bound = sample_and_normalize_mesh(mesh_file, num_points)

    if points is None:
        return None, None

    results = {}

    for method_name, config in methods_config.items():
        try:
            start_time = time.time()

            if method_name.startswith('binary_encoder_'):
                # Use binary_encoder methods
                encoder_method = method_name.replace('binary_encoder_', '')
                compressed = compress_with_binary_encoder(
                    points, min_bound, max_bound,
                    method=encoder_method,
                    slices=config.get('slices', 32),
                    device=device
                )
            else:
                # Use compression_methods
                from encoders.compression_methods import compress_point_cloud
                compressed = compress_point_cloud(
                    points, min_bound, max_bound,
                    method=method_name,
                    **config
                )

            elapsed_time = time.time() - start_time

            results[method_name] = {
                'data': compressed,
                'time': elapsed_time
            }

        except Exception as e:
            results[method_name] = {
                'error': str(e),
                'time': 0
            }

    return results, points


def process_class_split(
    class_name, split, input_dir, output_base_dir,
    methods_config, num_points, device, log_data
):
    """
    Process all meshes in a class/split combination for all methods.

    Args:
        class_name: name of class (e.g., 'airplane')
        split: 'train' or 'test'
        input_dir: root directory of ModelNet40
        output_base_dir: root directory for compressed output
        methods_config: dict of method configurations
        num_points: number of points to sample
        device: 'cpu' or 'cuda'
        log_data: dict to accumulate logging info

    Returns:
        dict with per-method statistics for this class/split
    """
    class_dir = os.path.join(input_dir, class_name, split)

    if not os.path.isdir(class_dir):
        return None

    mesh_files = [f for f in os.listdir(class_dir) if f.endswith(('.obj', '.off', '.ply'))]

    if len(mesh_files) == 0:
        return None

    # Initialize per-method statistics
    stats = {method: {
        'total_time': 0,
        'total_size': 0,
        'num_files': 0,
        'errors': 0
    } for method in methods_config.keys()}

    # Process each mesh
    desc = f"{split}/{class_name[:15]}" if len(class_name) > 15 else f"{split}/{class_name}"

    with tqdm(total=len(mesh_files), desc=desc, unit="mesh", ncols=100,
              bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]') as pbar:

        for mesh_file in mesh_files:
            mesh_path = os.path.join(class_dir, mesh_file)
            display_name = mesh_file if len(mesh_file) <= 20 else mesh_file[:17] + "..."
            pbar.set_description(f"{split}/{class_name[:12]:<12} {display_name:<20}")

            # Compress with all methods
            results, sampled_points = compress_mesh_all_methods(
                mesh_path, num_points, methods_config, device
            )

            if results is None:
                pbar.update(1)
                continue

            # Save results for each method
            for method_name, result in results.items():
                if 'error' in result:
                    stats[method_name]['errors'] += 1
                    continue

                # Create output directory
                output_dir = os.path.join(
                    output_base_dir, method_name, class_name, split
                )
                os.makedirs(output_dir, exist_ok=True)

                # Save compressed data with original sampled points for
                # reproducible accuracy evaluation
                output_file = os.path.join(
                    output_dir,
                    mesh_file.replace('.obj', '.pkl')
                            .replace('.off', '.pkl')
                            .replace('.ply', '.pkl')
                )

                save_data = {
                    'compressed': result['data'],
                    'original_points': sampled_points,
                }

                with open(output_file, 'wb') as f:
                    pickle.dump(save_data, f)

                # Update statistics
                file_size = os.path.getsize(output_file)
                stats[method_name]['total_time'] += result['time']
                stats[method_name]['total_size'] += file_size
                stats[method_name]['num_files'] += 1

            pbar.update(1)

    return stats


def process_dataset(
    input_dir, output_base_dir, methods_config,
    num_points=2048, device='cpu'
):
    """
    Process entire ModelNet40 dataset with all compression methods.

    Args:
        input_dir: root directory of ModelNet40
        output_base_dir: root directory for compressed output
        methods_config: dict of method configurations
        num_points: number of points to sample
        device: 'cpu' or 'cuda'
    """
    # Initialize logging data
    log_data = {
        'config': {
            'num_points': num_points,
            'device': device,
            'methods': methods_config
        },
        'results': {}
    }

    # Get all classes
    classes = sorted([d for d in os.listdir(input_dir)
                     if os.path.isdir(os.path.join(input_dir, d))])

    print(f"\nFound {len(classes)} classes")
    print(f"Methods: {list(methods_config.keys())}")
    print(f"Sampling {num_points} points per mesh")
    print(f"Device: {device}\n")

    # Process each split
    for split in ['train', 'test']:
        print(f"\n{'='*70}")
        print(f"Processing {split.upper()} split")
        print(f"{'='*70}\n")

        split_log = {
            'classes': {},
            'summary': {method: {
                'total_time': 0,
                'total_size': 0,
                'total_files': 0,
                'total_errors': 0
            } for method in methods_config.keys()}
        }

        for class_name in classes:
            class_stats = process_class_split(
                class_name, split, input_dir, output_base_dir,
                methods_config, num_points, device, log_data
            )

            if class_stats is None:
                continue

            split_log['classes'][class_name] = class_stats

            # Update summary
            for method, stats in class_stats.items():
                split_log['summary'][method]['total_time'] += stats['total_time']
                split_log['summary'][method]['total_size'] += stats['total_size']
                split_log['summary'][method]['total_files'] += stats['num_files']
                split_log['summary'][method]['total_errors'] += stats['errors']

        log_data['results'][split] = split_log

        # Save metadata for each method
        for method_name in methods_config.keys():
            method_dir = os.path.join(output_base_dir, method_name)
            metadata = {
                'classes': classes,
                'num_samples': split_log['summary'][method_name]['total_files'],
                'method': method_name,
                'num_points': num_points,
                'config': methods_config[method_name]
            }

            metadata_file = os.path.join(method_dir, f'{split}_metadata.json')
            with open(metadata_file, 'w') as f:
                json.dump(metadata, f, indent=2)

        # Print summary for this split
        print(f"\n{split.upper()} Split Summary:")
        print("-" * 70)
        for method, summary in split_log['summary'].items():
            avg_time = summary['total_time'] / max(summary['total_files'], 1)
            avg_size = summary['total_size'] / max(summary['total_files'], 1)
            print(f"{method:25s}: {summary['total_files']:5d} files, "
                  f"{summary['total_time']:7.1f}s total, {avg_time:6.3f}s/file, "
                  f"{avg_size/1024:7.2f} KB/file")

    # Save comprehensive log
    log_file = os.path.join(output_base_dir, 'compression_log.json')
    with open(log_file, 'w') as f:
        json.dump(log_data, f, indent=2)

    print(f"\n{'='*70}")
    print(f"Compression complete!")
    print(f"Log saved to: {log_file}")
    print(f"{'='*70}\n")


def main():
    parser = argparse.ArgumentParser(
        description='Compress ModelNet40 with all compression methods'
    )
    parser.add_argument('--input_dir', type=str,
                        default='data/ModelNet40',
                        help='Input directory (ModelNet40 root)')
    parser.add_argument('--output_dir', type=str,
                        default='data/compressed_modelnet40',
                        help='Output directory for compressed data')
    parser.add_argument('--num_points', type=int, default=2048,
                        help='Number of points to sample per mesh')
    parser.add_argument('--device', type=str, default='cpu',
                        choices=['cpu', 'cuda'],
                        help='Device for computation')
    parser.add_argument('--methods', type=str, nargs='+',
                        default='all',
                        help='Methods to use (default: all)')
    parser.add_argument('--slices', type=int, default=32,
                        help='Voxel resolution for binary_encoder methods')
    parser.add_argument('--octree_depth', type=int, default=8,
                        help='Maximum depth for octree methods')
    parser.add_argument('--voxel_resolution', type=int, default=32,
                        help='Resolution for voxel-based methods')

    args = parser.parse_args()

    # Configure methods - split into compression methods and spatial data structures
    # COMPRESSION_METHODS: actual compression algorithms that reduce data size
    COMPRESSION_METHODS = {
        'binary_encoder_distance': {'slices': args.slices},
        'binary_encoder_approx': {'slices': args.slices},
        'binary_octree_sc': {'max_depth': args.octree_depth},
        'voxel_grid': {'resolution': args.voxel_resolution},
        'voxel_grid_sc': {'resolution': args.voxel_resolution},
        'rle_voxel': {'resolution': args.voxel_resolution},
        'quantized_points': {'bits': 16},
        'adaptive_voxel': {'base_resolution': 16, 'density_threshold': 10},
    }

    # SPATIAL_INDEX_METHODS: spatial data structures (not compression - often larger than raw)
    SPATIAL_INDEX_METHODS = {
        'octree': {'max_depth': args.octree_depth},
        'binary_octree': {'max_depth': args.octree_depth},
        'kdtree': {},
        'bsp_tree': {'max_depth': 10},
    }

    # Combine all methods for processing
    methods_config = {}
    methods_config.update(COMPRESSION_METHODS)
    methods_config.update(SPATIAL_INDEX_METHODS)

    # Filter methods if specified
    if args.methods != 'all':
        methods_config = {k: v for k, v in methods_config.items()
                         if k in args.methods}

    print(f"\n{'='*70}")
    print("ModelNet40 Compression Pipeline")
    print(f"{'='*70}")
    print(f"Input: {args.input_dir}")
    print(f"Output: {args.output_dir}")
    print(f"Methods: {len(methods_config)}")
    print(f"{'='*70}\n")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Process dataset
    process_dataset(
        args.input_dir,
        args.output_dir,
        methods_config,
        args.num_points,
        args.device
    )


if __name__ == '__main__':
    main()
