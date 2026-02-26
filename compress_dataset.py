"""
Compress ModelNet40 dataset using all compression methods.

This script processes the ModelNet40 dataset and creates compressed versions
using all available compression methods, including the binary_encoder methods
('distance' and 'approx') and all methods from compression_methods.py.

IMPORTANT: For fair comparison, use pre-sampled point clouds instead of
sampling from raw meshes. This ensures:
1. All compression methods use the SAME sampled points
2. Evaluation compares against the SAME sampled points
3. IoU calculations are deterministic and meaningful

Workflow:
1. First run: python sample_pointclouds.py --output_dir data/sampled_pointclouds
2. Then run: python compress_dataset.py --sampled_dir data/sampled_pointclouds

If --sampled_dir is not provided, falls back to sampling from raw meshes
(legacy behavior, not recommended for fair comparison).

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
from encoders.compression_methods import COMPRESSION_METHODS, METHOD_CATEGORIES
from encoders.spacefilling_encoder import (
    spacefilling_encoder_torch,
    spacefilling_sc_encoder
)


def load_presampled_points(npz_file):
    """
    Load pre-sampled point cloud from .npz file.

    Args:
        npz_file: path to .npz file created by sample_pointclouds.py

    Returns:
        points (np.ndarray): Normalized point cloud
        min_bound (np.ndarray): Minimum bounds
        max_bound (np.ndarray): Maximum bounds
    """
    try:
        data = np.load(npz_file)
        points = data['points']
        min_bound = data['min_bound']
        max_bound = data['max_bound']
        return points, min_bound, max_bound
    except Exception as e:
        return None, None, None


def sample_and_normalize_mesh(mesh_file, num_points):
    """
    Sample and normalize mesh to unit sphere (legacy fallback).

    NOTE: For fair comparison, prefer using load_presampled_points() with
    pre-sampled point clouds from sample_pointclouds.py.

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


def compress_with_spacefilling_encoder(
    points, min_bound, max_bound, method, curve_type, slices=32, device='cpu'
):
    """
    Compress using space-filling curve encoder (Morton or Hilbert).

    Space-filling curves preserve spatial locality in the 1D representation,
    which can improve compression ratios and is beneficial for sequence models.

    Args:
        points: (N, 3) numpy array of normalized points
        min_bound: minimum bounds
        max_bound: maximum bounds
        method: 'distance' or 'approx' (voxelization method)
        curve_type: 'morton' or 'hilbert'
        slices: voxel grid resolution
        device: 'cpu' or 'cuda'

    Returns:
        dict with compressed data and metadata
    """
    pcd_tensor = torch.from_numpy(points).float().to(device)
    min_bound_tensor = torch.from_numpy(min_bound).float().to(device)
    max_bound_tensor = torch.from_numpy(max_bound).float().to(device)

    grid, num_ones, min_bound_binary, max_bound_binary = spacefilling_encoder_torch(
        pcd=pcd_tensor,
        slices=slices,
        min_bound=min_bound_tensor,
        max_bound=max_bound_tensor,
        voxel_size=1.0,
        occupancy_threshold=1,
        method=method,
        curve_type=curve_type,
        return_tensor=False
    )

    encoded = spacefilling_sc_encoder(grid, min_bound_binary, max_bound_binary, curve_type)

    return {
        'encoded': encoded,
        'num_ones': num_ones,
        'num_points': len(points),
        'slices': slices,
        'curve_type': curve_type,
        'method': f'spacefilling_{curve_type}_{method}'
    }


def compress_points_all_methods(
    points, min_bound, max_bound, methods_config, device='cpu'
):
    """
    Compress a point cloud using all specified methods.

    Args:
        points: (N, 3) numpy array of normalized points
        min_bound: minimum bounds
        max_bound: maximum bounds
        methods_config: dict mapping method names to parameters
        device: 'cpu' or 'cuda'

    Returns:
        dict mapping method names to compressed data and timing info
    """
    results = {}

    for method_name, config in methods_config.items():
        try:
            start_time = time.perf_counter()

            if method_name.startswith('binary_encoder_'):
                # Use binary_encoder methods
                encoder_method = method_name.replace('binary_encoder_', '')
                compressed = compress_with_binary_encoder(
                    points, min_bound, max_bound,
                    method=encoder_method,
                    slices=config.get('slices', 32),
                    device=device
                )
            elif method_name.startswith('spacefilling_'):
                # Use space-filling curve encoder (morton or hilbert)
                # Format: spacefilling_{curve_type}_{method}
                parts = method_name.split('_')
                curve_type = parts[1]  # 'morton' or 'hilbert'
                encoder_method = parts[2]  # 'distance' or 'approx'
                compressed = compress_with_spacefilling_encoder(
                    points, min_bound, max_bound,
                    method=encoder_method,
                    curve_type=curve_type,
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

            elapsed_time = time.perf_counter() - start_time

            results[method_name] = {
                'data': compressed,
                'time': elapsed_time
            }

        except Exception as e:
            results[method_name] = {
                'error': str(e),
                'time': 0
            }

    return results


def process_class_split(
    class_name, split, input_dir, output_base_dir,
    methods_config, num_points, device, log_data, sampled_dir=None
):
    """
    Process all meshes in a class/split combination for all methods.

    Args:
        class_name: name of class (e.g., 'airplane')
        split: 'train' or 'test'
        input_dir: root directory of ModelNet40 (for mesh files) or sampled_pointclouds
        output_base_dir: root directory for compressed output
        methods_config: dict of method configurations
        num_points: number of points to sample (only used if sampled_dir is None)
        device: 'cpu' or 'cuda'
        log_data: dict to accumulate logging info
        sampled_dir: directory containing pre-sampled point clouds (preferred)

    Returns:
        dict with per-method statistics for this class/split
    """
    # Determine if using pre-sampled points or sampling from meshes
    use_presampled = sampled_dir is not None

    if use_presampled:
        class_dir = os.path.join(sampled_dir, class_name, split)
        if not os.path.isdir(class_dir):
            return None
        input_files = [f for f in os.listdir(class_dir) if f.endswith('.npz')]
        file_ext = '.npz'
    else:
        class_dir = os.path.join(input_dir, class_name, split)
        if not os.path.isdir(class_dir):
            return None
        input_files = [f for f in os.listdir(class_dir) if f.endswith(('.obj', '.off', '.ply'))]
        file_ext = None  # Will use original extension

    if len(input_files) == 0:
        return None

    # Initialize per-method statistics
    stats = {method: {
        'total_time': 0,
        'total_size': 0,
        'num_files': 0,
        'errors': 0
    } for method in methods_config.keys()}

    # Process each file
    desc = f"{split}/{class_name[:15]}" if len(class_name) > 15 else f"{split}/{class_name}"

    with tqdm(total=len(input_files), desc=desc, unit="mesh", ncols=100,
              bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]') as pbar:

        for input_file in input_files:
            input_path = os.path.join(class_dir, input_file)
            display_name = input_file if len(input_file) <= 20 else input_file[:17] + "..."
            pbar.set_description(f"{split}/{class_name[:12]:<12} {display_name:<20}")

            # Load points
            if use_presampled:
                points, min_bound, max_bound = load_presampled_points(input_path)
                # Convert filename from .npz to .pkl for output
                base_name = input_file.replace('.npz', '')
            else:
                points, min_bound, max_bound = sample_and_normalize_mesh(input_path, num_points)
                # Get base name without mesh extension
                base_name = input_file.replace('.obj', '').replace('.off', '').replace('.ply', '')

            if points is None:
                pbar.update(1)
                continue

            # Compress with all methods
            results = compress_points_all_methods(
                points, min_bound, max_bound, methods_config, device
            )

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

                # Save compressed data
                output_file = os.path.join(output_dir, base_name + '.pkl')

                with open(output_file, 'wb') as f:
                    pickle.dump(result['data'], f)

                # Update statistics
                file_size = os.path.getsize(output_file)
                stats[method_name]['total_time'] += result['time']
                stats[method_name]['total_size'] += file_size
                stats[method_name]['num_files'] += 1

            pbar.update(1)

    return stats


def process_dataset(
    input_dir, output_base_dir, methods_config,
    num_points=2048, device='cpu', sampled_dir=None, classes_filter=None
):
    """
    Process entire ModelNet40 dataset with all compression methods.

    Args:
        input_dir: root directory of ModelNet40 (used for class discovery)
        output_base_dir: root directory for compressed output
        methods_config: dict of method configurations
        num_points: number of points to sample (only if sampled_dir is None)
        device: 'cpu' or 'cuda'
        sampled_dir: directory containing pre-sampled point clouds (preferred)
        classes_filter: list of class names to process (None = all)
    """
    # Initialize logging data
    log_data = {
        'config': {
            'num_points': num_points,
            'device': device,
            'methods': methods_config,
            'sampled_dir': sampled_dir
        },
        'results': {}
    }

    # Determine source directory for class discovery
    source_dir = sampled_dir if sampled_dir else input_dir

    # Get all classes
    classes = sorted([d for d in os.listdir(source_dir)
                     if os.path.isdir(os.path.join(source_dir, d))])

    # Filter classes if specified
    if classes_filter is not None:
        available = set(classes)
        missing = [c for c in classes_filter if c not in available]
        if missing:
            print(f"WARNING: Classes not found: {missing}")
        classes = sorted([c for c in classes if c in set(classes_filter)])

    print(f"\nFound {len(classes)} classes")
    print(f"Methods: {list(methods_config.keys())}")
    if sampled_dir:
        print(f"Using pre-sampled point clouds from: {sampled_dir}")
    else:
        print(f"Sampling {num_points} points per mesh (legacy mode)")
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
                methods_config, num_points, device, log_data,
                sampled_dir=sampled_dir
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
            os.makedirs(method_dir, exist_ok=True)  # Ensure method directory exists
            metadata = {
                'classes': classes,
                'num_samples': split_log['summary'][method_name]['total_files'],
                'method': method_name,
                'category': METHOD_CATEGORIES.get(method_name, 'unknown'),
                'num_points': num_points,
                'config': methods_config[method_name]
            }

            metadata_file = os.path.join(method_dir, f'{split}_metadata.json')
            with open(metadata_file, 'w') as f:
                json.dump(metadata, f, indent=2)

        # Print summary for this split
        print(f"\n{split.upper()} Split Summary:")
        print("-" * 80)
        print(f"{'Method':<25} {'Category':<8} {'Files':>6} {'Time':>8} {'Per File':>9} {'Size':>10}")
        print("-" * 80)
        for method, summary in split_log['summary'].items():
            avg_time = summary['total_time'] / max(summary['total_files'], 1)
            avg_size = summary['total_size'] / max(summary['total_files'], 1)
            category = METHOD_CATEGORIES.get(method, '?')
            print(f"{method:<25} {category:<8} {summary['total_files']:>6} "
                  f"{summary['total_time']:>7.1f}s {avg_time:>8.3f}s "
                  f"{avg_size/1024:>9.2f} KB")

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
        description='Compress ModelNet40 with all compression methods',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Recommended: Use pre-sampled point clouds for fair comparison
    python sample_pointclouds.py --output_dir data/sampled_pointclouds
    python compress_dataset.py --sampled_dir data/sampled_pointclouds

    # Legacy: Sample from meshes (not recommended for fair comparison)
    python compress_dataset.py --input_dir data/ModelNet40
        """
    )
    parser.add_argument('--input_dir', type=str,
                        default='data/ModelNet40',
                        help='Input directory (ModelNet40 root, used for legacy mode)')
    parser.add_argument('--sampled_dir', type=str,
                        default=None,
                        help='Directory with pre-sampled point clouds (recommended for fair comparison)')
    parser.add_argument('--output_dir', type=str,
                        default='data/compressed_modelnet40',
                        help='Output directory for compressed data')
    parser.add_argument('--num_points', type=int, default=2048,
                        help='Number of points to sample per mesh (only used in legacy mode)')
    parser.add_argument('--device', type=str, default='cpu',
                        choices=['cpu', 'cuda'],
                        help='Device for computation')
    parser.add_argument('--methods', type=str, nargs='+',
                        default='all',
                        help='Methods to use (default: all)')
    parser.add_argument('--classes', type=str, nargs='+',
                        default='all',
                        help='Classes to process (default: all). E.g. --classes airplane chair table')
    parser.add_argument('--slices', type=int, default=32,
                        help='Voxel resolution for ALL methods (voxels per axis). '
                             'Must be a power of 2 for octree methods.')

    args = parser.parse_args()

    # Derive consistent parameters from --slices
    slices = args.slices

    # Octree depth: 2^depth = slices (e.g., slices=32 → depth=5)
    import math
    octree_depth = int(math.log2(slices))
    if 2 ** octree_depth != slices:
        print(f"WARNING: --slices={slices} is not a power of 2. "
              f"Octree methods will use depth={octree_depth} "
              f"(effective resolution={2**octree_depth}).")

    # Adaptive voxel: find base_resolution * sub_resolution = slices
    # Prefer base_resolution=8 when possible for good locality
    if slices >= 8 and slices % 8 == 0:
        adaptive_base = 8
        adaptive_sub = slices // 8
    elif slices >= 4 and slices % 4 == 0:
        adaptive_base = 4
        adaptive_sub = slices // 4
    else:
        adaptive_base = slices
        adaptive_sub = 1

    # Configure methods — all voxel methods use the same effective resolution
    methods_config = {
        # Binary encoder methods (existing - row-major ordering)
        'binary_encoder_distance': {'slices': slices},
        'binary_encoder_approx': {'slices': slices},

        # Space-filling curve methods (Morton - Z-order curve)
        'spacefilling_morton_approx': {'slices': slices},
        'spacefilling_morton_distance': {'slices': slices},

        # Space-filling curve methods (Hilbert curve)
        'spacefilling_hilbert_approx': {'slices': slices},
        'spacefilling_hilbert_distance': {'slices': slices},

        # Octree methods — depth derived from slices (2^depth = slices)
        'octree_sc': {'max_depth': octree_depth, 'bits_per_coord': 8},
        'binary_octree_sc': {'max_depth': octree_depth},

        # Dense voxel methods — resolution = slices directly
        'voxel_grid': {'resolution': slices},
        'rle_voxel': {'resolution': slices},

        # Point-preserving methods (resolution-independent)
        'quantized_points': {'bits': 16},
        'morton_points': {'bits_per_coord': 10},
        'hilbert_points': {'bits_per_coord': 10},

        # Adaptive voxel — base * sub = slices for equivalent max resolution
        'adaptive_voxel_sc': {
            'base_resolution': adaptive_base,
            'sub_resolution': adaptive_sub,
            'density_threshold': 5,
        },
    }

    # Filter methods if specified
    if args.methods != 'all':
        methods_config = {k: v for k, v in methods_config.items()
                         if k in args.methods}

    print(f"\n{'='*70}")
    print("ModelNet40 Compression Pipeline")
    print(f"{'='*70}")
    if args.sampled_dir:
        print(f"Pre-sampled points: {args.sampled_dir}")
    else:
        print(f"Input meshes: {args.input_dir}")
        print("WARNING: Using legacy mode (sampling from meshes).")
        print("         For fair comparison, use --sampled_dir with pre-sampled points.")
    print(f"Output: {args.output_dir}")
    print(f"Resolution: {slices} voxels/axis "
          f"(octree depth={octree_depth}, "
          f"adaptive={adaptive_base}x{adaptive_sub})")
    print(f"Methods: {len(methods_config)}")
    classes_filter = None if args.classes == 'all' else args.classes
    if classes_filter:
        print(f"Classes: {classes_filter}")
    print(f"{'='*70}\n")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Process dataset
    process_dataset(
        args.input_dir,
        args.output_dir,
        methods_config,
        args.num_points,
        args.device,
        sampled_dir=args.sampled_dir,
        classes_filter=classes_filter
    )


if __name__ == '__main__':
    main()
