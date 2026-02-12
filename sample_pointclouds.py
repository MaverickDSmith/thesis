"""
Pre-sample point clouds from ModelNet40 meshes.

This script creates a standardized set of sampled point clouds that can be used
consistently across compression and evaluation. This ensures fair comparison
because:
1. All compression methods use the SAME sampled points
2. Evaluation compares against the SAME sampled points (not a new random sample)
3. IoU calculations are deterministic and meaningful

Output structure:
data/sampled_pointclouds/
    {class_name}/
        train/
            {filename}.npy  # (N, 3) numpy array of normalized points
        test/
            {filename}.npy
    train_metadata.json
    test_metadata.json

Usage:
    python sample_pointclouds.py --input_dir data/ModelNet40 --output_dir data/sampled_pointclouds
"""

import os
import sys
import json
import argparse
import numpy as np
import open3d as o3d
from tqdm import tqdm
from pathlib import Path

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.utils import normalize


def sample_and_normalize_mesh(mesh_file, num_points, seed=None):
    """
    Sample and normalize mesh to unit sphere.

    Args:
        mesh_file: path to mesh file
        num_points: number of points to sample
        seed: random seed for reproducibility (if provided)

    Returns:
        points_normalized (np.ndarray): Normalized point cloud (N, 3)
        min_bound (np.ndarray): Minimum bounds after normalization
        max_bound (np.ndarray): Maximum bounds after normalization
    """
    try:
        mesh = o3d.io.read_triangle_mesh(mesh_file)

        if mesh.triangles is None or len(mesh.triangles) == 0:
            return None, None, None

        # Set seed if provided for reproducibility
        if seed is not None:
            np.random.seed(seed)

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
        print(f"Error sampling {mesh_file}: {e}")
        return None, None, None


def process_class_split(class_name, split, input_dir, output_dir, num_points, seed_base):
    """
    Process all meshes in a class/split combination.

    Args:
        class_name: name of class (e.g., 'airplane')
        split: 'train' or 'test'
        input_dir: root directory of ModelNet40
        output_dir: root directory for sampled output
        num_points: number of points to sample
        seed_base: base seed for reproducibility

    Returns:
        dict with statistics for this class/split
    """
    class_dir = os.path.join(input_dir, class_name, split)

    if not os.path.isdir(class_dir):
        return None

    mesh_files = [f for f in os.listdir(class_dir) if f.endswith(('.obj', '.off', '.ply'))]

    if len(mesh_files) == 0:
        return None

    # Create output directory
    output_class_dir = os.path.join(output_dir, class_name, split)
    os.makedirs(output_class_dir, exist_ok=True)

    stats = {
        'num_files': 0,
        'num_failed': 0,
        'total_points': 0
    }

    desc = f"{split}/{class_name[:15]}" if len(class_name) > 15 else f"{split}/{class_name}"

    with tqdm(total=len(mesh_files), desc=desc, unit="mesh", ncols=100,
              bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]') as pbar:

        for i, mesh_file in enumerate(mesh_files):
            mesh_path = os.path.join(class_dir, mesh_file)

            # Use deterministic seed based on filename for reproducibility
            seed = seed_base + hash(mesh_file) % (2**31)

            points, min_bound, max_bound = sample_and_normalize_mesh(
                mesh_path, num_points, seed=seed
            )

            if points is None:
                stats['num_failed'] += 1
                pbar.update(1)
                continue

            # Save as numpy file
            output_file = os.path.join(
                output_class_dir,
                mesh_file.replace('.obj', '.npy')
                        .replace('.off', '.npy')
                        .replace('.ply', '.npy')
            )

            # Save points and bounds together
            np.savez_compressed(
                output_file.replace('.npy', '.npz'),
                points=points.astype(np.float32),
                min_bound=min_bound.astype(np.float32),
                max_bound=max_bound.astype(np.float32)
            )

            stats['num_files'] += 1
            stats['total_points'] += len(points)

            pbar.update(1)

    return stats


def process_dataset(input_dir, output_dir, num_points=2048, seed=42):
    """
    Process entire ModelNet40 dataset to create sampled point clouds.

    Args:
        input_dir: root directory of ModelNet40
        output_dir: root directory for sampled output
        num_points: number of points to sample per mesh
        seed: random seed for reproducibility
    """
    # Get all classes
    classes = sorted([d for d in os.listdir(input_dir)
                     if os.path.isdir(os.path.join(input_dir, d))])

    print(f"\nFound {len(classes)} classes")
    print(f"Sampling {num_points} points per mesh")
    print(f"Random seed: {seed}\n")

    # Process each split
    for split in ['train', 'test']:
        print(f"\n{'='*70}")
        print(f"Processing {split.upper()} split")
        print(f"{'='*70}\n")

        split_stats = {
            'total_files': 0,
            'total_failed': 0,
            'total_points': 0,
            'classes': {}
        }

        for class_name in classes:
            class_stats = process_class_split(
                class_name, split, input_dir, output_dir,
                num_points, seed_base=seed
            )

            if class_stats is None:
                continue

            split_stats['classes'][class_name] = class_stats
            split_stats['total_files'] += class_stats['num_files']
            split_stats['total_failed'] += class_stats['num_failed']
            split_stats['total_points'] += class_stats['total_points']

        # Save metadata
        metadata = {
            'classes': classes,
            'num_samples': split_stats['total_files'],
            'num_failed': split_stats['total_failed'],
            'num_points': num_points,
            'seed': seed,
            'per_class': split_stats['classes']
        }

        metadata_file = os.path.join(output_dir, f'{split}_metadata.json')
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)

        print(f"\n{split.upper()} Split Summary:")
        print(f"  Total files: {split_stats['total_files']}")
        print(f"  Failed: {split_stats['total_failed']}")
        print(f"  Total points: {split_stats['total_points']:,}")
        print(f"  Metadata saved to: {metadata_file}")

    print(f"\n{'='*70}")
    print("Point cloud sampling complete!")
    print(f"Output directory: {output_dir}")
    print(f"{'='*70}\n")


def main():
    parser = argparse.ArgumentParser(
        description='Pre-sample point clouds from ModelNet40 meshes for consistent compression evaluation'
    )
    parser.add_argument('--input_dir', type=str,
                        default='data/ModelNet40',
                        help='Input directory (ModelNet40 root)')
    parser.add_argument('--output_dir', type=str,
                        default='data/sampled_pointclouds',
                        help='Output directory for sampled point clouds')
    parser.add_argument('--num_points', type=int, default=2048,
                        help='Number of points to sample per mesh')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')

    args = parser.parse_args()

    print(f"\n{'='*70}")
    print("ModelNet40 Point Cloud Sampling")
    print(f"{'='*70}")
    print(f"Input: {args.input_dir}")
    print(f"Output: {args.output_dir}")
    print(f"Points per mesh: {args.num_points}")
    print(f"Random seed: {args.seed}")
    print(f"{'='*70}\n")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Process dataset
    process_dataset(
        args.input_dir,
        args.output_dir,
        args.num_points,
        args.seed
    )


if __name__ == '__main__':
    main()
