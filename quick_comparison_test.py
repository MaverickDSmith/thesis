"""
Quick test script for compression comparison pipeline.

This script tests the full pipeline (compress + compare) on a small subset
of ModelNet40 to verify everything works before running on the full dataset.

Usage:
    python quick_comparison_test.py
    python quick_comparison_test.py --num_samples 5  # Test with 5 samples per class
    python quick_comparison_test.py --classes airplane chair  # Test specific classes
"""

import os
import sys
import json
import pickle
import argparse
import numpy as np
import tempfile
import shutil
from pathlib import Path

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.utils import normalize
from encoders.binary_encoder import binary_encoder_torch, sc_encoder, sc_decoder, binary_decoder
from encoders.compression_methods import (
    COMPRESSION_METHODS, METHOD_CATEGORIES,
    compress_point_cloud, decompress_to_points
)
from compare_methods import (
    compute_chamfer_distance, compute_hausdorff_distance,
    compute_fscore, compute_volumetric_iou, get_fscore_threshold,
    decompress_to_points as compare_decompress
)

import torch

# Try to import open3d for mesh loading
try:
    import open3d as o3d
    HAS_OPEN3D = True
except ImportError:
    HAS_OPEN3D = False
    print("Warning: open3d not available, using synthetic data only")


def sample_and_normalize_mesh(mesh_file, num_points):
    """Sample and normalize mesh to unit sphere."""
    if not HAS_OPEN3D:
        return None, None, None

    try:
        mesh = o3d.io.read_triangle_mesh(mesh_file)
        if mesh.triangles is None or len(mesh.triangles) == 0:
            return None, None, None

        sampled_pcd = mesh.sample_points_uniformly(number_of_points=num_points)
        points = np.asarray(sampled_pcd.points)
        points_normalized = normalize(points)
        min_bound = np.min(points_normalized, axis=0)
        max_bound = np.max(points_normalized, axis=0)

        return points_normalized, min_bound, max_bound
    except Exception as e:
        print(f"  Error loading mesh: {e}")
        return None, None, None


def create_synthetic_data(num_points=2048):
    """Create synthetic point cloud for testing when no real data available."""
    np.random.seed(42)

    # Create a simple shape (sphere + cube combination)
    # Sphere points
    n_sphere = num_points // 2
    theta = np.random.uniform(0, 2*np.pi, n_sphere)
    phi = np.random.uniform(0, np.pi, n_sphere)
    r = 0.3
    sphere_points = np.column_stack([
        r * np.sin(phi) * np.cos(theta),
        r * np.sin(phi) * np.sin(theta),
        r * np.cos(phi)
    ])

    # Cube points
    n_cube = num_points - n_sphere
    cube_points = np.random.uniform(-0.2, 0.2, (n_cube, 3))
    cube_points += np.array([0.3, 0, 0])  # Offset

    points = np.vstack([sphere_points, cube_points]).astype(np.float32)
    points = normalize(points)

    min_bound = np.min(points, axis=0)
    max_bound = np.max(points, axis=0)

    return points, min_bound, max_bound


def compress_with_binary_encoder(points, min_bound, max_bound, method, slices=32):
    """Compress using binary_encoder methods."""
    pcd_tensor = torch.from_numpy(points).float()
    min_bound_tensor = torch.from_numpy(min_bound).float()
    max_bound_tensor = torch.from_numpy(max_bound).float()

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


def decompress_binary_encoder(compressed_data):
    """Decompress binary encoder data to points."""
    encoded = compressed_data['encoded']
    slices = compressed_data['slices']

    decoded_bitarr, min_bound, max_bound = sc_decoder(encoded)
    size = max_bound - min_bound
    points = binary_decoder(decoded_bitarr, slices, size, min_bound)

    return points


def test_single_sample(points, min_bound, max_bound, sample_name="sample"):
    """Test all compression methods on a single sample."""
    print(f"\n{'='*70}")
    print(f"Testing: {sample_name}")
    print(f"{'='*70}")
    print(f"Points: {len(points)}, Bounds: [{min_bound.min():.3f}, {max_bound.max():.3f}]")

    results = {}
    slices = 32

    # Test binary_encoder methods
    for method in ['distance', 'approx']:
        method_name = f'binary_encoder_{method}'
        print(f"\n  {method_name}...", end=" ")

        try:
            compressed = compress_with_binary_encoder(
                points, min_bound, max_bound, method, slices=slices
            )

            # Get size
            size_bytes = len(pickle.dumps(compressed))

            # Decompress
            reconstructed = decompress_binary_encoder(compressed)

            # Compute metrics
            threshold = get_fscore_threshold(method_name, compressed, default_slices=slices)
            fscore_result = compute_fscore(points, reconstructed, threshold)
            cd = compute_chamfer_distance(points, reconstructed)
            iou = compute_volumetric_iou(points, reconstructed, resolution=32)

            results[method_name] = {
                'size_kb': size_bytes / 1024,
                'num_reconstructed': len(reconstructed),
                'f_score': fscore_result['f_score'],
                'precision': fscore_result['precision'],
                'recall': fscore_result['recall'],
                'chamfer': cd,
                'iou': iou,
                'threshold': threshold
            }

            print(f"OK (F={fscore_result['f_score']:.1%}, IoU={iou:.1%}, CD={cd:.4f})")

        except Exception as e:
            print(f"FAIL: {e}")
            results[method_name] = {'error': str(e)}

    # Test compression_methods
    method_configs = {
        'binary_octree_sc': {'max_depth': 5},
        'voxel_grid': {'resolution': 32},
        'rle_voxel': {'resolution': 32},
        'quantized_points': {'bits': 16},
        'octree_sc': {'max_depth': 5, 'bits_per_coord': 8},
        'adaptive_voxel_sc': {'base_resolution': 8, 'sub_resolution': 4, 'density_threshold': 5},
    }

    for method_name, config in method_configs.items():
        print(f"\n  {method_name}...", end=" ")

        try:
            compressed = compress_point_cloud(
                points, min_bound, max_bound, method_name, **config
            )

            # Get size
            size_bytes = len(pickle.dumps(compressed))

            # Decompress (use compare_methods version which handles all methods)
            reconstructed = compare_decompress(compressed)

            if reconstructed is None or len(reconstructed) == 0:
                print(f"SKIP (decompression not implemented)")
                results[method_name] = {'skip': 'decompression not implemented'}
                continue

            # Compute metrics
            threshold = get_fscore_threshold(method_name, compressed, default_slices=slices)
            fscore_result = compute_fscore(points, reconstructed, threshold)
            cd = compute_chamfer_distance(points, reconstructed)
            iou = compute_volumetric_iou(points, reconstructed, resolution=32)

            results[method_name] = {
                'size_kb': size_bytes / 1024,
                'num_reconstructed': len(reconstructed),
                'f_score': fscore_result['f_score'],
                'precision': fscore_result['precision'],
                'recall': fscore_result['recall'],
                'chamfer': cd,
                'iou': iou,
                'threshold': threshold
            }

            print(f"OK (F={fscore_result['f_score']:.1%}, IoU={iou:.1%}, CD={cd:.4f})")

        except Exception as e:
            print(f"FAIL: {e}")
            import traceback
            traceback.print_exc()
            results[method_name] = {'error': str(e)}

    return results


def print_summary(all_results):
    """Print summary table of all results."""
    print(f"\n{'='*100}")
    print("SUMMARY")
    print(f"{'='*100}\n")

    # Collect all methods that have results
    methods = set()
    for sample_results in all_results.values():
        methods.update(sample_results.keys())

    # Separate by category
    voxel_methods = [m for m in methods if METHOD_CATEGORIES.get(m, 'voxel') == 'voxel']
    point_methods = [m for m in methods if METHOD_CATEGORIES.get(m, 'voxel') == 'point']

    def print_category(method_list, title):
        print(f"\n{title}")
        print("-"*95)
        print(f"{'Method':<25} {'Size':>8} {'F-Score':>8} {'Prec':>8} {'Recall':>8} {'Chamfer':>10} {'IoU':>8}")
        print("-"*95)

        # Average across samples
        for method in sorted(method_list):
            sizes = []
            fscores = []
            precs = []
            recalls = []
            chamfers = []
            ious = []

            for sample_results in all_results.values():
                if method in sample_results:
                    r = sample_results[method]
                    if 'error' not in r and 'skip' not in r:
                        sizes.append(r['size_kb'])
                        fscores.append(r['f_score'])
                        precs.append(r['precision'])
                        recalls.append(r['recall'])
                        chamfers.append(r['chamfer'])
                        ious.append(r['iou'])

            if sizes:
                print(f"{method:<25} {np.mean(sizes):>7.2f}K {np.mean(fscores):>8.1%} "
                      f"{np.mean(precs):>8.1%} {np.mean(recalls):>8.1%} "
                      f"{np.mean(chamfers):>10.4f} {np.mean(ious):>8.1%}")
            else:
                print(f"{method:<25} {'N/A':>8} {'N/A':>8} {'N/A':>8} {'N/A':>8} {'N/A':>10} {'N/A':>8}")

        print("-"*95)

    print_category(voxel_methods, "VOXEL-BASED METHODS")
    print_category(point_methods, "POINT-PRESERVING METHODS")


def find_test_meshes(data_dir, classes=None, num_samples=3):
    """Find mesh files for testing."""
    meshes = []

    if not os.path.exists(data_dir):
        print(f"Data directory not found: {data_dir}")
        return meshes

    # Get available classes
    available_classes = [d for d in os.listdir(data_dir)
                        if os.path.isdir(os.path.join(data_dir, d))]

    if classes:
        # Use specified classes
        test_classes = [c for c in classes if c in available_classes]
    else:
        # Use first few classes
        test_classes = available_classes[:3]

    print(f"Testing classes: {test_classes}")

    for class_name in test_classes:
        # Check test split first, then train
        for split in ['test', 'train']:
            split_dir = os.path.join(data_dir, class_name, split)
            if not os.path.exists(split_dir):
                continue

            mesh_files = [f for f in os.listdir(split_dir)
                         if f.endswith(('.off', '.obj', '.ply'))]

            for mesh_file in mesh_files[:num_samples]:
                meshes.append({
                    'path': os.path.join(split_dir, mesh_file),
                    'class': class_name,
                    'name': mesh_file
                })

            if len([m for m in meshes if m['class'] == class_name]) >= num_samples:
                break

    return meshes


def main():
    parser = argparse.ArgumentParser(
        description='Quick test of compression comparison pipeline'
    )
    parser.add_argument('--data_dir', type=str, default='data/ModelNet40',
                        help='ModelNet40 data directory')
    parser.add_argument('--num_samples', type=int, default=2,
                        help='Number of samples per class to test')
    parser.add_argument('--classes', type=str, nargs='+', default=None,
                        help='Specific classes to test (default: first 3)')
    parser.add_argument('--num_points', type=int, default=2048,
                        help='Points to sample from each mesh')
    parser.add_argument('--synthetic', action='store_true',
                        help='Use synthetic data only (no mesh files needed)')

    args = parser.parse_args()

    print(f"\n{'='*70}")
    print("QUICK COMPRESSION COMPARISON TEST")
    print(f"{'='*70}")

    all_results = {}

    if args.synthetic or not HAS_OPEN3D:
        # Use synthetic data
        print("\nUsing synthetic data...")
        points, min_bound, max_bound = create_synthetic_data(args.num_points)
        results = test_single_sample(points, min_bound, max_bound, "synthetic_shape")
        all_results["synthetic_shape"] = results
    else:
        # Find and test real meshes
        meshes = find_test_meshes(args.data_dir, args.classes, args.num_samples)

        if not meshes:
            print("\nNo mesh files found, using synthetic data...")
            points, min_bound, max_bound = create_synthetic_data(args.num_points)
            results = test_single_sample(points, min_bound, max_bound, "synthetic_shape")
            all_results["synthetic_shape"] = results
        else:
            print(f"\nFound {len(meshes)} mesh files to test")

            for mesh_info in meshes:
                points, min_bound, max_bound = sample_and_normalize_mesh(
                    mesh_info['path'], args.num_points
                )

                if points is None:
                    print(f"\nSkipping {mesh_info['name']}: could not load")
                    continue

                sample_name = f"{mesh_info['class']}/{mesh_info['name']}"
                results = test_single_sample(points, min_bound, max_bound, sample_name)
                all_results[sample_name] = results

    # Print summary
    if all_results:
        print_summary(all_results)

    print(f"\n{'='*70}")
    print("TEST COMPLETE")
    print(f"{'='*70}")
    print("\nIf results look reasonable, you can run the full pipeline:")
    print("  1. python compress_dataset.py")
    print("  2. python compare_methods.py")
    print()


if __name__ == '__main__':
    main()
