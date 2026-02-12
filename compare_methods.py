"""
Compare compression methods for ModelNet40 dataset.

This script analyzes compressed data from compress_dataset.py and computes:
- Speed metrics (per-class and total)
- File size metrics (per-class, per-file, total)
- Accuracy metrics (Modified Hausdorff Distance, Chamfer Distance)
- Compression ratios

Outputs:
- comparison_results.json: Detailed metrics
- comparison_summary.txt: Human-readable summary
- figures/: Visualization plots
"""

import os
import sys
import json
import pickle
import argparse
import numpy as np
from pathlib import Path
from collections import defaultdict
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Method classification: compression methods vs spatial data structures
COMPRESSION_METHOD_NAMES = {
    'binary_encoder_distance', 'binary_encoder_approx', 'binary_octree_sc',
    'voxel_grid', 'voxel_grid_sc', 'rle_voxel', 'quantized_points', 'adaptive_voxel',
}
SPATIAL_INDEX_METHOD_NAMES = {
    'octree', 'binary_octree', 'kdtree', 'bsp_tree',
}


def compute_chamfer_distance(points1, points2):
    """
    Compute Chamfer Distance between two point clouds.

    CD = mean(min_dist(p1->p2)) + mean(min_dist(p2->p1))
    """
    # Forward: points1 to points2
    dists_1_to_2 = np.zeros(len(points1))
    for i, p1 in enumerate(points1):
        dists = np.linalg.norm(points2 - p1, axis=1)
        dists_1_to_2[i] = np.min(dists)

    # Backward: points2 to points1
    dists_2_to_1 = np.zeros(len(points2))
    for i, p2 in enumerate(points2):
        dists = np.linalg.norm(points1 - p2, axis=1)
        dists_2_to_1[i] = np.min(dists)

    cd = np.mean(dists_1_to_2) + np.mean(dists_2_to_1)
    return cd


def compute_hausdorff_distance(points1, points2):
    """
    Compute Modified Hausdorff Distance between two point clouds.

    MHD = max(mean(min_dist(p1->p2)), mean(min_dist(p2->p1)))
    """
    # Forward: points1 to points2
    dists_1_to_2 = np.zeros(len(points1))
    for i, p1 in enumerate(points1):
        dists = np.linalg.norm(points2 - p1, axis=1)
        dists_1_to_2[i] = np.min(dists)

    # Backward: points2 to points1
    dists_2_to_1 = np.zeros(len(points2))
    for i, p2 in enumerate(points2):
        dists = np.linalg.norm(points1 - p2, axis=1)
        dists_2_to_1[i] = np.min(dists)

    mhd = max(np.mean(dists_1_to_2), np.mean(dists_2_to_1))
    return mhd


def decompress_to_points(compressed_data):
    """
    Decompress various formats back to point cloud for comparison.

    Returns:
        np.ndarray (N, 3) of points, or None if not implemented
    """
    method = compressed_data.get('method', '')

    try:
        if 'binary_encoder' in method:
            # Decompress binary encoder format
            from encoders.binary_encoder import sc_decoder

            encoded = compressed_data['encoded']
            slices = compressed_data['slices']

            decoded_bitarr, min_bound, max_bound = sc_decoder(encoded)
            size = max_bound - min_bound

            # Convert bitarray to numpy 3D grid and extract occupied voxel centers
            grid_np = np.array(decoded_bitarr.tolist(), dtype=bool)
            grid_3d = grid_np.reshape(slices + 1, slices + 1, slices + 1)

            voxel_size = size / slices
            occupied_indices = np.argwhere(grid_3d)
            if len(occupied_indices) == 0:
                return None
            points = min_bound + (occupied_indices + 0.5) * voxel_size

            return points

        elif method == 'binary_octree_sc':
            # Decompress binary octree with SC encoding
            from bitarray.util import sc_decode
            from encoders.compression_methods import decode_bounds

            encoded = compressed_data['encoded']
            decoded_bits = sc_decode(encoded)

            # Extract bounds (6 x 32-bit floats = 192 bits)
            idx = 0
            min_bound_vals = []
            max_bound_vals = []
            for i in range(3):
                bits_str = decoded_bits[idx:idx + 32].to01()
                from encoders.binary_encoder import binary32_to_float
                min_bound_vals.append(binary32_to_float(bits_str))
                idx += 32
            for i in range(3):
                bits_str = decoded_bits[idx:idx + 32].to01()
                max_bound_vals.append(binary32_to_float(bits_str))
                idx += 32

            min_bound = np.array(min_bound_vals)
            max_bound = np.array(max_bound_vals)

            # Reconstruct occupancy from binary octree bitstream
            octree_bits = decoded_bits[idx:]
            max_depth = compressed_data.get('max_depth', 8)
            size = np.max(max_bound - min_bound)
            center = (min_bound + max_bound) / 2

            # Recursively decode octree bitstream to collect occupied leaf centers
            def decode_octree_node(bits, pos, center, node_size, depth):
                """Decode a node from the bitstream, returning (points_list, new_pos)."""
                if pos + 2 > len(bits):
                    return [], pos
                is_occupied = bits[pos]
                is_leaf = bits[pos + 1]
                pos += 2

                if not is_occupied:
                    return [], pos

                if is_leaf:
                    # Leaf occupied node - return center as a point
                    return [center.copy()], pos

                # Internal node - process 8 children
                points_list = []
                half = node_size / 2
                quarter = node_size / 4
                offsets = [
                    np.array([-quarter, -quarter, -quarter]),
                    np.array([quarter, -quarter, -quarter]),
                    np.array([-quarter, quarter, -quarter]),
                    np.array([quarter, quarter, -quarter]),
                    np.array([-quarter, -quarter, quarter]),
                    np.array([quarter, -quarter, quarter]),
                    np.array([-quarter, quarter, quarter]),
                    np.array([quarter, quarter, quarter]),
                ]
                for offset in offsets:
                    child_center = center + offset
                    child_points, pos = decode_octree_node(
                        bits, pos, child_center, half, depth + 1
                    )
                    points_list.extend(child_points)

                return points_list, pos

            leaf_points, _ = decode_octree_node(octree_bits, 0, center, size, 0)
            if len(leaf_points) == 0:
                return None
            return np.array(leaf_points)

        elif method == 'voxel_grid_sc':
            # Decompress voxel grid with SC encoding
            from bitarray.util import sc_decode
            from encoders.binary_encoder import binary32_to_float

            encoded = compressed_data['encoded']
            resolution = compressed_data['resolution']

            decoded_bits = sc_decode(encoded)

            # Extract bounds header (6 x 32-bit floats = 192 bits)
            idx = 0
            min_bound_vals = []
            max_bound_vals = []
            for i in range(3):
                bits_str = decoded_bits[idx:idx + 32].to01()
                min_bound_vals.append(binary32_to_float(bits_str))
                idx += 32
            for i in range(3):
                bits_str = decoded_bits[idx:idx + 32].to01()
                max_bound_vals.append(binary32_to_float(bits_str))
                idx += 32

            min_bound = np.array(min_bound_vals)
            max_bound = np.array(max_bound_vals)

            # Remaining bits are the voxel grid
            grid_bits = decoded_bits[idx:]
            grid_array = np.array(grid_bits.tolist(), dtype=bool).reshape(
                resolution + 1, resolution + 1, resolution + 1
            )

            size = max_bound - min_bound
            voxel_size = size / resolution
            occupied_indices = np.argwhere(grid_array)
            points = min_bound + (occupied_indices + 0.5) * voxel_size

            return points

        elif method == 'voxel_grid':
            # Decompress voxel grid
            from encoders.compression_methods import decode_bounds

            grid = compressed_data['grid']
            resolution = compressed_data['resolution']
            min_bound, max_bound = decode_bounds(
                compressed_data['min_bound'],
                compressed_data['max_bound']
            )

            # Convert bitarray to 3D grid
            grid_array = np.array(grid.tolist()).reshape(
                resolution + 1, resolution + 1, resolution + 1
            )

            # Extract occupied voxel centers (add 0.5 to get center, not corner)
            size = max_bound - min_bound
            voxel_size = size / resolution

            occupied_indices = np.argwhere(grid_array)
            points = min_bound + (occupied_indices + 0.5) * voxel_size

            return points

        elif method == 'quantized_points':
            # Decompress quantized points
            from encoders.compression_methods import decode_bounds

            quantized = np.array(compressed_data['quantized_points']).reshape(-1, 3)
            bits = compressed_data['bits']
            min_bound, max_bound = decode_bounds(
                compressed_data['min_bound'],
                compressed_data['max_bound']
            )

            # Dequantize
            max_val = (2 ** bits) - 1
            size = max_bound - min_bound
            normalized = quantized / max_val
            points = min_bound + normalized * size

            return points

        elif method == 'rle_voxel':
            # Decompress RLE voxel
            from encoders.compression_methods import decode_bounds

            rle = compressed_data['rle']
            resolution = compressed_data['resolution']
            min_bound, max_bound = decode_bounds(
                compressed_data['min_bound'],
                compressed_data['max_bound']
            )

            # Decode RLE
            flat_grid = []
            for val, count in rle:
                flat_grid.extend([val] * count)
            grid_array = np.array(flat_grid).reshape(
                resolution + 1, resolution + 1, resolution + 1
            )

            # Extract occupied voxel centers (add 0.5 to get center, not corner)
            size = max_bound - min_bound
            voxel_size = size / resolution

            occupied_indices = np.argwhere(grid_array)
            points = min_bound + (occupied_indices + 0.5) * voxel_size

            return points

        else:
            # For tree-based methods, we can't easily reconstruct points
            # without implementing full decompression
            return None

    except Exception as e:
        return None


def load_original_points(mesh_file, num_points=2048):
    """
    Load and sample original mesh for ground truth comparison.
    Uses a fixed random seed for reproducibility.
    """
    import open3d as o3d
    from utils.utils import normalize

    try:
        np.random.seed(42)

        mesh = o3d.io.read_triangle_mesh(mesh_file)
        if mesh.triangles is None or len(mesh.triangles) == 0:
            return None

        sampled_pcd = mesh.sample_points_uniformly(number_of_points=num_points)
        points = np.asarray(sampled_pcd.points)
        points_normalized = normalize(points)

        return points_normalized

    except Exception as e:
        return None


def analyze_method(method_name, base_dir, original_dir, num_points=2048):
    """
    Analyze a single compression method.

    Args:
        method_name: name of compression method
        base_dir: directory containing compressed data
        original_dir: directory containing original ModelNet40 data
        num_points: number of points for sampling

    Returns:
        dict with analysis results
    """
    method_dir = os.path.join(base_dir, method_name)

    if not os.path.exists(method_dir):
        return None

    print(f"\nAnalyzing {method_name}...")

    results = {
        'method': method_name,
        'classes': {},
        'summary': {
            'total_files': 0,
            'total_size': 0,
            'total_time': 0,
            'avg_file_size': 0,
            'avg_time_per_file': 0,
            'compression_ratio': 0,
            'avg_chamfer_distance': 0,
            'avg_hausdorff_distance': 0,
        }
    }

    # Load metadata
    train_meta_file = os.path.join(method_dir, 'train_metadata.json')
    test_meta_file = os.path.join(method_dir, 'test_metadata.json')

    if not os.path.exists(train_meta_file):
        return None

    with open(train_meta_file, 'r') as f:
        train_meta = json.load(f)

    classes = train_meta['classes']

    # Collect statistics per class
    chamfer_distances = []
    hausdorff_distances = []
    all_file_sizes = []  # per-file sizes for std dev computation

    for class_name in tqdm(classes, desc=f"Classes ({method_name})", leave=False):
        class_stats = {
            'train': {'num_files': 0, 'total_size': 0},
            'test': {'num_files': 0, 'total_size': 0}
        }

        for split in ['train', 'test']:
            class_split_dir = os.path.join(method_dir, class_name, split)

            if not os.path.exists(class_split_dir):
                continue

            pkl_files = [f for f in os.listdir(class_split_dir) if f.endswith('.pkl')]

            for pkl_file in pkl_files:
                pkl_path = os.path.join(class_split_dir, pkl_file)
                file_size = os.path.getsize(pkl_path)

                class_stats[split]['num_files'] += 1
                class_stats[split]['total_size'] += file_size
                results['summary']['total_files'] += 1
                results['summary']['total_size'] += file_size
                all_file_sizes.append(file_size)

                # Compute accuracy metrics for a subset (to save time)
                if split == 'test' and class_stats[split]['num_files'] <= 20:
                    # Load compressed data
                    with open(pkl_path, 'rb') as f:
                        loaded_data = pickle.load(f)

                    # Support both new format (with saved original_points) and
                    # legacy format (compressed data directly or wrapped in 'data')
                    original_points_saved = None
                    if isinstance(loaded_data, dict) and 'compressed' in loaded_data:
                        # New format: {'compressed': ..., 'original_points': ...}
                        compressed_data = loaded_data['compressed']
                        original_points_saved = loaded_data.get('original_points')
                    elif isinstance(loaded_data, dict) and 'data' in loaded_data:
                        # Legacy format: {'data': ..., 'time': ...}
                        compressed_data = loaded_data['data']
                    else:
                        # Oldest format: raw compressed dict
                        compressed_data = loaded_data

                    reconstructed = decompress_to_points(compressed_data)

                    if reconstructed is not None:
                        # Use saved original points if available (reproducible),
                        # otherwise fall back to re-sampling the mesh with fixed seed
                        if original_points_saved is not None:
                            original_points = original_points_saved
                        else:
                            original_file = pkl_file.replace('.pkl', '.off')
                            original_path = os.path.join(
                                original_dir, class_name, split, original_file
                            )

                            if os.path.exists(original_path):
                                original_points = load_original_points(
                                    original_path, num_points
                                )
                            else:
                                original_points = None

                        if original_points is not None and len(reconstructed) > 0:
                            # Sample if too many points (use fixed seed)
                            if len(reconstructed) > num_points:
                                np.random.seed(42)
                                indices = np.random.choice(
                                    len(reconstructed), num_points, replace=False
                                )
                                reconstructed = reconstructed[indices]

                            # Compute distances
                            cd = compute_chamfer_distance(original_points, reconstructed)
                            hd = compute_hausdorff_distance(original_points, reconstructed)

                            chamfer_distances.append(cd)
                            hausdorff_distances.append(hd)

        results['classes'][class_name] = class_stats

    # Compute summary statistics (including std dev for error bars)
    if results['summary']['total_files'] > 0:
        results['summary']['avg_file_size'] = (
            results['summary']['total_size'] / results['summary']['total_files']
        )
        if len(all_file_sizes) > 1:
            results['summary']['file_size_std'] = float(np.std(all_file_sizes))
        else:
            results['summary']['file_size_std'] = 0.0

    if chamfer_distances:
        results['summary']['avg_chamfer_distance'] = float(np.mean(chamfer_distances))
        results['summary']['chamfer_std'] = float(np.std(chamfer_distances))
    else:
        results['summary']['avg_chamfer_distance'] = None

    if hausdorff_distances:
        results['summary']['avg_hausdorff_distance'] = float(np.mean(hausdorff_distances))
        results['summary']['hausdorff_std'] = float(np.std(hausdorff_distances))
    else:
        results['summary']['avg_hausdorff_distance'] = None

    # Load timing from compression log (including per-class times for std dev)
    log_file = os.path.join(base_dir, 'compression_log.json')
    per_class_avg_times = []
    if os.path.exists(log_file):
        with open(log_file, 'r') as f:
            log_data = json.load(f)

        for split in ['train', 'test']:
            if split in log_data['results']:
                split_summary = log_data['results'][split]['summary']
                if method_name in split_summary:
                    results['summary']['total_time'] += split_summary[method_name]['total_time']

                # Collect per-class average times for std dev
                split_classes = log_data['results'][split].get('classes', {})
                for cls_name, cls_data in split_classes.items():
                    if method_name in cls_data:
                        cls_method = cls_data[method_name]
                        num = cls_method.get('num_files', 0)
                        if num > 0:
                            per_class_avg_times.append(
                                cls_method.get('total_time', 0) / num
                            )

        if results['summary']['total_files'] > 0:
            results['summary']['avg_time_per_file'] = (
                results['summary']['total_time'] / results['summary']['total_files']
            )

        # Time per file std dev (computed from per-class averages)
        if len(per_class_avg_times) > 1:
            results['summary']['time_per_file_std'] = float(np.std(per_class_avg_times))
        else:
            results['summary']['time_per_file_std'] = 0.0

    # Estimate compression ratio using appropriate baseline per method type
    # Voxel/occupancy methods: baseline = raw binary occupancy grid = (resolution+1)^3 / 8 bytes
    # Point-based methods: baseline = raw float32 point cloud = N * 3 * 4 bytes
    OCCUPANCY_METHODS = {
        'binary_encoder_distance', 'binary_encoder_approx',
        'voxel_grid', 'voxel_grid_sc', 'rle_voxel',
        'binary_octree_sc', 'adaptive_voxel',
    }

    if method_name in OCCUPANCY_METHODS:
        # Default resolution=32 → (32+1)^3 / 8 = 35937 / 8 ≈ 4493 bytes
        resolution = 32  # default
        # Try to read actual resolution from metadata
        if os.path.exists(train_meta_file):
            with open(train_meta_file, 'r') as f:
                meta = json.load(f)
            config = meta.get('config', {})
            resolution = config.get('resolution', config.get('slices', 32))
        raw_size_per_file = ((resolution + 1) ** 3) / 8  # bytes
        results['summary']['compression_ratio_type'] = 'occupancy_grid'
    else:
        raw_size_per_file = num_points * 3 * 4  # N points * 3 coords * 4 bytes (float32)
        results['summary']['compression_ratio_type'] = 'point_cloud'

    if results['summary']['avg_file_size'] > 0:
        results['summary']['compression_ratio'] = (
            raw_size_per_file / results['summary']['avg_file_size']
        )

    return results


def compare_all_methods(base_dir, original_dir, output_dir, num_points=2048):
    """
    Compare all compression methods and generate report.

    Args:
        base_dir: directory containing compressed data
        original_dir: directory containing original ModelNet40
        output_dir: directory for output reports and figures
        num_points: number of points for sampling
    """
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'figures'), exist_ok=True)

    # Get all methods
    methods = [d for d in os.listdir(base_dir)
               if os.path.isdir(os.path.join(base_dir, d))]

    if 'compression_log.json' in os.listdir(base_dir):
        methods = [m for m in methods if m != 'compression_log.json']

    print(f"\nFound {len(methods)} compression methods")
    print(f"Methods: {methods}\n")

    # Analyze each method
    all_results = {}

    for method in methods:
        result = analyze_method(method, base_dir, original_dir, num_points)
        if result is not None:
            all_results[method] = result

    # Save detailed results
    results_file = os.path.join(output_dir, 'comparison_results.json')
    with open(results_file, 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\nSaved detailed results to {results_file}")

    # Generate summary report
    generate_summary_report(all_results, output_dir)

    # Generate visualizations
    generate_visualizations(all_results, output_dir)

    print(f"\nComparison complete! Results saved to {output_dir}")


def _write_method_table(f, methods_items):
    """Write a summary table for a group of methods."""
    header_fmt = (f"{'Method':<25} {'Files':>8} {'Avg Size':>12} {'Avg Size Std':>12} "
                  f"{'Time/File':>12} {'Time Std':>12} "
                  f"{'Comp Ratio':>10} {'Baseline':>12} "
                  f"{'Chamfer':>10} {'Hausdorff':>10}\n")
    f.write(header_fmt)
    f.write("-" * 140 + "\n")

    sorted_methods = sorted(
        methods_items,
        key=lambda x: x[1]['summary']['avg_file_size']
    )

    for method, result in sorted_methods:
        summary = result['summary']
        ratio_type = summary.get('compression_ratio_type', 'N/A')
        size_std = summary.get('file_size_std', 0)
        time_std = summary.get('time_per_file_std', 0)

        f.write(f"{method:<25} "
               f"{summary['total_files']:>8d} "
               f"{summary['avg_file_size']/1024:>10.2f} KB "
               f"{size_std/1024:>10.2f} KB "
               f"{summary['avg_time_per_file']:>10.4f} s "
               f"{time_std:>10.4f} s "
               f"{summary['compression_ratio']:>10.2f}x "
               f"{ratio_type:>12} ")

        if summary['avg_chamfer_distance'] is not None:
            f.write(f"{summary['avg_chamfer_distance']:>10.6f} ")
        else:
            f.write(f"{'N/A':>10} ")

        if summary.get('avg_hausdorff_distance') is not None:
            f.write(f"{summary['avg_hausdorff_distance']:>10.6f}")
        else:
            f.write(f"{'N/A':>10}")

        f.write("\n")


def generate_summary_report(all_results, output_dir):
    """Generate human-readable summary report."""
    report_file = os.path.join(output_dir, 'comparison_summary.txt')

    # Split methods into compression vs spatial index groups
    compression_results = {k: v for k, v in all_results.items()
                          if k in COMPRESSION_METHOD_NAMES}
    spatial_results = {k: v for k, v in all_results.items()
                      if k in SPATIAL_INDEX_METHOD_NAMES}
    # Any unclassified methods go into compression group
    other_results = {k: v for k, v in all_results.items()
                    if k not in COMPRESSION_METHOD_NAMES and k not in SPATIAL_INDEX_METHOD_NAMES}
    if other_results:
        compression_results.update(other_results)

    with open(report_file, 'w') as f:
        f.write("=" * 140 + "\n")
        f.write("COMPRESSION METHODS COMPARISON SUMMARY\n")
        f.write("=" * 140 + "\n\n")

        # --- Compression Methods group ---
        if compression_results:
            f.write("Compression Methods:\n")
            f.write("-" * 140 + "\n")
            _write_method_table(f, compression_results.items())
            f.write("-" * 140 + "\n\n")

        # --- Spatial Data Structures group ---
        if spatial_results:
            f.write("Spatial Data Structures (not compression):\n")
            f.write("-" * 140 + "\n")
            _write_method_table(f, spatial_results.items())
            f.write("-" * 140 + "\n\n")

        # Best methods by metric (only from compression group)
        f.write("Best Compression Methods by Metric:\n")
        f.write("-" * 140 + "\n")

        eval_results = compression_results if compression_results else all_results

        # Smallest file size
        best_size = min(eval_results.items(),
                       key=lambda x: x[1]['summary']['avg_file_size'])
        f.write(f"Smallest File Size: {best_size[0]} "
               f"({best_size[1]['summary']['avg_file_size']/1024:.2f} KB)\n")

        # Fastest
        best_speed = min(eval_results.items(),
                        key=lambda x: x[1]['summary']['avg_time_per_file'])
        f.write(f"Fastest: {best_speed[0]} "
               f"({best_speed[1]['summary']['avg_time_per_file']:.4f} s/file)\n")

        # Best compression ratio
        best_ratio = max(eval_results.items(),
                        key=lambda x: x[1]['summary']['compression_ratio'])
        f.write(f"Best Compression Ratio: {best_ratio[0]} "
               f"({best_ratio[1]['summary']['compression_ratio']:.2f}x)\n")

        # Most accurate (lowest Chamfer distance)
        methods_with_accuracy = {k: v for k, v in eval_results.items()
                                if v['summary']['avg_chamfer_distance'] is not None}
        if methods_with_accuracy:
            best_accuracy = min(methods_with_accuracy.items(),
                              key=lambda x: x[1]['summary']['avg_chamfer_distance'])
            f.write(f"Most Accurate (Chamfer): {best_accuracy[0]} "
                   f"(Chamfer: {best_accuracy[1]['summary']['avg_chamfer_distance']:.6f})\n")

        # Most accurate (lowest Hausdorff distance)
        methods_with_hausdorff = {k: v for k, v in eval_results.items()
                                 if v['summary'].get('avg_hausdorff_distance') is not None}
        if methods_with_hausdorff:
            best_hausdorff = min(methods_with_hausdorff.items(),
                               key=lambda x: x[1]['summary']['avg_hausdorff_distance'])
            f.write(f"Most Accurate (Hausdorff): {best_hausdorff[0]} "
                   f"(Hausdorff: {best_hausdorff[1]['summary']['avg_hausdorff_distance']:.6f})\n")

        f.write("-" * 140 + "\n")

    print(f"Saved summary report to {report_file}")


def generate_visualizations(all_results, output_dir):
    """Generate comparison visualizations."""
    figures_dir = os.path.join(output_dir, 'figures')

    # Prepare data
    methods = list(all_results.keys())
    file_sizes = [all_results[m]['summary']['avg_file_size'] / 1024 for m in methods]
    times = [all_results[m]['summary']['avg_time_per_file'] for m in methods]
    ratios = [all_results[m]['summary']['compression_ratio'] for m in methods]

    chamfer_dists = []
    chamfer_methods = []
    for m in methods:
        cd = all_results[m]['summary']['avg_chamfer_distance']
        if cd is not None:
            chamfer_dists.append(cd)
            chamfer_methods.append(m)

    # Figure 1: File Size Comparison
    plt.figure(figsize=(12, 6))
    colors = plt.cm.viridis(np.linspace(0, 1, len(methods)))
    bars = plt.barh(methods, file_sizes, color=colors)
    plt.xlabel('Average File Size (KB)', fontsize=12)
    plt.ylabel('Method', fontsize=12)
    plt.title('File Size Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'file_size_comparison.png'), dpi=300)
    plt.close()

    # Figure 2: Speed Comparison
    plt.figure(figsize=(12, 6))
    bars = plt.barh(methods, times, color=colors)
    plt.xlabel('Average Time per File (seconds)', fontsize=12)
    plt.ylabel('Method', fontsize=12)
    plt.title('Speed Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'speed_comparison.png'), dpi=300)
    plt.close()

    # Figure 3: Compression Ratio
    plt.figure(figsize=(12, 6))
    bars = plt.barh(methods, ratios, color=colors)
    plt.xlabel('Compression Ratio (x)', fontsize=12)
    plt.ylabel('Method', fontsize=12)
    plt.title('Compression Ratio Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'compression_ratio.png'), dpi=300)
    plt.close()

    # Figure 4: Accuracy (Chamfer Distance)
    if chamfer_dists:
        plt.figure(figsize=(12, 6))
        colors_subset = plt.cm.viridis(np.linspace(0, 1, len(chamfer_methods)))
        bars = plt.barh(chamfer_methods, chamfer_dists, color=colors_subset)
        plt.xlabel('Average Chamfer Distance', fontsize=12)
        plt.ylabel('Method', fontsize=12)
        plt.title('Accuracy Comparison (Lower is Better)', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(figures_dir, 'accuracy_comparison.png'), dpi=300)
        plt.close()

    # Figure 5: Speed vs Size Scatter
    plt.figure(figsize=(10, 8))
    plt.scatter(file_sizes, times, c=ratios, s=200, cmap='viridis', alpha=0.7, edgecolors='black')
    for i, method in enumerate(methods):
        plt.annotate(method, (file_sizes[i], times[i]),
                    xytext=(5, 5), textcoords='offset points', fontsize=8)
    plt.colorbar(label='Compression Ratio')
    plt.xlabel('Average File Size (KB)', fontsize=12)
    plt.ylabel('Average Time per File (seconds)', fontsize=12)
    plt.title('Speed vs Size Trade-off', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'speed_vs_size.png'), dpi=300)
    plt.close()

    # Figure 6: Accuracy vs Size (if available)
    if chamfer_dists:
        chamfer_sizes = [all_results[m]['summary']['avg_file_size'] / 1024
                        for m in chamfer_methods]
        chamfer_ratios = [all_results[m]['summary']['compression_ratio']
                         for m in chamfer_methods]

        plt.figure(figsize=(10, 8))
        plt.scatter(chamfer_sizes, chamfer_dists, c=chamfer_ratios, s=200,
                   cmap='viridis', alpha=0.7, edgecolors='black')
        for i, method in enumerate(chamfer_methods):
            plt.annotate(method, (chamfer_sizes[i], chamfer_dists[i]),
                        xytext=(5, 5), textcoords='offset points', fontsize=8)
        plt.colorbar(label='Compression Ratio')
        plt.xlabel('Average File Size (KB)', fontsize=12)
        plt.ylabel('Average Chamfer Distance', fontsize=12)
        plt.title('Accuracy vs Size Trade-off', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(figures_dir, 'accuracy_vs_size.png'), dpi=300)
        plt.close()

    print(f"Saved visualizations to {figures_dir}")


def main():
    parser = argparse.ArgumentParser(
        description='Compare compression methods for ModelNet40'
    )
    parser.add_argument('--compressed_dir', type=str,
                        default='data/compressed_modelnet40',
                        help='Directory containing compressed data')
    parser.add_argument('--original_dir', type=str,
                        default='data/ModelNet40',
                        help='Directory containing original ModelNet40')
    parser.add_argument('--output_dir', type=str,
                        default='compression_comparison',
                        help='Directory for output reports and figures')
    parser.add_argument('--num_points', type=int, default=2048,
                        help='Number of points for accuracy comparison')

    args = parser.parse_args()

    print(f"\n{'='*80}")
    print("COMPRESSION METHODS COMPARISON")
    print(f"{'='*80}")
    print(f"Compressed data: {args.compressed_dir}")
    print(f"Original data: {args.original_dir}")
    print(f"Output: {args.output_dir}")
    print(f"{'='*80}\n")

    compare_all_methods(
        args.compressed_dir,
        args.original_dir,
        args.output_dir,
        args.num_points
    )


if __name__ == '__main__':
    main()
