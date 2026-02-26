"""
Compare compression methods for ModelNet40 dataset.

This script analyzes compressed data from compress_dataset.py and computes:
- Speed metrics (per-class and total)
- File size metrics (per-class, per-file, total)
- Accuracy metrics (F-Score, Volumetric IoU, Chamfer Distance, Hausdorff Distance)
- Compression ratios

The comparison framework is designed to evaluate voxel-based methods (like binary_encoder)
against point-based methods (like quantized_points) to show where each sits on the
fidelity vs compression tradeoff curve.

Method Types:
- VOXEL-BASED: binary_encoder_*, voxel_grid, rle_voxel, *octree*
  - Higher compression, lossy (points snap to voxel centers)
  - F-Score depends on voxel resolution
- POINT-BASED: quantized_points
  - Lower compression, preserves individual point locations
  - F-Score depends on quantization bits

Outputs:
- comparison_results.json: Detailed metrics
- comparison_summary.txt: Human-readable summary with cost-benefit analysis
- figures/: Visualization plots including Pareto frontier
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

from encoders.compression_methods import METHOD_CATEGORIES
from encoders.spacefilling_encoder import (
    spacefilling_sc_decoder,
    spacefilling_decoder
)


def get_fscore_threshold(method_name, compressed_data, default_slices=32):
    """
    Compute the appropriate F-Score threshold for fair comparison across all methods.

    For fair comparison, we use a CONSISTENT evaluation threshold based on the
    standard evaluation resolution (default_slices), not the encoding precision.
    This ensures all methods are judged by the same spatial tolerance standard.

    The threshold = 1.0 / evaluation_resolution represents one voxel width at
    the evaluation resolution. A point is considered "matched" if it falls within
    this distance of a reference point.

    Note: Previously, point-preserving methods used thresholds based on their
    quantization precision (e.g., 1/(2^16-1) for 16-bit), which was ~2000x stricter
    than voxel methods and resulted in near-zero F-Scores despite good Chamfer
    distances. Using a consistent threshold fixes this unfair comparison.

    Args:
        method_name: Name of the compression method
        compressed_data: The compressed data dict (to extract resolution info)
        default_slices: Default evaluation resolution (used for all methods)

    Returns:
        float: F-Score threshold for this method
    """
    # Use consistent evaluation threshold for fair comparison across ALL methods.
    # The threshold is based on the evaluation resolution, not encoding precision.
    # This is the standard approach in point cloud comparison literature.
    evaluation_resolution = default_slices
    return 1.0 / evaluation_resolution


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


def compute_fscore(original, reconstructed, threshold):
    """
    Compute F-Score between two point clouds.

    Args:
        original: (N, 3) original sampled points
        reconstructed: (M, 3) reconstructed points/voxel centers
        threshold: distance threshold d

    Returns:
        dict with 'precision', 'recall', 'f_score'

    Where:
        Precision = % of reconstructed points within d of an original point
        Recall = % of original points within d of a reconstructed point
        F-Score = 2 * (Precision * Recall) / (Precision + Recall)
    """
    if len(original) == 0 or len(reconstructed) == 0:
        return {'precision': 0.0, 'recall': 0.0, 'f_score': 0.0}

    # Compute minimum distances from reconstructed to original (for precision)
    # For each reconstructed point, find distance to nearest original point
    precision_count = 0
    for r_point in reconstructed:
        dists = np.linalg.norm(original - r_point, axis=1)
        if np.min(dists) <= threshold:
            precision_count += 1
    precision = precision_count / len(reconstructed)

    # Compute minimum distances from original to reconstructed (for recall)
    # For each original point, find distance to nearest reconstructed point
    recall_count = 0
    for o_point in original:
        dists = np.linalg.norm(reconstructed - o_point, axis=1)
        if np.min(dists) <= threshold:
            recall_count += 1
    recall = recall_count / len(original)

    # Compute F-Score
    if precision + recall > 0:
        f_score = 2 * (precision * recall) / (precision + recall)
    else:
        f_score = 0.0

    return {
        'precision': precision,
        'recall': recall,
        'f_score': f_score
    }


def compute_volumetric_iou(original_points, reconstructed_points, resolution=32):
    """
    Voxelize both point clouds at given resolution and compute IoU.

    Uses the same voxelization approach as the compression methods for fair comparison.
    Default resolution=32 matches the voxel methods' resolution.

    Args:
        original_points: (N, 3) original sampled points
        reconstructed_points: (M, 3) reconstructed points/voxel centers
        resolution: voxel grid resolution for evaluation (default 32 to match methods)

    Returns:
        float: IoU = |A n B| / |A u B|
    """
    if len(original_points) == 0 or len(reconstructed_points) == 0:
        return 0.0

    # Find common bounding box with small padding to ensure all points fit
    all_points = np.vstack([original_points, reconstructed_points])
    min_bound = np.min(all_points, axis=0)
    max_bound = np.max(all_points, axis=0)

    # Add small padding to avoid edge cases where points land exactly on boundaries
    size = max_bound - min_bound
    size = np.where(size == 0, 1e-6, size)
    padding = size * 0.001
    min_bound = min_bound - padding
    max_bound = max_bound + padding
    size = max_bound - min_bound

    # Voxel size for this grid
    voxel_size = size / resolution

    # Voxelize original points using floor division (same as compression methods)
    orig_indices = ((original_points - min_bound) / voxel_size).astype(int)
    orig_indices = np.clip(orig_indices, 0, resolution - 1)
    orig_grid = np.zeros((resolution, resolution, resolution), dtype=bool)
    for idx in orig_indices:
        orig_grid[idx[0], idx[1], idx[2]] = True

    # Voxelize reconstructed points
    recon_indices = ((reconstructed_points - min_bound) / voxel_size).astype(int)
    recon_indices = np.clip(recon_indices, 0, resolution - 1)
    recon_grid = np.zeros((resolution, resolution, resolution), dtype=bool)
    for idx in recon_indices:
        recon_grid[idx[0], idx[1], idx[2]] = True

    # Compute IoU
    intersection = np.sum(orig_grid & recon_grid)
    union = np.sum(orig_grid | recon_grid)

    if union == 0:
        return 0.0

    return float(intersection) / float(union)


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
            from encoders.binary_encoder import sc_decoder, binary_decoder

            encoded = compressed_data['encoded']
            slices = compressed_data['slices']

            decoded_bitarr, min_bound, max_bound = sc_decoder(encoded)
            size = max_bound - min_bound

            # Pass bitarray directly to binary_decoder (it expects bitarray, not numpy)
            points = binary_decoder(decoded_bitarr, slices, size, min_bound)

            return points

        elif 'spacefilling' in method:
            # Decompress space-filling curve format (Morton or Hilbert)
            encoded = compressed_data['encoded']
            slices = compressed_data['slices']
            curve_type = compressed_data.get('curve_type', 'morton')

            decoded_bitarr, min_bound, max_bound, curve_type_decoded = spacefilling_sc_decoder(encoded)
            size = max_bound - min_bound

            # Use the curve type from the decoded header if available
            points = spacefilling_decoder(decoded_bitarr, slices, size, min_bound, curve_type_decoded)

            return points

        elif method == 'voxel_grid':
            # Decompress voxel grid (SC encoded format)
            from bitarray.util import sc_decode
            import struct

            encoded = compressed_data['encoded']
            resolution = compressed_data['resolution']

            # Decode SC encoding
            decoded = sc_decode(encoded)

            # Extract bounds from header (192 bits = 6 x 32-bit floats)
            header_bytes = decoded[:192].tobytes()
            bounds = struct.unpack('!6f', header_bytes)
            min_bound = np.array(bounds[:3], dtype=np.float32)
            max_bound = np.array(bounds[3:], dtype=np.float32)

            # Extract grid data (grid dimension = resolution, no +1)
            grid_bits = decoded[192:]
            grid_array = np.array(grid_bits.tolist()[:resolution**3]).reshape(
                resolution, resolution, resolution
            )

            # Extract occupied voxel centers
            size = max_bound - min_bound
            voxel_edge = size / resolution

            occupied_indices = np.argwhere(grid_array)
            # Voxel centers at (index + 0.5) * edge
            points = min_bound + (occupied_indices + 0.5) * voxel_edge

            return points

        elif method == 'quantized_points':
            # Decompress quantized points (SC encoded format)
            from bitarray.util import sc_decode
            import struct

            encoded = compressed_data['encoded']
            bits = compressed_data['bits']

            # Decode SC encoding
            decoded = sc_decode(encoded)

            # Extract bounds from header (192 bits)
            header_bytes = decoded[:192].tobytes()
            bounds = struct.unpack('!6f', header_bytes)
            min_bound = np.array(bounds[:3], dtype=np.float32)
            max_bound = np.array(bounds[3:], dtype=np.float32)

            # Extract bits_config (8 bits) and num_points (32 bits)
            bits_config = struct.unpack('B', decoded[192:200].tobytes())[0]
            num_points = struct.unpack('>I', decoded[200:232].tobytes())[0]

            # Extract point data
            point_data = decoded[232:]
            bits_per_point = 3 * bits_config

            # Decode points
            quantized = np.zeros((num_points, 3), dtype=np.uint32)
            for i in range(num_points):
                start = i * bits_per_point
                for j in range(3):
                    coord_start = start + j * bits_config
                    coord_bits = point_data[coord_start:coord_start + bits_config]
                    # Convert bitarray to integer
                    coord_val = 0
                    for bit in coord_bits:
                        coord_val = (coord_val << 1) | bit
                    quantized[i, j] = coord_val

            # Dequantize
            max_val = (2 ** bits_config) - 1
            size = max_bound - min_bound
            size = np.where(size == 0, 1.0, size)
            normalized = quantized / max_val
            points = min_bound + normalized * size

            return points

        elif method == 'rle_voxel':
            # Decompress RLE voxel (SC encoded format)
            from bitarray.util import sc_decode
            import struct

            encoded = compressed_data['encoded']
            resolution = compressed_data['resolution']

            # Decode SC encoding
            decoded = sc_decode(encoded)

            # Extract bounds from header (192 bits)
            header_bytes = decoded[:192].tobytes()
            bounds = struct.unpack('!6f', header_bytes)
            min_bound = np.array(bounds[:3], dtype=np.float32)
            max_bound = np.array(bounds[3:], dtype=np.float32)

            # Extract resolution (16 bits) and num_runs (32 bits)
            res_from_header = struct.unpack('>H', decoded[192:208].tobytes())[0]
            num_runs = struct.unpack('>I', decoded[208:240].tobytes())[0]

            # Extract RLE data (each run is 17 bits: 1 bit value + 16 bits count)
            rle_data = decoded[240:]

            # Decode RLE
            flat_grid = []
            for i in range(num_runs):
                start = i * 17
                val = rle_data[start]
                count_bits = rle_data[start + 1:start + 17]
                count = struct.unpack('>H', count_bits.tobytes())[0]
                flat_grid.extend([val] * count)

            # Grid dimension = resolution (no +1)
            expected_size = resolution ** 3
            # Pad or trim to expected size
            if len(flat_grid) < expected_size:
                flat_grid.extend([0] * (expected_size - len(flat_grid)))
            flat_grid = flat_grid[:expected_size]

            grid_array = np.array(flat_grid).reshape(resolution, resolution, resolution)

            # Extract occupied voxel centers
            size = max_bound - min_bound
            voxel_edge = size / resolution

            occupied_indices = np.argwhere(grid_array)
            # Voxel centers at (index + 0.5) * edge
            points = min_bound + (occupied_indices + 0.5) * voxel_edge

            return points

        elif method == 'binary_octree_sc':
            # Decompress binary octree SC format
            from encoders.compression_methods import decompress_binary_octree_sc
            return decompress_binary_octree_sc(compressed_data)

        elif method == 'octree_sc':
            # Decompress octree SC format (point-preserving)
            from encoders.compression_methods import decompress_octree_sc
            return decompress_octree_sc(compressed_data)

        elif method == 'kdtree_sc':
            # Decompress K-D tree SC format (point-preserving)
            from encoders.compression_methods import decompress_kdtree_sc
            return decompress_kdtree_sc(compressed_data)

        elif method == 'adaptive_voxel_sc':
            # Decompress adaptive voxel SC format
            from encoders.compression_methods import decompress_adaptive_voxel_sc
            return decompress_adaptive_voxel_sc(compressed_data)

        elif method == 'binary_octree':
            # Decompress binary octree (dict format) - legacy
            from encoders.compression_methods import decompress_binary_octree
            return decompress_binary_octree(compressed_data)

        elif method == 'octree':
            # Decompress standard octree - legacy
            from encoders.compression_methods import decompress_octree
            return decompress_octree(compressed_data)

        elif method == 'kdtree':
            # Decompress K-D tree (stores actual points) - legacy
            from encoders.compression_methods import decompress_kdtree
            return decompress_kdtree(compressed_data)

        elif method == 'bsp_tree':
            # Decompress BSP tree (stores points at leaves) - legacy
            from encoders.compression_methods import decompress_bsp_tree
            return decompress_bsp_tree(compressed_data)

        elif method == 'adaptive_voxel':
            # Decompress adaptive voxel grid - legacy
            from encoders.compression_methods import decompress_adaptive_voxel
            return decompress_adaptive_voxel(compressed_data)

        elif method in ('morton_points', 'hilbert_points'):
            # Decompress curve-sorted points (standard point-preserving approach)
            from encoders.compression_methods import decompress_curve_sorted_points
            return decompress_curve_sorted_points(compressed_data)

        else:
            # Unknown method
            return None

    except Exception as e:
        return None


def load_presampled_points(npz_file):
    """
    Load pre-sampled point cloud from .npz file.

    Args:
        npz_file: path to .npz file created by sample_pointclouds.py

    Returns:
        points (np.ndarray): Normalized point cloud, or None if error
    """
    try:
        data = np.load(npz_file)
        return data['points']
    except Exception as e:
        return None


def load_original_points(mesh_file, num_points=2048, sampled_dir=None):
    """
    Load original points for ground truth comparison.

    If sampled_dir is provided, loads pre-sampled points from there.
    Otherwise, samples from the mesh (legacy behavior, not recommended).

    Args:
        mesh_file: path to .off mesh file
        num_points: number of points to sample (only used in legacy mode)
        sampled_dir: directory with pre-sampled point clouds (recommended)

    Returns:
        points (np.ndarray): Normalized point cloud, or None if error
    """
    # Try to load pre-sampled points first
    if sampled_dir:
        # Convert mesh path to sampled path
        # e.g., data/ModelNet40/airplane/test/airplane_0001.off
        # -> data/sampled_pointclouds/airplane/test/airplane_0001.npz
        parts = mesh_file.replace('\\', '/').split('/')
        # Find the class/split/filename pattern
        for i, part in enumerate(parts):
            if part in ['train', 'test'] and i >= 1:
                class_name = parts[i-1]
                split = part
                filename = parts[i+1] if i+1 < len(parts) else None
                if filename:
                    base_name = filename.replace('.off', '').replace('.obj', '').replace('.ply', '')
                    npz_path = os.path.join(sampled_dir, class_name, split, base_name + '.npz')
                    if os.path.exists(npz_path):
                        return load_presampled_points(npz_path)
                break

    # Legacy fallback: sample from mesh
    import open3d as o3d
    from utils.utils import normalize

    try:
        mesh = o3d.io.read_triangle_mesh(mesh_file)
        if mesh.triangles is None or len(mesh.triangles) == 0:
            return None

        sampled_pcd = mesh.sample_points_uniformly(number_of_points=num_points)
        points = np.asarray(sampled_pcd.points)
        points_normalized = normalize(points)

        return points_normalized

    except Exception as e:
        return None


def analyze_method(method_name, base_dir, original_dir, num_points=2048, sampled_dir=None):
    """
    Analyze a single compression method.

    Args:
        method_name: name of compression method
        base_dir: directory containing compressed data
        original_dir: directory containing original ModelNet40 data
        num_points: number of points for sampling (only used in legacy mode)
        sampled_dir: directory with pre-sampled point clouds (recommended)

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
            'avg_f_score': 0,
            'avg_precision': 0,
            'avg_recall': 0,
            'avg_volumetric_iou': 0,
        'avg_occupancy_rate': 0,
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

    # Try to get slices/resolution from metadata for threshold calculation
    slices = train_meta.get('slices', 32)

    # Collect statistics per class (both global lists and per-class dicts)
    chamfer_distances = []
    hausdorff_distances = []
    f_scores = []
    precisions = []
    recalls = []
    volumetric_ious = []
    occupancy_rates = []

    for class_name in tqdm(classes, desc=f"Classes ({method_name})", leave=False):
        class_stats = {
            'train': {'num_files': 0, 'total_size': 0},
            'test': {'num_files': 0, 'total_size': 0}
        }
        # Per-class fidelity accumulators
        class_chamfers = []
        class_hausdorffs = []
        class_ious = []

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

                # Compute accuracy metrics for a subset (to save time)
                if split == 'test' and class_stats[split]['num_files'] <= 5:
                    # Load compressed data
                    with open(pkl_path, 'rb') as f:
                        compressed_data = pickle.load(f)

                    # Try to decompress
                    if 'data' in compressed_data:
                        compressed_data = compressed_data['data']

                    reconstructed = decompress_to_points(compressed_data)

                    if reconstructed is not None:
                        # Load original points (prefer pre-sampled if available)
                        original_file = pkl_file.replace('.pkl', '.off')
                        original_path = os.path.join(
                            original_dir, class_name, split, original_file
                        )

                        if os.path.exists(original_path) or sampled_dir:
                            original_points = load_original_points(
                                original_path, num_points, sampled_dir=sampled_dir
                            )

                            if original_points is not None and len(reconstructed) > 0:
                                # Sample if too many points
                                if len(reconstructed) > num_points:
                                    indices = np.random.choice(
                                        len(reconstructed), num_points, replace=False
                                    )
                                    reconstructed = reconstructed[indices]

                                # Compute Chamfer and Hausdorff distances
                                cd = compute_chamfer_distance(original_points, reconstructed)
                                hd = compute_hausdorff_distance(original_points, reconstructed)

                                chamfer_distances.append(cd)
                                hausdorff_distances.append(hd)
                                class_chamfers.append(cd)
                                class_hausdorffs.append(hd)

                                # Compute F-Score with method-specific threshold
                                # Threshold depends on the method's resolution/quantization
                                threshold = get_fscore_threshold(method_name, compressed_data, default_slices=slices)
                                fscore_result = compute_fscore(original_points, reconstructed, threshold)
                                f_scores.append(fscore_result['f_score'])
                                precisions.append(fscore_result['precision'])
                                recalls.append(fscore_result['recall'])

                                # Compute Volumetric IoU at the method's resolution
                                iou_resolution = compressed_data.get('slices', compressed_data.get('resolution', slices))
                                iou = compute_volumetric_iou(original_points, reconstructed, resolution=iou_resolution)
                                volumetric_ious.append(iou)
                                class_ious.append(iou)

                                # Compute occupancy rate (voxel-based methods only)
                                method_category = METHOD_CATEGORIES.get(method_name, 'unknown')
                                if method_category == 'voxel':
                                    occ_resolution = compressed_data.get('slices', compressed_data.get('resolution', slices))
                                    total_voxels = occ_resolution ** 3
                                    # Use len(reconstructed) as the occupied count — each
                                    # decompressed point corresponds to one occupied voxel center.
                                    # We avoid 'num_occupied' because some methods (e.g.,
                                    # adaptive_voxel_sc) store it at a different resolution
                                    # than the effective grid resolution.
                                    num_occupied = len(reconstructed)
                                    occupancy_rate = num_occupied / total_voxels
                                    occupancy_rates.append(occupancy_rate)

        # Store per-class fidelity metrics alongside size stats
        if class_chamfers:
            class_stats['avg_chamfer'] = float(np.mean(class_chamfers))
            class_stats['chamfer_std'] = float(np.std(class_chamfers))
        if class_hausdorffs:
            class_stats['avg_hausdorff'] = float(np.mean(class_hausdorffs))
            class_stats['hausdorff_std'] = float(np.std(class_hausdorffs))
        if class_ious:
            class_stats['avg_iou'] = float(np.mean(class_ious))
            class_stats['iou_std'] = float(np.std(class_ious))

        results['classes'][class_name] = class_stats

    # Compute summary statistics
    if results['summary']['total_files'] > 0:
        results['summary']['avg_file_size'] = (
            results['summary']['total_size'] / results['summary']['total_files']
        )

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

    if f_scores:
        results['summary']['avg_f_score'] = float(np.mean(f_scores))
        results['summary']['f_score_std'] = float(np.std(f_scores))
        results['summary']['avg_precision'] = float(np.mean(precisions))
        results['summary']['avg_recall'] = float(np.mean(recalls))
    else:
        results['summary']['avg_f_score'] = None
        results['summary']['avg_precision'] = None
        results['summary']['avg_recall'] = None

    if volumetric_ious:
        results['summary']['avg_volumetric_iou'] = float(np.mean(volumetric_ious))
        results['summary']['volumetric_iou_std'] = float(np.std(volumetric_ious))
    else:
        results['summary']['avg_volumetric_iou'] = None

    if occupancy_rates:
        results['summary']['avg_occupancy_rate'] = float(np.mean(occupancy_rates))
        results['summary']['occupancy_rate_std'] = float(np.std(occupancy_rates))
    else:
        results['summary']['avg_occupancy_rate'] = None

    # Load timing from compression log (global + per-class)
    log_file = os.path.join(base_dir, 'compression_log.json')
    if os.path.exists(log_file):
        with open(log_file, 'r') as f:
            log_data = json.load(f)

        for split in ['train', 'test']:
            if split in log_data['results']:
                split_summary = log_data['results'][split]['summary']
                if method_name in split_summary:
                    results['summary']['total_time'] += split_summary[method_name]['total_time']

                # Per-class timing
                split_classes = log_data['results'][split].get('classes', {})
                for cls_name, cls_methods in split_classes.items():
                    if method_name in cls_methods and cls_name in results['classes']:
                        cls_timing = cls_methods[method_name]
                        cls_data = results['classes'][cls_name]
                        cls_data.setdefault('total_time', 0)
                        cls_data['total_time'] += cls_timing.get('total_time', 0)

        # Compute avg_time_per_file for each class
        for cls_name, cls_data in results['classes'].items():
            total_files = cls_data['train']['num_files'] + cls_data['test']['num_files']
            if 'total_time' in cls_data and total_files > 0:
                cls_data['avg_time_per_file'] = cls_data['total_time'] / total_files

        if results['summary']['total_files'] > 0:
            results['summary']['avg_time_per_file'] = (
                results['summary']['total_time'] / results['summary']['total_files']
            )

    # Estimate compression ratio (vs raw float32 points)
    raw_size_per_file = num_points * 3 * 4  # N points * 3 coords * 4 bytes
    if results['summary']['avg_file_size'] > 0:
        results['summary']['compression_ratio'] = (
            raw_size_per_file / results['summary']['avg_file_size']
        )

    return results


def compare_all_methods(base_dir, original_dir, output_dir, num_points=2048, sampled_dir=None):
    """
    Compare all compression methods and generate report.

    Args:
        base_dir: directory containing compressed data
        original_dir: directory containing original ModelNet40
        output_dir: directory for output reports and figures
        num_points: number of points for sampling (only used in legacy mode)
        sampled_dir: directory with pre-sampled point clouds (recommended)
    """
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'figures'), exist_ok=True)

    # Get all methods
    methods = [d for d in os.listdir(base_dir)
               if os.path.isdir(os.path.join(base_dir, d))]

    if 'compression_log.json' in os.listdir(base_dir):
        methods = [m for m in methods if m != 'compression_log.json']

    print(f"\nFound {len(methods)} compression methods")
    print(f"Methods: {methods}")
    if sampled_dir:
        print(f"Using pre-sampled points from: {sampled_dir}")
    else:
        print("WARNING: Using legacy mode (sampling from meshes).")
        print("         For fair comparison, use --sampled_dir with pre-sampled points.")
    print()

    # Analyze each method
    all_results = {}

    for method in methods:
        result = analyze_method(method, base_dir, original_dir, num_points, sampled_dir=sampled_dir)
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


def generate_summary_report(all_results, output_dir):
    """Generate human-readable summary report with cost-benefit analysis."""
    report_file = os.path.join(output_dir, 'comparison_summary.txt')

    with open(report_file, 'w') as f:
        f.write("="*100 + "\n")
        f.write("COMPRESSION METHODS COST-BENEFIT ANALYSIS\n")
        f.write("="*100 + "\n\n")

        # Separate voxel and point methods into two tables for fair comparison
        voxel_methods = {k: v for k, v in all_results.items()
                        if METHOD_CATEGORIES.get(k, 'unknown') == 'voxel'}
        point_methods = {k: v for k, v in all_results.items()
                        if METHOD_CATEGORIES.get(k, 'unknown') == 'point'}

        def write_method_table(methods_dict, title):
            """Helper to write a methods table."""
            if not methods_dict:
                return

            f.write(f"{title}\n")
            f.write("-"*110 + "\n")
            f.write(f"{'Method':<30} {'Comp Ratio':>10} {'Chamfer':>10} "
                    f"{'Hausdorff':>10} {'Vol IoU':>8}\n")
            f.write("-"*110 + "\n")

            # Sort by compression ratio (descending)
            sorted_methods = sorted(
                methods_dict.items(),
                key=lambda x: -x[1]['summary']['compression_ratio']
            )

            for method, result in sorted_methods:
                summary = result['summary']
                f.write(f"{method:<30} ")
                f.write(f"{summary['compression_ratio']:>10.2f}x ")

                if summary.get('avg_chamfer_distance') is not None:
                    f.write(f"{summary['avg_chamfer_distance']:>10.6f} ")
                else:
                    f.write(f"{'N/A':>10} ")

                if summary.get('avg_hausdorff_distance') is not None:
                    f.write(f"{summary['avg_hausdorff_distance']:>10.6f} ")
                else:
                    f.write(f"{'N/A':>10} ")

                if summary.get('avg_volumetric_iou') is not None:
                    f.write(f"{summary['avg_volumetric_iou']:>8.2%}")
                else:
                    f.write(f"{'N/A':>8}")

                f.write("\n")

            f.write("-"*110 + "\n\n")

        # Write voxel-based methods table
        write_method_table(voxel_methods,
            "VOXEL-BASED METHODS (output voxel centers, lossy)")

        # Write point-preserving methods table
        write_method_table(point_methods,
            "POINT-PRESERVING METHODS (reconstruct coordinates, higher fidelity)")

        # Category explanation
        f.write("CATEGORY EXPLANATION\n")
        f.write("-"*80 + "\n")
        f.write("  voxel  = Lossy methods that convert points to voxel occupancy grids\n")
        f.write("           (spatial precision limited to voxel resolution)\n")
        f.write("  point  = Methods that preserve original point coordinates (quantized)\n")
        f.write("           (higher fidelity but typically lower compression)\n")
        f.write("-"*80 + "\n\n")

        # Fidelity tiers ranking (based on Chamfer Distance)
        f.write("METHODS RANKED BY COMPRESSION RATIO WITHIN FIDELITY TIERS\n")
        f.write("-"*100 + "\n")

        methods_with_chamfer = {k: v for k, v in all_results.items()
                               if v['summary'].get('avg_chamfer_distance') is not None}

        if methods_with_chamfer:
            tier1 = [(k, v) for k, v in methods_with_chamfer.items()
                     if v['summary']['avg_chamfer_distance'] < 0.001]
            tier1.sort(key=lambda x: x[1]['summary']['compression_ratio'], reverse=True)

            tier2 = [(k, v) for k, v in methods_with_chamfer.items()
                     if 0.001 <= v['summary']['avg_chamfer_distance'] < 0.015]
            tier2.sort(key=lambda x: x[1]['summary']['compression_ratio'], reverse=True)

            tier3 = [(k, v) for k, v in methods_with_chamfer.items()
                     if 0.015 <= v['summary']['avg_chamfer_distance'] < 0.025]
            tier3.sort(key=lambda x: x[1]['summary']['compression_ratio'], reverse=True)

            tier4 = [(k, v) for k, v in methods_with_chamfer.items()
                     if v['summary']['avg_chamfer_distance'] >= 0.025]
            tier4.sort(key=lambda x: x[1]['summary']['compression_ratio'], reverse=True)

            def write_tier(label, tier_list):
                f.write(f"\n{label}\n")
                if tier_list:
                    for method, result in tier_list:
                        s = result['summary']
                        f.write(f"  {method:<30} {s['compression_ratio']:>6.1f}x compression, "
                               f"CD={s['avg_chamfer_distance']:.6f}\n")
                else:
                    f.write("  (no methods in this tier)\n")

            write_tier("[TIER 1: Excellent Fidelity (Chamfer < 0.001)]", tier1)
            write_tier("[TIER 2: Good Fidelity (Chamfer 0.001-0.015)]", tier2)
            write_tier("[TIER 3: Acceptable Fidelity (Chamfer 0.015-0.025)]", tier3)
            write_tier("[TIER 4: Lower Fidelity (Chamfer >= 0.025)]", tier4)

        f.write("\n" + "-"*100 + "\n\n")

        # Pareto-optimal methods (best compression at each Chamfer level)
        f.write("PARETO-OPTIMAL METHODS (Best compression at each fidelity level)\n")
        f.write("-"*100 + "\n")

        if methods_with_chamfer:
            pareto_methods = []
            # Sort by Chamfer ascending (best fidelity first)
            sorted_by_chamfer = sorted(methods_with_chamfer.items(),
                                       key=lambda x: x[1]['summary']['avg_chamfer_distance'])
            max_ratio = -1
            for method, result in sorted_by_chamfer:
                ratio = result['summary']['compression_ratio']
                if ratio > max_ratio:
                    pareto_methods.append((method, result))
                    max_ratio = ratio

            for method, result in pareto_methods:
                s = result['summary']
                f.write(f"  {method:<30} {s['compression_ratio']:>6.1f}x compression @ "
                       f"CD={s['avg_chamfer_distance']:.6f}\n")

        f.write("\n" + "-"*100 + "\n\n")

        # Tradeoff narrative
        f.write("TRADEOFF ANALYSIS\n")
        f.write("-"*100 + "\n")

        binary_methods = {k: v for k, v in all_results.items() if 'binary_encoder' in k}
        if binary_methods and methods_with_chamfer:
            f.write("\nbinary_encoder methods:\n")
            for method, result in binary_methods.items():
                s = result['summary']
                if s.get('avg_chamfer_distance') is not None:
                    f.write(f"  * {method}: CD={s['avg_chamfer_distance']:.6f}, "
                           f"{s['compression_ratio']:.1f}x compression\n")

            point_m = {k: v for k, v in methods_with_chamfer.items()
                      if 'quantized' in k.lower()}
            if point_m:
                f.write("\nPoint-preserving methods:\n")
                for method, result in point_m.items():
                    s = result['summary']
                    f.write(f"  * {method}: CD={s['avg_chamfer_distance']:.6f}, "
                           f"{s['compression_ratio']:.1f}x compression\n")

        f.write("\n" + "-"*100 + "\n\n")

        # Best methods summary
        f.write("BEST METHODS BY METRIC\n")
        f.write("-"*100 + "\n")

        # Best compression ratio
        best_ratio = max(all_results.items(),
                        key=lambda x: x[1]['summary']['compression_ratio'])
        f.write(f"Best Compression Ratio: {best_ratio[0]} "
               f"({best_ratio[1]['summary']['compression_ratio']:.2f}x)\n")

        # Best Volumetric IoU
        methods_with_iou = {k: v for k, v in all_results.items()
                          if v['summary'].get('avg_volumetric_iou') is not None}
        if methods_with_iou:
            best_iou = max(methods_with_iou.items(),
                         key=lambda x: x[1]['summary']['avg_volumetric_iou'])
            f.write(f"Best Volumetric IoU: {best_iou[0]} "
                   f"({best_iou[1]['summary']['avg_volumetric_iou']:.2%})\n")

        # Lowest Chamfer distance
        if methods_with_chamfer:
            best_chamfer = min(methods_with_chamfer.items(),
                              key=lambda x: x[1]['summary']['avg_chamfer_distance'])
            f.write(f"Lowest Chamfer Distance: {best_chamfer[0]} "
                   f"({best_chamfer[1]['summary']['avg_chamfer_distance']:.6f})\n")

        # Lowest Hausdorff distance
        methods_with_hausdorff = {k: v for k, v in all_results.items()
                                  if v['summary'].get('avg_hausdorff_distance') is not None}
        if methods_with_hausdorff:
            best_hausdorff = min(methods_with_hausdorff.items(),
                               key=lambda x: x[1]['summary']['avg_hausdorff_distance'])
            f.write(f"Lowest Hausdorff Distance: {best_hausdorff[0]} "
                   f"({best_hausdorff[1]['summary']['avg_hausdorff_distance']:.6f})\n")

        # Fastest
        best_speed = min(all_results.items(),
                        key=lambda x: x[1]['summary']['avg_time_per_file'])
        f.write(f"Fastest Compression: {best_speed[0]} "
               f"({best_speed[1]['summary']['avg_time_per_file']:.4f} s/file)\n")

        f.write("\n" + "="*100 + "\n\n")

        # Per-class compression analysis
        from scipy import stats as sp_stats

        raw_size = 2048 * 3 * 4
        per_class = _compute_per_class_ratios(all_results, raw_size)
        methods_list = list(per_class.keys())
        classes_list = sorted(next(iter(per_class.values())).keys())

        f.write("PER-CLASS COMPRESSION ANALYSIS\n")
        f.write("="*100 + "\n\n")

        # Class wins
        wins = {}
        for cls in classes_list:
            best_m = max(methods_list, key=lambda m: per_class[m].get(cls, 0))
            wins[best_m] = wins.get(best_m, 0) + 1
        sorted_wins = sorted(wins.items(), key=lambda x: -x[1])

        f.write("Class Wins (best compression ratio per class):\n")
        for method, count in sorted_wins:
            f.write(f"  {format_method_name(method):<35} {count:>2}/{len(classes_list)} classes\n")
        f.write("\n")

        # Method variability
        f.write("Compression Ratio Spread Across Classes:\n")
        method_spreads = []
        for m in methods_list:
            ratios = [per_class[m].get(cls, 0) for cls in classes_list
                      if per_class[m].get(cls, 0) > 0]
            if ratios:
                method_spreads.append((m, min(ratios), max(ratios),
                                       max(ratios) - min(ratios), np.std(ratios)))
        method_spreads.sort(key=lambda x: -x[3])  # Sort by range
        for m, lo, hi, rng, std in method_spreads:
            f.write(f"  {format_method_name(m):<35} {lo:.1f}x - {hi:.1f}x "
                    f"(range: {rng:.1f}x, std: {std:.1f}x)\n")
        f.write("\n")

        # Easiest and hardest classes
        class_avgs = {}
        for cls in classes_list:
            ratios = [per_class[m].get(cls, 0) for m in methods_list
                      if per_class[m].get(cls, 0) > 0]
            if ratios:
                class_avgs[cls] = np.mean(ratios)
        sorted_classes = sorted(class_avgs.items(), key=lambda x: -x[1])

        f.write("Easiest Classes (highest avg compression across methods):\n")
        for cls, avg in sorted_classes[:5]:
            f.write(f"  {cls.replace('_', ' ').title():<25} avg {avg:.1f}x\n")
        f.write("\n")

        f.write("Hardest Classes (lowest avg compression across methods):\n")
        for cls, avg in sorted_classes[-5:]:
            f.write(f"  {cls.replace('_', ' ').title():<25} avg {avg:.1f}x\n")
        f.write("\n")

        # Sparsity-compression correlation
        # Use avg compressed file size as proxy for object density
        f.write("Sparsity-Compression Correlation:\n")
        f.write("-"*80 + "\n")
        for m in sorted(methods_list, key=lambda m: -np.mean(list(per_class[m].values()))):
            sizes, ratios = [], []
            for cls in classes_list:
                stats = all_results[m]['classes'].get(cls, {})
                total_files = stats.get('train', {}).get('num_files', 0) + \
                              stats.get('test', {}).get('num_files', 0)
                total_size = stats.get('train', {}).get('total_size', 0) + \
                             stats.get('test', {}).get('total_size', 0)
                if total_files > 0:
                    sizes.append(total_size / total_files)
                    ratios.append(per_class[m].get(cls, 0))
            if len(sizes) > 2 and np.std(sizes) > 0:
                slope, intercept, r_value, p_value, std_err = sp_stats.linregress(sizes, ratios)
                r_sq = r_value ** 2
                f.write(f"  {format_method_name(m):<35} R^2={r_sq:.3f}  "
                        f"(p={p_value:.1e})\n")
            elif len(sizes) > 2:
                f.write(f"  {format_method_name(m):<35} (constant file size across classes)\n")
        f.write("\n  R^2 measures how much of the per-class compression variation\n")
        f.write("  is explained by object density (file size). Higher = more predictable.\n")
        f.write("\n")

        # Per-class fidelity summary
        has_fidelity = any(
            'avg_chamfer' in all_results[m]['classes'].get(cls, {})
            for m in methods_list for cls in classes_list
        )
        if has_fidelity:
            f.write("PER-CLASS FIDELITY ANALYSIS\n")
            f.write("-"*100 + "\n\n")

            # For each method, show classes with best/worst fidelity
            for m in sorted(methods_list,
                            key=lambda m: all_results[m]['summary'].get('avg_chamfer_distance') or 999):
                cls_chamfers = {}
                for cls in classes_list:
                    cls_data = all_results[m]['classes'].get(cls, {})
                    if 'avg_chamfer' in cls_data:
                        cls_chamfers[cls] = cls_data['avg_chamfer']
                if not cls_chamfers:
                    continue

                sorted_cls = sorted(cls_chamfers.items(), key=lambda x: x[1])
                f.write(f"  {format_method_name(m)}:\n")
                f.write(f"    Best fidelity:  {sorted_cls[0][0].replace('_', ' ').title()}"
                        f" (CD={sorted_cls[0][1]:.6f})\n")
                f.write(f"    Worst fidelity: {sorted_cls[-1][0].replace('_', ' ').title()}"
                        f" (CD={sorted_cls[-1][1]:.6f})\n")
                cd_vals = list(cls_chamfers.values())
                f.write(f"    Range: {min(cd_vals):.6f} - {max(cd_vals):.6f}, "
                        f"std: {np.std(cd_vals):.6f}\n")
            f.write("\n")

        # Timing summary
        has_timing = any(
            'avg_time_per_file' in all_results[m]['classes'].get(cls, {})
            for m in methods_list for cls in classes_list
        )
        if has_timing:
            f.write("COMPRESSION SPEED BY METHOD\n")
            f.write("-"*100 + "\n")
            f.write(f"{'Method':<35} {'Avg (ms/file)':>13} {'Min Class':>13} "
                    f"{'Max Class':>13} {'Std (ms)':>10}\n")
            f.write("-"*100 + "\n")

            method_timings = []
            for m in methods_list:
                cls_times = []
                for cls in classes_list:
                    cls_data = all_results[m]['classes'].get(cls, {})
                    if 'avg_time_per_file' in cls_data:
                        cls_times.append(cls_data['avg_time_per_file'] * 1000)  # ms
                if cls_times:
                    method_timings.append((m, np.mean(cls_times), min(cls_times),
                                           max(cls_times), np.std(cls_times)))

            method_timings.sort(key=lambda x: x[1])
            for m, avg, mn, mx, std in method_timings:
                f.write(f"  {format_method_name(m):<35} {avg:>10.2f} ms"
                        f" {mn:>10.2f} ms {mx:>10.2f} ms {std:>8.2f} ms\n")
            f.write("\n")

        f.write("="*100 + "\n")

    print(f"Saved summary report to {report_file}")


def format_method_name(name):
    """Convert internal method names to readable display labels."""
    name_map = {
        'binary_encoder_approx': 'Binary Encoder (Approx)',
        'binary_encoder_distance': 'Binary Encoder (Distance)',
        'binary_octree_sc': 'Binary Octree + SC',
        'octree_sc': 'Octree + SC',
        'adaptive_voxel_sc': 'Adaptive Voxel + SC',
        'voxel_grid': 'Voxel Grid',
        'rle_voxel': 'RLE Voxel',
        'quantized_points': 'Quantized Points',
        'spacefilling_morton_distance': 'Morton Curve (Distance)',
        'spacefilling_morton_approx': 'Morton Curve (Approx)',
        'spacefilling_hilbert_distance': 'Hilbert Curve (Distance)',
        'spacefilling_hilbert_approx': 'Hilbert Curve (Approx)',
        'morton_points': 'Morton Curve Points',
        'hilbert_points': 'Hilbert Curve Points',
    }
    return name_map.get(name, name.replace('_', ' ').title())


def get_method_color(name):
    """Return a consistent color for each method category."""
    if name.endswith('_points') and ('morton' in name or 'hilbert' in name):
        return '#81C784'  # Light green (point-preserving curve methods)
    elif 'binary_encoder' in name:
        return '#2196F3'  # Blue
    elif 'binary_octree' in name:
        return '#1565C0'  # Dark blue
    elif 'spacefilling' in name or 'morton' in name or 'hilbert' in name:
        return '#4CAF50'  # Green
    elif 'octree' in name:
        return '#FF9800'  # Orange
    elif 'adaptive' in name:
        return '#9C27B0'  # Purple
    elif 'voxel_grid' in name:
        return '#607D8B'  # Blue grey
    elif 'rle' in name:
        return '#795548'  # Brown
    elif 'quantized' in name:
        return '#F44336'  # Red
    else:
        return '#9E9E9E'  # Grey


def _smart_labels(ax, names, xs, ys, log_x=False, threshold_x=0.08, threshold_y=0.08):
    """Add labels with smart placement to avoid overlaps in scatter plots."""
    if log_x:
        norm_xs = np.log10(np.array(xs, dtype=float))
    else:
        norm_xs = np.array(xs, dtype=float)
    norm_ys = np.array(ys, dtype=float)

    x_range = max(norm_xs) - min(norm_xs) if max(norm_xs) != min(norm_xs) else 1.0
    y_range = max(norm_ys) - min(norm_ys) if max(norm_ys) != min(norm_ys) else 1.0

    placed = []
    for i in range(len(names)):
        nx, ny = norm_xs[i], norm_ys[i]
        nearby = sum(1 for px, py in placed
                     if abs(nx - px) / x_range < threshold_x
                     and abs(ny - py) / y_range < threshold_y)
        if nearby == 0:
            offset = (8, 8)
            use_arrow = False
        else:
            offset = (12, -14 - 16 * nearby)
            use_arrow = True
        ax.annotate(names[i], (xs[i], ys[i]), xytext=offset,
                    textcoords='offset points', fontsize=8,
                    arrowprops=dict(arrowstyle='->', color='grey',
                                    lw=0.6, shrinkA=0, shrinkB=3)
                    if use_arrow else None,
                    color='#333333')
        placed.append((nx, ny))


def _compute_per_class_ratios(all_results, raw_size=2048 * 3 * 4):
    """Compute per-class compression ratios from existing results data.

    Returns:
        dict: {method: {class_name: compression_ratio}}
    """
    per_class = {}
    for method, result in all_results.items():
        per_class[method] = {}
        for cls, stats in result['classes'].items():
            total_files = stats['train']['num_files'] + stats['test']['num_files']
            total_size = stats['train']['total_size'] + stats['test']['total_size']
            if total_files > 0 and total_size > 0:
                avg_size = total_size / total_files
                per_class[method][cls] = raw_size / avg_size
    return per_class


def generate_per_class_analysis(all_results, output_dir):
    """Generate per-class compression analysis figures.

    Produces 4 figures:
    1. Class wins bar chart (which method wins most classes)
    2. Compression ratio heatmap (methods x classes)
    3. Compression vs object complexity scatter with regression
    4. Compression ratio spread (box plot across classes)
    """
    from scipy import stats as sp_stats

    figures_dir = os.path.join(output_dir, 'figures')
    os.makedirs(figures_dir, exist_ok=True)

    raw_size = 2048 * 3 * 4
    per_class = _compute_per_class_ratios(all_results, raw_size)
    methods = list(per_class.keys())
    classes = sorted(next(iter(per_class.values())).keys())

    # ── Figure 5: Class Wins ─────────────────────────────────────────────
    wins = {m: 0 for m in methods}
    for cls in classes:
        best_method = max(methods, key=lambda m: per_class[m].get(cls, 0))
        wins[best_method] += 1

    # Only show methods that won at least 1 class
    winners = {m: w for m, w in wins.items() if w > 0}
    sorted_winners = sorted(winners.items(), key=lambda x: -x[1])
    win_names = [format_method_name(m) for m, _ in sorted_winners]
    win_counts = [w for _, w in sorted_winners]
    win_colors = [get_method_color(m) for m, _ in sorted_winners]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(win_names, win_counts, color=win_colors,
                   edgecolor='white', linewidth=0.5)
    for i, v in enumerate(win_counts):
        ax.text(v + 0.3, i, f'{v}/{len(classes)}',
                va='center', fontsize=11, fontweight='bold', color='#333333')
    ax.set_xlabel('Number of Classes Won', fontsize=12)
    ax.set_title('Best Compression Ratio by Class',
                 fontsize=14, fontweight='bold')
    ax.set_xlim(0, max(win_counts) * 1.2)
    ax.invert_yaxis()
    ax.grid(True, axis='x', alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, 'class_wins.png'),
                dpi=300, bbox_inches='tight')
    plt.close(fig)

    # ── Figure 6: Compression Ratio Heatmap ──────────────────────────────
    # Sort methods by avg ratio, classes by avg compressed size
    method_avg = {m: np.mean(list(per_class[m].values())) for m in methods}
    sorted_methods = sorted(methods, key=lambda m: method_avg[m], reverse=True)

    class_avg_size = {}
    for cls in classes:
        sizes = []
        for m in methods:
            stats = all_results[m]['classes'].get(cls, {})
            total_files = stats.get('train', {}).get('num_files', 0) + \
                          stats.get('test', {}).get('num_files', 0)
            total_size = stats.get('train', {}).get('total_size', 0) + \
                         stats.get('test', {}).get('total_size', 0)
            if total_files > 0:
                sizes.append(total_size / total_files)
        class_avg_size[cls] = np.mean(sizes) if sizes else 0
    sorted_classes = sorted(classes, key=lambda c: class_avg_size[c])

    # Build heatmap matrix
    matrix = np.zeros((len(sorted_methods), len(sorted_classes)))
    for i, m in enumerate(sorted_methods):
        for j, cls in enumerate(sorted_classes):
            matrix[i, j] = per_class[m].get(cls, 0)

    method_labels = [format_method_name(m) for m in sorted_methods]
    class_labels = [cls.replace('_', ' ').title() for cls in sorted_classes]

    fig, ax = plt.subplots(figsize=(20, max(8, len(methods) * 0.5)))
    im = ax.imshow(matrix, aspect='auto', cmap='YlOrRd')
    cbar = fig.colorbar(im, ax=ax, shrink=0.8, label='Compression Ratio (x)')

    ax.set_xticks(range(len(class_labels)))
    ax.set_xticklabels(class_labels, rotation=45, ha='right', fontsize=8)
    ax.set_yticks(range(len(method_labels)))
    ax.set_yticklabels(method_labels, fontsize=9)
    ax.set_title('Per-Class Compression Ratio (Methods × Classes)',
                 fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('Object Class (sorted by avg file size, sparse → dense)', fontsize=11)
    ax.set_ylabel('Method (sorted by avg compression ratio)', fontsize=11)

    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, 'compression_heatmap.png'),
                dpi=300, bbox_inches='tight')
    plt.close(fig)

    # ── Figure 7: Compression vs Object Complexity ───────────────────────
    # Show top methods by average ratio to avoid clutter
    top_n = 6
    top_methods = sorted_methods[:top_n]

    fig, ax = plt.subplots(figsize=(13, 8))

    # For each top method, scatter per-class: x=avg_file_size, y=ratio
    for m in top_methods:
        xs, ys = [], []
        for cls in classes:
            stats = all_results[m]['classes'].get(cls, {})
            total_files = stats.get('train', {}).get('num_files', 0) + \
                          stats.get('test', {}).get('num_files', 0)
            total_size = stats.get('train', {}).get('total_size', 0) + \
                         stats.get('test', {}).get('total_size', 0)
            if total_files > 0:
                avg_sz = total_size / total_files
                xs.append(avg_sz / 1024)  # KB
                ys.append(per_class[m].get(cls, 0))
        ax.scatter(xs, ys, c=get_method_color(m), s=40, alpha=0.7,
                   label=format_method_name(m), edgecolors='white', linewidths=0.3)

        # Add regression line + R²
        if len(xs) > 2:
            slope, intercept, r_value, p_value, std_err = sp_stats.linregress(xs, ys)
            x_fit = np.linspace(min(xs), max(xs), 50)
            y_fit = slope * x_fit + intercept
            ax.plot(x_fit, y_fit, color=get_method_color(m), linewidth=1.5,
                    alpha=0.5, linestyle='--')
            # Annotate R² near the line end
            ax.annotate(f'$R^2$={r_value**2:.2f}',
                        xy=(x_fit[-1], y_fit[-1]),
                        fontsize=8, color=get_method_color(m), fontweight='bold',
                        xytext=(5, 0), textcoords='offset points')

    ax.set_xlabel('Average Compressed File Size per Class (KB)', fontsize=12)
    ax.set_ylabel('Compression Ratio', fontsize=12)
    ax.set_title('Compression Ratio vs Object Complexity',
                 fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=9, framealpha=0.9)
    ax.grid(True, alpha=0.2)

    # Add annotation for extremes
    ax.annotate('← Sparse objects\n   (easier to compress)',
                xy=(0.02, 0.95), xycoords='axes fraction',
                fontsize=9, color='#666666', va='top')
    ax.annotate('Dense objects →\n(harder to compress)',
                xy=(0.98, 0.05), xycoords='axes fraction',
                fontsize=9, color='#666666', ha='right')

    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, 'compression_vs_complexity.png'),
                dpi=300, bbox_inches='tight')
    plt.close(fig)

    # ── Figure 8: Compression Ratio Spread (Box Plot) ────────────────────
    # Sort methods by median ratio for readable ordering
    box_data = []
    box_labels = []
    box_colors = []
    method_medians = []
    for m in methods:
        ratios = [per_class[m].get(cls, 0) for cls in classes
                  if per_class[m].get(cls, 0) > 0]
        if ratios:
            method_medians.append((m, np.median(ratios)))
            box_data.append(ratios)
    method_medians.sort(key=lambda x: x[1])

    # Re-order box_data to match sorted order
    box_data_sorted = []
    for m, _ in method_medians:
        ratios = [per_class[m].get(cls, 0) for cls in classes
                  if per_class[m].get(cls, 0) > 0]
        box_data_sorted.append(ratios)
        box_labels.append(format_method_name(m))
        box_colors.append(get_method_color(m))

    fig, ax = plt.subplots(figsize=(12, max(7, len(box_labels) * 0.5)))
    bp = ax.boxplot(box_data_sorted, vert=False, patch_artist=True,
                    widths=0.6, showfliers=True,
                    flierprops=dict(marker='o', markersize=4, alpha=0.5))
    for patch, color in zip(bp['boxes'], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    for median_line in bp['medians']:
        median_line.set_color('black')
        median_line.set_linewidth(1.5)

    ax.set_yticklabels(box_labels, fontsize=9)
    ax.set_xlabel('Compression Ratio (x)', fontsize=12)
    ax.set_title('Per-Class Compression Ratio Distribution',
                 fontsize=14, fontweight='bold')
    ax.grid(True, axis='x', alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, 'compression_spread.png'),
                dpi=300, bbox_inches='tight')
    plt.close(fig)

    # ── Figure 9: Per-Class Fidelity Heatmaps ───────────────────────────
    # Build per-class fidelity data from results
    has_fidelity = False
    per_class_chamfer = {}
    per_class_hausdorff = {}
    per_class_iou = {}
    for m in methods:
        per_class_chamfer[m] = {}
        per_class_hausdorff[m] = {}
        per_class_iou[m] = {}
        for cls in classes:
            cls_data = all_results[m]['classes'].get(cls, {})
            if 'avg_chamfer' in cls_data:
                per_class_chamfer[m][cls] = cls_data['avg_chamfer']
                has_fidelity = True
            if 'avg_hausdorff' in cls_data:
                per_class_hausdorff[m][cls] = cls_data['avg_hausdorff']
            if 'avg_iou' in cls_data:
                per_class_iou[m][cls] = cls_data['avg_iou']

    if has_fidelity:
        # Use same class ordering as compression heatmap (sparse → dense)
        fig, axes = plt.subplots(1, 3, figsize=(28, max(8, len(methods) * 0.5)))

        for ax, data, title, cmap, label, invert in [
            (axes[0], per_class_chamfer, 'Chamfer Distance', 'YlOrRd', 'Chamfer Distance', False),
            (axes[1], per_class_hausdorff, 'Hausdorff Distance', 'YlOrRd', 'Hausdorff Distance', False),
            (axes[2], per_class_iou, 'Volumetric IoU', 'YlGn', 'IoU', True),
        ]:
            matrix = np.full((len(sorted_methods), len(sorted_classes)), np.nan)
            for i, m in enumerate(sorted_methods):
                for j, cls in enumerate(sorted_classes):
                    val = data.get(m, {}).get(cls)
                    if val is not None:
                        matrix[i, j] = val

            im = ax.imshow(matrix, aspect='auto', cmap=cmap)
            fig.colorbar(im, ax=ax, shrink=0.6, label=label)
            ax.set_xticks(range(len(sorted_classes)))
            ax.set_xticklabels(class_labels, rotation=45, ha='right', fontsize=7)
            ax.set_yticks(range(len(method_labels)))
            ax.set_yticklabels(method_labels, fontsize=8)
            ax.set_title(title, fontsize=12, fontweight='bold')

        fig.suptitle('Per-Class Fidelity Metrics (Methods x Classes)',
                     fontsize=14, fontweight='bold', y=1.02)
        fig.tight_layout()
        fig.savefig(os.path.join(figures_dir, 'fidelity_heatmap.png'),
                    dpi=300, bbox_inches='tight')
        plt.close(fig)

    # ── Figure 10: Per-Method Timing ─────────────────────────────────────
    # Collect per-class timing data for box plot
    has_timing = False
    timing_data = {}
    for m in methods:
        cls_times = []
        for cls in classes:
            cls_data = all_results[m]['classes'].get(cls, {})
            if 'avg_time_per_file' in cls_data:
                cls_times.append(cls_data['avg_time_per_file'] * 1000)  # ms
                has_timing = True
        if cls_times:
            timing_data[m] = cls_times

    if has_timing:
        # Sort by median time
        sorted_timing = sorted(timing_data.items(),
                               key=lambda x: np.median(x[1]))
        t_labels = [format_method_name(m) for m, _ in sorted_timing]
        t_colors = [get_method_color(m) for m, _ in sorted_timing]
        t_data = [times for _, times in sorted_timing]

        fig, ax = plt.subplots(figsize=(12, max(7, len(t_labels) * 0.5)))
        bp = ax.boxplot(t_data, vert=False, patch_artist=True,
                        widths=0.6, showfliers=True,
                        flierprops=dict(marker='o', markersize=4, alpha=0.5))
        for patch, color in zip(bp['boxes'], t_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        for median_line in bp['medians']:
            median_line.set_color('black')
            median_line.set_linewidth(1.5)

        ax.set_yticklabels(t_labels, fontsize=9)
        ax.set_xlabel('Compression Time per File (ms)', fontsize=12)
        ax.set_title('Per-Class Compression Speed Distribution',
                     fontsize=14, fontweight='bold')
        ax.grid(True, axis='x', alpha=0.2)
        fig.tight_layout()
        fig.savefig(os.path.join(figures_dir, 'compression_timing.png'),
                    dpi=300, bbox_inches='tight')
        plt.close(fig)

    print(f"Saved per-class analysis figures to {figures_dir}")

    # Return computed data for use in summary report
    return {
        'per_class': per_class,
        'wins': wins,
        'method_avg': method_avg,
        'class_avg_size': class_avg_size,
    }


def generate_visualizations(all_results, output_dir):
    """Generate comparison visualizations focused on file size and fidelity."""
    figures_dir = os.path.join(output_dir, 'figures')

    # Prepare data — sort all methods by compression ratio for consistent ordering
    methods = sorted(all_results.keys(),
                     key=lambda m: all_results[m]['summary']['compression_ratio'])
    display_names = [format_method_name(m) for m in methods]
    colors = [get_method_color(m) for m in methods]
    file_sizes = [all_results[m]['summary']['avg_file_size'] / 1024 for m in methods]
    ratios = [all_results[m]['summary']['compression_ratio'] for m in methods]

    # Collect fidelity data (methods that have metrics)
    chamfer_methods, chamfer_dists, chamfer_stds, chamfer_names, chamfer_colors = [], [], [], [], []
    hausdorff_methods, hausdorff_dists, hausdorff_stds, hausdorff_names, hausdorff_colors = [], [], [], [], []
    iou_methods, ious, iou_stds, iou_names, iou_colors = [], [], [], [], []

    for m in methods:
        s = all_results[m]['summary']
        if s.get('avg_chamfer_distance') is not None:
            chamfer_methods.append(m)
            chamfer_dists.append(s['avg_chamfer_distance'])
            chamfer_stds.append(s.get('chamfer_std', 0))
            chamfer_names.append(format_method_name(m))
            chamfer_colors.append(get_method_color(m))
        if s.get('avg_hausdorff_distance') is not None:
            hausdorff_methods.append(m)
            hausdorff_dists.append(s['avg_hausdorff_distance'])
            hausdorff_stds.append(s.get('hausdorff_std', 0))
            hausdorff_names.append(format_method_name(m))
            hausdorff_colors.append(get_method_color(m))
        if s.get('avg_volumetric_iou') is not None:
            iou_methods.append(m)
            ious.append(s['avg_volumetric_iou'])
            iou_stds.append(s.get('volumetric_iou_std', 0))
            iou_names.append(format_method_name(m))
            iou_colors.append(get_method_color(m))

    # ── Figure 1: File Size & Compression Ratio (side-by-side) ──────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle('File Size Comparison', fontsize=16, fontweight='bold', y=1.02)

    ax1.barh(display_names, file_sizes, color=colors, edgecolor='white', linewidth=0.5)
    ax1.set_xlabel('Average File Size (KB)', fontsize=11)
    ax1.set_title('Compressed File Size', fontsize=13)
    ax1.invert_yaxis()
    for i, v in enumerate(file_sizes):
        ax1.text(v + max(file_sizes) * 0.01, i, f'{v:.1f} KB',
                 va='center', fontsize=9, color='#333333')
    ax1.set_xlim(0, max(file_sizes) * 1.2)

    ax2.barh(display_names, ratios, color=colors, edgecolor='white', linewidth=0.5)
    ax2.set_xlabel('Compression Ratio (x)', fontsize=11)
    ax2.set_title('Compression Ratio vs Raw Points', fontsize=13)
    ax2.invert_yaxis()
    for i, v in enumerate(ratios):
        ax2.text(v + max(ratios) * 0.01, i, f'{v:.1f}x',
                 va='center', fontsize=9, color='#333333')
    ax2.set_xlim(0, max(ratios) * 1.2)

    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, 'file_size_comparison.png'),
                dpi=300, bbox_inches='tight')
    plt.close(fig)

    # ── Figure 2: Fidelity (3-panel: Chamfer, Hausdorff, IoU with error bars) ──
    if chamfer_dists and hausdorff_dists and ious:
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(24, 8))
        fig.suptitle('Reconstruction Fidelity Comparison', fontsize=16,
                     fontweight='bold', y=1.02)

        # Panel 1: Chamfer Distance (sorted best-first)
        cd_order = np.argsort(chamfer_dists)
        cd_n = [chamfer_names[i] for i in cd_order]
        cd_v = [chamfer_dists[i] for i in cd_order]
        cd_s = [chamfer_stds[i] for i in cd_order]
        cd_c = [chamfer_colors[i] for i in cd_order]

        ax1.barh(cd_n, cd_v, xerr=cd_s, color=cd_c,
                 edgecolor='white', linewidth=0.5, capsize=3)
        ax1.set_xlabel('Chamfer Distance (lower is better)', fontsize=11)
        ax1.set_title('Chamfer Distance', fontsize=13)
        ax1.invert_yaxis()
        ax1.set_xlim(0, max(chamfer_dists) * 1.3)

        # Panel 2: Hausdorff Distance (sorted best-first)
        hd_order = np.argsort(hausdorff_dists)
        hd_n = [hausdorff_names[i] for i in hd_order]
        hd_v = [hausdorff_dists[i] for i in hd_order]
        hd_s = [hausdorff_stds[i] for i in hd_order]
        hd_c = [hausdorff_colors[i] for i in hd_order]

        ax2.barh(hd_n, hd_v, xerr=hd_s, color=hd_c,
                 edgecolor='white', linewidth=0.5, capsize=3)
        ax2.set_xlabel('Hausdorff Distance (lower is better)', fontsize=11)
        ax2.set_title('Hausdorff Distance (Worst-Case)', fontsize=13)
        ax2.invert_yaxis()
        ax2.set_xlim(0, max(hausdorff_dists) * 1.3)

        # Panel 3: Volumetric IoU (sorted best-first = highest)
        iou_order = np.argsort(ious)[::-1]
        iou_n = [iou_names[i] for i in iou_order]
        iou_v = [ious[i] for i in iou_order]
        iou_s = [iou_stds[i] for i in iou_order]
        iou_c = [iou_colors[i] for i in iou_order]

        ax3.barh(iou_n, iou_v, xerr=iou_s, color=iou_c,
                 edgecolor='white', linewidth=0.5, capsize=3)
        ax3.set_xlabel('Volumetric IoU (higher is better)', fontsize=11)
        ax3.set_title('Volumetric IoU', fontsize=13)
        ax3.invert_yaxis()
        ax3.set_xlim(0, 1.15)

        fig.tight_layout()
        fig.savefig(os.path.join(figures_dir, 'fidelity_comparison.png'),
                    dpi=300, bbox_inches='tight')
        plt.close(fig)

    # ── Figure 3: Pareto Frontier (Compression Ratio vs Chamfer Distance) ──
    if chamfer_dists:
        fig, ax = plt.subplots(figsize=(13, 8))

        ch_ratios = np.array([all_results[m]['summary']['compression_ratio']
                              for m in chamfer_methods])
        ch_dists = np.array(chamfer_dists)

        # Plot each method
        for i, m in enumerate(chamfer_methods):
            marker = '*' if 'binary_encoder' in m else 'o'
            size = 250 if 'binary_encoder' in m else 120
            ax.scatter(ch_ratios[i], ch_dists[i],
                       c=chamfer_colors[i], s=size, marker=marker,
                       edgecolors='black', linewidths=0.8, zorder=5)

        # Compute Pareto frontier (want: high compression + low chamfer)
        # Walk from highest compression ratio down, track minimum chamfer
        sorted_idx = np.argsort(ch_ratios)
        pareto_r, pareto_c = [], []
        min_cd = float('inf')
        for idx in reversed(sorted_idx):
            if ch_dists[idx] < min_cd:
                pareto_r.append(ch_ratios[idx])
                pareto_c.append(ch_dists[idx])
                min_cd = ch_dists[idx]
        if pareto_r:
            pareto_pts = sorted(zip(pareto_r, pareto_c))
            pr, pc = zip(*pareto_pts)
            ax.plot(pr, pc, 'r--', linewidth=2, alpha=0.6, label='Pareto Frontier')

        # Labels
        _smart_labels(ax, chamfer_names, ch_ratios.tolist(), ch_dists.tolist(),
                      log_x=True)

        ax.set_xscale('log')
        ax.set_xlabel('Compression Ratio (log scale)', fontsize=12)
        ax.set_ylabel('Chamfer Distance (lower is better)', fontsize=12)
        ax.set_title('Compression vs Fidelity Tradeoff (Pareto Frontier)',
                     fontsize=14, fontweight='bold')
        ax.legend(loc='upper left', fontsize=10)
        ax.grid(True, alpha=0.2)
        fig.tight_layout()
        fig.savefig(os.path.join(figures_dir, 'pareto_frontier.png'),
                    dpi=300, bbox_inches='tight')
        plt.close(fig)

    # ── Figure 4: Fidelity vs File Size scatter ─────────────────────────
    if chamfer_dists:
        ch_sizes = [all_results[m]['summary']['avg_file_size'] / 1024
                    for m in chamfer_methods]

        fig, ax = plt.subplots(figsize=(13, 8))
        for i, m in enumerate(chamfer_methods):
            ax.scatter(ch_sizes[i], chamfer_dists[i], c=chamfer_colors[i],
                       s=160, edgecolors='black', linewidths=0.8, zorder=5)

        _smart_labels(ax, chamfer_names, ch_sizes, chamfer_dists)

        ax.set_xlabel('Average File Size (KB)', fontsize=12)
        ax.set_ylabel('Chamfer Distance (lower is better)', fontsize=12)
        ax.set_title('Fidelity vs File Size Tradeoff', fontsize=14,
                     fontweight='bold')
        ax.grid(True, alpha=0.2)
        ax.annotate('Ideal', xy=(min(ch_sizes) * 0.5, min(chamfer_dists)),
                    fontsize=11, color='green', fontweight='bold', ha='center')
        fig.tight_layout()
        fig.savefig(os.path.join(figures_dir, 'fidelity_vs_filesize.png'),
                    dpi=300, bbox_inches='tight')
        plt.close(fig)

    print(f"Saved visualizations to {figures_dir}")

    # Generate per-class analysis figures
    generate_per_class_analysis(all_results, output_dir)


def main():
    parser = argparse.ArgumentParser(
        description='Compare compression methods for ModelNet40',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Recommended: Use pre-sampled point clouds for fair comparison
    python compare_methods.py --sampled_dir data/sampled_pointclouds

    # Legacy: Sample from meshes (not recommended - IoU will be low due to random sampling)
    python compare_methods.py --original_dir data/ModelNet40
        """
    )
    parser.add_argument('--compressed_dir', type=str,
                        default='data/compressed_modelnet40',
                        help='Directory containing compressed data')
    parser.add_argument('--original_dir', type=str,
                        default='data/ModelNet40',
                        help='Directory containing original ModelNet40 (legacy mode)')
    parser.add_argument('--sampled_dir', type=str,
                        default=None,
                        help='Directory with pre-sampled point clouds (recommended for fair comparison)')
    parser.add_argument('--output_dir', type=str,
                        default='compression_comparison',
                        help='Directory for output reports and figures')
    parser.add_argument('--num_points', type=int, default=2048,
                        help='Number of points for accuracy comparison (only used in legacy mode)')

    args = parser.parse_args()

    print(f"\n{'='*80}")
    print("COMPRESSION METHODS COMPARISON")
    print(f"{'='*80}")
    print(f"Compressed data: {args.compressed_dir}")
    if args.sampled_dir:
        print(f"Pre-sampled points: {args.sampled_dir}")
    else:
        print(f"Original data: {args.original_dir}")
        print("WARNING: Using legacy mode. IoU metrics may be low due to random sampling.")
    print(f"Output: {args.output_dir}")
    print(f"{'='*80}\n")

    compare_all_methods(
        args.compressed_dir,
        args.original_dir,
        args.output_dir,
        args.num_points,
        sampled_dir=args.sampled_dir
    )


if __name__ == '__main__':
    main()
