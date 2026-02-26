"""
Visualize compression methods by comparing original vs reconstructed point clouds.

This script loads a sample mesh, compresses it with each method, decompresses it,
and displays side-by-side visualizations that you can cycle through.

Controls:
    N / Right Arrow  - Next method
    P / Left Arrow   - Previous method
    R               - Reset camera view
    Q / Escape      - Quit
"""

import os
import sys
import math
import numpy as np
import open3d as o3d
import argparse

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from encoders.binary_encoder import binary_encoder_torch, sc_encoder, sc_decoder, binary_decoder
from encoders.compression_methods import (
    COMPRESSION_METHODS, METHOD_CATEGORIES,
    decompress_binary_octree_sc, decompress_octree_sc,
    decompress_adaptive_voxel_sc, decompress_curve_sorted_points
)
from encoders.spacefilling_encoder import (
    spacefilling_encoder_torch, spacefilling_sc_encoder,
    spacefilling_sc_decoder, spacefilling_decoder
)
import torch


def normalize_points(points):
    """Normalize points to unit cube centered at origin."""
    centroid = np.mean(points, axis=0)
    points_centered = points - centroid
    max_dist = np.max(np.abs(points_centered))
    if max_dist > 0:
        points_centered = points_centered / max_dist
    return points_centered


def sample_mesh(mesh_path, num_points=2048):
    """Sample points from a mesh file."""
    mesh = o3d.io.read_triangle_mesh(mesh_path)
    if len(mesh.triangles) == 0:
        raise ValueError(f"Could not load mesh from {mesh_path}")

    pcd = mesh.sample_points_uniformly(number_of_points=num_points)
    points = np.asarray(pcd.points)
    return normalize_points(points)


def compress_with_binary_encoder(points, method='distance', slices=32):
    """Compress using binary_encoder methods."""
    min_bound = np.min(points, axis=0)
    max_bound = np.max(points, axis=0)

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
        'slices': slices,
        'method': f'binary_encoder_{method}'
    }


def decompress_binary_encoder(compressed_data):
    """Decompress binary_encoder format."""
    encoded = compressed_data['encoded']
    slices = compressed_data['slices']

    decoded_bitarr, min_bound, max_bound = sc_decoder(encoded)
    size = max_bound - min_bound
    points = binary_decoder(decoded_bitarr, slices, size, min_bound)

    return points


def compress_with_spacefilling_encoder(points, method, curve_type, slices=32):
    """Compress using space-filling curve encoder (Morton or Hilbert)."""
    min_bound = np.min(points, axis=0)
    max_bound = np.max(points, axis=0)

    pcd_tensor = torch.from_numpy(points).float()
    min_bound_tensor = torch.from_numpy(min_bound).float()
    max_bound_tensor = torch.from_numpy(max_bound).float()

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
        'slices': slices,
        'curve_type': curve_type,
        'method': f'spacefilling_{curve_type}_{method}'
    }


def decompress_spacefilling_encoder(compressed_data):
    """Decompress spacefilling encoder format back to voxel center points."""
    encoded = compressed_data['encoded']
    slices = compressed_data['slices']

    decoded_bitarr, min_bound, max_bound, curve_type = spacefilling_sc_decoder(encoded)
    size = max_bound - min_bound
    points = spacefilling_decoder(decoded_bitarr, slices, size, min_bound, curve_type)

    return points


def get_encoded_size(encoded):
    """Get size in bytes of encoded data (handles both bytes and bitarray)."""
    if isinstance(encoded, bytes):
        return len(encoded)
    else:
        return len(encoded.tobytes())


def compress_and_decompress(points, method_name, config):
    """Compress and decompress points using specified method."""
    min_bound = np.min(points, axis=0)
    max_bound = np.max(points, axis=0)

    if method_name.startswith('binary_encoder_'):
        encoder_method = method_name.replace('binary_encoder_', '')
        compressed = compress_with_binary_encoder(
            points, method=encoder_method, slices=config.get('slices', 32)
        )
        reconstructed = decompress_binary_encoder(compressed)
        compressed_size = get_encoded_size(compressed['encoded'])

    elif method_name.startswith('spacefilling_'):
        # Format: spacefilling_{curve_type}_{method}
        parts = method_name.split('_')
        curve_type = parts[1]  # 'morton' or 'hilbert'
        encoder_method = parts[2]  # 'distance' or 'approx'
        compressed = compress_with_spacefilling_encoder(
            points, method=encoder_method, curve_type=curve_type,
            slices=config.get('slices', 32)
        )
        reconstructed = decompress_spacefilling_encoder(compressed)
        compressed_size = get_encoded_size(compressed['encoded'])

    else:
        compress_fn = COMPRESSION_METHODS[method_name]
        compressed = compress_fn(points, min_bound, max_bound, **config)
        compressed_size = get_encoded_size(compressed['encoded'])

        # Decompress based on method
        if method_name == 'binary_octree_sc':
            reconstructed = decompress_binary_octree_sc(compressed)
        elif method_name == 'octree_sc':
            reconstructed = decompress_octree_sc(compressed)
        elif method_name == 'adaptive_voxel_sc':
            reconstructed = decompress_adaptive_voxel_sc(compressed)
        elif method_name == 'voxel_grid':
            reconstructed = decompress_voxel_grid(compressed)
        elif method_name == 'rle_voxel':
            reconstructed = decompress_rle_voxel(compressed)
        elif method_name == 'quantized_points':
            reconstructed = decompress_quantized_points(compressed)
        elif method_name in ('morton_points', 'hilbert_points'):
            reconstructed = decompress_curve_sorted_points(compressed)
        else:
            raise ValueError(f"Unknown method: {method_name}")

    original_size = points.nbytes
    compression_ratio = original_size / compressed_size

    return reconstructed, compressed_size, compression_ratio


def decompress_voxel_grid(compressed_data):
    """Decompress voxel_grid format."""
    from bitarray.util import sc_decode
    import struct

    encoded = compressed_data['encoded']
    resolution = compressed_data['resolution']

    decoded = sc_decode(encoded)
    header_bytes = decoded[:192].tobytes()
    bounds = struct.unpack('!6f', header_bytes)
    min_bound = np.array(bounds[:3], dtype=np.float32)
    max_bound = np.array(bounds[3:], dtype=np.float32)

    # Grid dimension = resolution (no +1)
    grid_bits = decoded[192:]
    grid_array = np.array(grid_bits.tolist()[:resolution**3]).reshape(
        resolution, resolution, resolution
    )

    size = max_bound - min_bound
    voxel_edge = size / resolution

    occupied_indices = np.argwhere(grid_array)
    # Voxel centers at (index + 0.5) * edge
    points = min_bound + (occupied_indices + 0.5) * voxel_edge

    return points


def decompress_rle_voxel(compressed_data):
    """Decompress rle_voxel format."""
    from bitarray.util import sc_decode
    import struct

    encoded = compressed_data['encoded']
    resolution = compressed_data['resolution']

    decoded = sc_decode(encoded)
    header_bytes = decoded[:192].tobytes()
    bounds = struct.unpack('!6f', header_bytes)
    min_bound = np.array(bounds[:3], dtype=np.float32)
    max_bound = np.array(bounds[3:], dtype=np.float32)

    num_runs = struct.unpack('>I', decoded[208:240].tobytes())[0]
    rle_data = decoded[240:]

    flat_grid = []
    for i in range(num_runs):
        start = i * 17
        val = rle_data[start]
        count_bits = rle_data[start + 1:start + 17]
        count = struct.unpack('>H', count_bits.tobytes())[0]
        flat_grid.extend([val] * count)

    # Grid dimension = resolution (no +1)
    expected_size = resolution ** 3
    if len(flat_grid) < expected_size:
        flat_grid.extend([0] * (expected_size - len(flat_grid)))
    flat_grid = flat_grid[:expected_size]

    grid_array = np.array(flat_grid).reshape(resolution, resolution, resolution)

    size = max_bound - min_bound
    voxel_edge = size / resolution

    occupied_indices = np.argwhere(grid_array)
    # Voxel centers at (index + 0.5) * edge
    points = min_bound + (occupied_indices + 0.5) * voxel_edge

    return points


def decompress_quantized_points(compressed_data):
    """Decompress quantized_points format."""
    from bitarray.util import sc_decode
    import struct

    encoded = compressed_data['encoded']

    decoded = sc_decode(encoded)
    header_bytes = decoded[:192].tobytes()
    bounds = struct.unpack('!6f', header_bytes)
    min_bound = np.array(bounds[:3], dtype=np.float32)
    max_bound = np.array(bounds[3:], dtype=np.float32)

    bits_config = struct.unpack('B', decoded[192:200].tobytes())[0]
    num_points = struct.unpack('>I', decoded[200:232].tobytes())[0]

    point_data = decoded[232:]
    bits_per_point = 3 * bits_config

    quantized = np.zeros((num_points, 3), dtype=np.uint32)
    for i in range(num_points):
        start = i * bits_per_point
        for j in range(3):
            coord_start = start + j * bits_config
            coord_bits = point_data[coord_start:coord_start + bits_config]
            coord_val = 0
            for bit in coord_bits:
                coord_val = (coord_val << 1) | bit
            quantized[i, j] = coord_val

    max_val = (2 ** bits_config) - 1
    size = max_bound - min_bound
    size = np.where(size == 0, 1.0, size)
    normalized = quantized / max_val
    points = min_bound + normalized * size

    return points


def compute_f_score(original, reconstructed, threshold):
    """Compute F-Score between two point clouds."""
    from scipy.spatial import cKDTree

    if len(reconstructed) == 0:
        return 0.0, 0.0, 0.0

    tree_orig = cKDTree(original)
    tree_recon = cKDTree(reconstructed)

    # Precision: % of reconstructed points within threshold of original
    dist_recon_to_orig, _ = tree_orig.query(reconstructed)
    precision = np.mean(dist_recon_to_orig <= threshold)

    # Recall: % of original points within threshold of reconstructed
    dist_orig_to_recon, _ = tree_recon.query(original)
    recall = np.mean(dist_orig_to_recon <= threshold)

    # F-Score
    if precision + recall > 0:
        f_score = 2 * precision * recall / (precision + recall)
    else:
        f_score = 0.0

    return f_score, precision, recall


def create_point_cloud(points, color):
    """Create Open3D point cloud with specified color."""
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.paint_uniform_color(color)
    return pcd


def create_text_3d(text, position, scale=0.05):
    """Create a simple text label as a small sphere (placeholder)."""
    # Open3D doesn't have built-in 3D text, so we'll print to console instead
    return None


class CompressionVisualizer:
    def __init__(self, original_points, methods_config):
        self.original_points = original_points
        self.methods_config = methods_config
        self.method_names = list(methods_config.keys())
        self.current_index = 0
        self.results = {}

        # Precompute all compressions
        print("\nCompressing with all methods...")
        for name, config in methods_config.items():
            try:
                reconstructed, size, ratio = compress_and_decompress(
                    original_points, name, config
                )

                # Compute F-Score
                threshold = 1.0 / config.get('slices', config.get('resolution', 32))
                f_score, precision, recall = compute_f_score(
                    original_points, reconstructed, threshold
                )

                self.results[name] = {
                    'reconstructed': reconstructed,
                    'compressed_size': size,
                    'compression_ratio': ratio,
                    'f_score': f_score,
                    'precision': precision,
                    'recall': recall,
                    'num_points_recon': len(reconstructed),
                    'category': METHOD_CATEGORIES.get(name, 'unknown')
                }
                print(f"  {name}: {ratio:.1f}x compression, {f_score:.1%} F-Score, "
                      f"{len(reconstructed)} points")
            except Exception as e:
                print(f"  {name}: FAILED - {e}")
                self.results[name] = None

        # Setup visualization
        self.vis = o3d.visualization.VisualizerWithKeyCallback()
        self.vis.create_window(window_name="Compression Comparison", width=1400, height=800)

        # Register key callbacks
        self.vis.register_key_callback(ord('N'), self.next_method)
        self.vis.register_key_callback(ord('P'), self.prev_method)
        self.vis.register_key_callback(ord('R'), self.reset_view)
        self.vis.register_key_callback(ord('Q'), self.quit)
        self.vis.register_key_callback(256, self.quit)  # Escape
        self.vis.register_key_callback(262, self.next_method)  # Right arrow
        self.vis.register_key_callback(263, self.prev_method)  # Left arrow

        # Create initial geometry
        self.original_pcd = create_point_cloud(original_points, [0, 0.651, 0.929])  # Blue
        self.recon_pcd = o3d.geometry.PointCloud()

        # Offset original to the left
        offset_original = original_points.copy()
        offset_original[:, 0] -= 1.5
        self.original_pcd.points = o3d.utility.Vector3dVector(offset_original)

        self.vis.add_geometry(self.original_pcd)
        self.vis.add_geometry(self.recon_pcd)

        # Add coordinate frame for reference
        coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3)
        self.vis.add_geometry(coord_frame)

        self.update_display()

    def update_display(self):
        """Update the display with current method."""
        method_name = self.method_names[self.current_index]
        result = self.results.get(method_name)

        print(f"\n{'='*70}")
        print(f"Method {self.current_index + 1}/{len(self.method_names)}: {method_name}")
        print(f"{'='*70}")

        if result is None:
            print("  Status: FAILED")
            self.recon_pcd.points = o3d.utility.Vector3dVector(np.zeros((1, 3)))
            self.recon_pcd.paint_uniform_color([1, 0, 0])  # Red for error
        else:
            print(f"  Category:          {result['category']}")
            print(f"  Compression Ratio: {result['compression_ratio']:.2f}x")
            print(f"  Compressed Size:   {result['compressed_size']:,} bytes")
            print(f"  Original Points:   {len(self.original_points):,}")
            print(f"  Reconstructed:     {result['num_points_recon']:,}")
            print(f"  F-Score:           {result['f_score']:.2%}")
            print(f"  Precision:         {result['precision']:.2%}")
            print(f"  Recall:            {result['recall']:.2%}")

            # Offset reconstructed to the right
            recon_points = result['reconstructed'].copy()
            recon_points[:, 0] += 1.5

            self.recon_pcd.points = o3d.utility.Vector3dVector(recon_points)

            # Color based on category
            if result['category'] == 'voxel':
                self.recon_pcd.paint_uniform_color([0.929, 0.49, 0])  # Orange
            else:
                self.recon_pcd.paint_uniform_color([0.467, 0.867, 0.467])  # Green

        print(f"\nControls: [N/→] Next | [P/←] Previous | [R] Reset view | [Q/Esc] Quit")
        print(f"Legend: Blue=Original | Orange=Voxel method | Green=Point method")

        self.vis.update_geometry(self.recon_pcd)
        self.vis.poll_events()
        self.vis.update_renderer()

    def next_method(self, vis):
        self.current_index = (self.current_index + 1) % len(self.method_names)
        self.update_display()
        return False

    def prev_method(self, vis):
        self.current_index = (self.current_index - 1) % len(self.method_names)
        self.update_display()
        return False

    def reset_view(self, vis):
        self.vis.reset_view_point(True)
        return False

    def quit(self, vis):
        self.vis.destroy_window()
        return True

    def run(self):
        """Run the visualization loop."""
        print("\n" + "="*70)
        print("COMPRESSION VISUALIZATION")
        print("="*70)
        print(f"Original points: {len(self.original_points):,}")
        print(f"Methods to compare: {len(self.method_names)}")
        print("\nStarting visualization...")
        print("Use keyboard controls to navigate between methods.")

        self.vis.run()


def find_sample_mesh(data_dir):
    """Find a sample mesh file to use for visualization."""
    # Try common locations
    search_paths = [
        os.path.join(data_dir, 'ModelNet40'),
        os.path.join(data_dir, 'modelnet40'),
        data_dir
    ]

    for base_path in search_paths:
        if not os.path.exists(base_path):
            continue

        # Look for any .off file
        for root, dirs, files in os.walk(base_path):
            for f in files:
                if f.endswith('.off'):
                    return os.path.join(root, f)

    return None


def main():
    parser = argparse.ArgumentParser(
        description='Visualize compression methods comparison'
    )
    parser.add_argument('--mesh', type=str, default=None,
                        help='Path to mesh file (.off, .obj, .ply)')
    parser.add_argument('--data_dir', type=str, default='data',
                        help='Data directory to search for sample mesh')
    parser.add_argument('--num_points', type=int, default=2048,
                        help='Number of points to sample from mesh')
    parser.add_argument('--slices', type=int, default=32,
                        help='Voxel grid resolution for voxel-based methods')

    args = parser.parse_args()

    # Find mesh file
    mesh_path = args.mesh
    if mesh_path is None:
        print("Searching for sample mesh...")
        mesh_path = find_sample_mesh(args.data_dir)
        if mesh_path is None:
            print("ERROR: Could not find a mesh file. Please specify with --mesh")
            return

    print(f"Using mesh: {mesh_path}")

    # Sample points from mesh
    print(f"Sampling {args.num_points} points...")
    try:
        original_points = sample_mesh(mesh_path, args.num_points)
    except Exception as e:
        print(f"ERROR: Could not load mesh: {e}")
        return

    # Derive parameters from slices (same logic as compress_dataset.py)
    slices = args.slices
    octree_depth = int(math.log2(slices))

    # Adaptive voxel: base * sub = slices
    # Pick factors that keep sub_resolution reasonable (2-8)
    for sub in [4, 2, 8]:
        if slices % sub == 0:
            adaptive_base = slices // sub
            adaptive_sub = sub
            break
    else:
        adaptive_base = slices
        adaptive_sub = 1

    # Define methods to compare — all methods used by compress_dataset.py
    methods_config = {
        # Binary encoder methods (row-major ordering)
        'binary_encoder_distance': {'slices': slices},
        'binary_encoder_approx': {'slices': slices},

        # Space-filling curve methods (Morton)
        'spacefilling_morton_approx': {'slices': slices},
        'spacefilling_morton_distance': {'slices': slices},

        # Space-filling curve methods (Hilbert)
        'spacefilling_hilbert_approx': {'slices': slices},
        'spacefilling_hilbert_distance': {'slices': slices},

        # Voxel grid methods
        'voxel_grid': {'resolution': slices},
        'rle_voxel': {'resolution': slices},

        # Octree methods — depth derived from slices
        'binary_octree_sc': {'max_depth': octree_depth},
        'octree_sc': {'max_depth': octree_depth, 'bits_per_coord': 8},

        # Adaptive voxel
        'adaptive_voxel_sc': {
            'base_resolution': adaptive_base,
            'sub_resolution': adaptive_sub,
            'density_threshold': 5,
        },

        # Point-preserving methods
        'quantized_points': {'bits': 16},
        'morton_points': {'bits_per_coord': 10},
        'hilbert_points': {'bits_per_coord': 10},
    }

    # Create and run visualizer
    visualizer = CompressionVisualizer(original_points, methods_config)
    visualizer.run()


if __name__ == '__main__':
    main()
