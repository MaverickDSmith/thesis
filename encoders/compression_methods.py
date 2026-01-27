"""
Compression methods for 3D point clouds and voxel grids.

This module implements various compression algorithms for comparing against
the binary voxelization approach. All methods save to pickle files with metadata.
"""

import numpy as np
import torch
from bitarray import bitarray
from bitarray.util import sc_encode, sc_decode
import pickle
import struct
from typing import Tuple, Dict, Any


# ============================================================================
# Helper Functions
# ============================================================================

def float_to_binary32(value):
    """Convert float to 32-bit binary representation (IEEE 754)."""
    [binary_representation] = struct.unpack('!I', struct.pack('!f', value))
    return f'{binary_representation:032b}'


def binary32_to_float(binary_str):
    """Convert 32-bit binary string back to float (IEEE 754)."""
    int_representation = int(binary_str, 2)
    [float_value] = struct.unpack('!f', struct.pack('!I', int_representation))
    return float_value


def encode_bounds(min_bound, max_bound):
    """Encode min/max bounds as binary IEEE 754 strings."""
    min_binary = [float_to_binary32(x) for x in min_bound]
    max_binary = [float_to_binary32(x) for x in max_bound]
    return min_binary, max_binary


def decode_bounds(min_binary, max_binary):
    """Decode binary IEEE 754 strings back to min/max bounds."""
    min_bound = np.array([binary32_to_float(x) for x in min_binary])
    max_bound = np.array([binary32_to_float(x) for x in max_binary])
    return min_bound, max_bound


# ============================================================================
# Octree Node Class
# ============================================================================

class OctreeNode:
    """Node for standard octree representation."""
    __slots__ = ['center', 'size', 'is_leaf', 'has_points', 'children', 'points']

    def __init__(self, center, size):
        self.center = center
        self.size = size
        self.is_leaf = True
        self.has_points = False
        self.children = None
        self.points = None


class BinaryOctreeNode:
    """Node for binary octree representation (occupancy only)."""
    __slots__ = ['is_leaf', 'is_occupied', 'children']

    def __init__(self):
        self.is_leaf = True
        self.is_occupied = False
        self.children = None


# ============================================================================
# Method 1: Standard Octree
# ============================================================================

def build_octree(points, center, size, max_depth, current_depth=0, min_points=1):
    """
    Build a standard octree from points.

    Args:
        points: (N, 3) array of points
        center: (3,) center of current node
        size: scalar size of current node
        max_depth: maximum tree depth
        current_depth: current depth in tree
        min_points: minimum points to subdivide

    Returns:
        OctreeNode root
    """
    node = OctreeNode(center, size)

    if len(points) == 0:
        node.has_points = False
        return node

    node.has_points = True

    # Stop conditions
    if current_depth >= max_depth or len(points) <= min_points:
        node.is_leaf = True
        node.points = points
        return node

    # Subdivide
    node.is_leaf = False
    node.children = []
    half_size = size / 2
    quarter_size = size / 4

    # 8 octants
    offsets = [
        np.array([-quarter_size, -quarter_size, -quarter_size]),
        np.array([quarter_size, -quarter_size, -quarter_size]),
        np.array([-quarter_size, quarter_size, -quarter_size]),
        np.array([quarter_size, quarter_size, -quarter_size]),
        np.array([-quarter_size, -quarter_size, quarter_size]),
        np.array([quarter_size, -quarter_size, quarter_size]),
        np.array([-quarter_size, quarter_size, quarter_size]),
        np.array([quarter_size, quarter_size, quarter_size]),
    ]

    for offset in offsets:
        child_center = center + offset
        # Filter points in this octant
        lower = child_center - quarter_size
        upper = child_center + quarter_size
        mask = np.all((points >= lower) & (points <= upper), axis=1)
        child_points = points[mask]

        child = build_octree(
            child_points, child_center, half_size,
            max_depth, current_depth + 1, min_points
        )
        node.children.append(child)

    return node


def octree_to_dict(node):
    """Convert octree to serializable dictionary."""
    data = {
        'center': node.center.tolist(),
        'size': float(node.size),
        'is_leaf': node.is_leaf,
        'has_points': node.has_points
    }

    if node.is_leaf and node.points is not None:
        data['points'] = node.points.tolist()

    if not node.is_leaf and node.children is not None:
        data['children'] = [octree_to_dict(child) for child in node.children]

    return data


def compress_octree(points, min_bound, max_bound, max_depth=8):
    """
    Compress points using standard octree.

    Args:
        points: (N, 3) array of points
        min_bound: (3,) minimum bounds
        max_bound: (3,) maximum bounds
        max_depth: maximum octree depth

    Returns:
        dict with compressed data and metadata
    """
    center = (min_bound + max_bound) / 2
    size = np.max(max_bound - min_bound)

    root = build_octree(points, center, size, max_depth)
    octree_dict = octree_to_dict(root)

    min_binary, max_binary = encode_bounds(min_bound, max_bound)

    return {
        'octree': octree_dict,
        'min_bound': min_binary,
        'max_bound': max_binary,
        'max_depth': max_depth,
        'num_points': len(points),
        'method': 'octree'
    }


def decompress_octree(data):
    """Decompress octree back to points (not used in comparison)."""
    # This would recursively traverse the tree and collect leaf points
    pass


# ============================================================================
# Method 2: Binary Octree
# ============================================================================

def build_binary_octree(points, center, size, max_depth, current_depth=0):
    """
    Build a binary octree (occupancy only, no point storage).

    Args:
        points: (N, 3) array of points
        center: (3,) center of current node
        size: scalar size of current node
        max_depth: maximum tree depth
        current_depth: current depth in tree

    Returns:
        BinaryOctreeNode root
    """
    node = BinaryOctreeNode()

    if len(points) == 0:
        node.is_occupied = False
        return node

    node.is_occupied = True

    # Stop at max depth
    if current_depth >= max_depth:
        node.is_leaf = True
        return node

    # Subdivide
    node.is_leaf = False
    node.children = []
    half_size = size / 2
    quarter_size = size / 4

    # 8 octants
    offsets = [
        np.array([-quarter_size, -quarter_size, -quarter_size]),
        np.array([quarter_size, -quarter_size, -quarter_size]),
        np.array([-quarter_size, quarter_size, -quarter_size]),
        np.array([quarter_size, quarter_size, -quarter_size]),
        np.array([-quarter_size, -quarter_size, quarter_size]),
        np.array([quarter_size, -quarter_size, quarter_size]),
        np.array([-quarter_size, quarter_size, quarter_size]),
        np.array([quarter_size, quarter_size, quarter_size]),
    ]

    for offset in offsets:
        child_center = center + offset
        # Filter points in this octant
        lower = child_center - quarter_size
        upper = child_center + quarter_size
        mask = np.all((points >= lower) & (points <= upper), axis=1)
        child_points = points[mask]

        child = build_binary_octree(
            child_points, child_center, half_size,
            max_depth, current_depth + 1
        )
        node.children.append(child)

    return node


def binary_octree_to_dict(node):
    """Convert binary octree to serializable dictionary."""
    data = {
        'is_leaf': node.is_leaf,
        'is_occupied': node.is_occupied
    }

    if not node.is_leaf and node.children is not None:
        data['children'] = [binary_octree_to_dict(child) for child in node.children]

    return data


def compress_binary_octree(points, min_bound, max_bound, max_depth=8):
    """
    Compress points using binary octree (occupancy only).

    Args:
        points: (N, 3) array of points
        min_bound: (3,) minimum bounds
        max_bound: (3,) maximum bounds
        max_depth: maximum octree depth

    Returns:
        dict with compressed data and metadata
    """
    center = (min_bound + max_bound) / 2
    size = np.max(max_bound - min_bound)

    root = build_binary_octree(points, center, size, max_depth)
    octree_dict = binary_octree_to_dict(root)

    min_binary, max_binary = encode_bounds(min_bound, max_bound)

    return {
        'octree': octree_dict,
        'min_bound': min_binary,
        'max_bound': max_binary,
        'max_depth': max_depth,
        'num_points': len(points),
        'method': 'binary_octree'
    }


# ============================================================================
# Method 3: Binary Octree with SC Encoding
# ============================================================================

def binary_octree_to_bitarray(node):
    """
    Convert binary octree to bitarray representation.
    Format: [is_occupied, is_leaf, [8 children if not leaf]]
    """
    bits = bitarray()

    # Encode: 1 bit for occupied, 1 bit for leaf
    bits.append(node.is_occupied)
    bits.append(node.is_leaf)

    # If not leaf and occupied, encode children
    if not node.is_leaf and node.is_occupied and node.children is not None:
        for child in node.children:
            bits.extend(binary_octree_to_bitarray(child))

    return bits


def compress_binary_octree_sc(points, min_bound, max_bound, max_depth=8):
    """
    Compress points using binary octree with SC encoding.

    Args:
        points: (N, 3) array of points
        min_bound: (3,) minimum bounds
        max_bound: (3,) maximum bounds
        max_depth: maximum octree depth

    Returns:
        dict with compressed data and metadata
    """
    center = (min_bound + max_bound) / 2
    size = np.max(max_bound - min_bound)

    root = build_binary_octree(points, center, size, max_depth)

    # Convert to bitarray
    octree_bits = binary_octree_to_bitarray(root)

    # Encode bounds as bitarray
    min_binary, max_binary = encode_bounds(min_bound, max_bound)
    bounds_bits = bitarray()
    for val in min_binary:
        bounds_bits.extend(bitarray(val))
    for val in max_binary:
        bounds_bits.extend(bitarray(val))

    # Combine and SC encode
    full_bits = bounds_bits + octree_bits
    encoded_bits = sc_encode(full_bits)

    return {
        'encoded': encoded_bits,
        'max_depth': max_depth,
        'num_points': len(points),
        'method': 'binary_octree_sc'
    }


# ============================================================================
# Method 4: Standard Voxelization (Dense Grid)
# ============================================================================

def compress_voxel_grid(points, min_bound, max_bound, resolution=32):
    """
    Compress points using standard dense voxel grid (no SC encoding).

    Args:
        points: (N, 3) array of points
        min_bound: (3,) minimum bounds
        max_bound: (3,) maximum bounds
        resolution: voxel grid resolution

    Returns:
        dict with compressed data and metadata
    """
    # Create voxel grid
    grid_size = resolution + 1
    grid = np.zeros((grid_size, grid_size, grid_size), dtype=bool)

    # Compute voxel indices
    size = max_bound - min_bound
    voxel_size = size / resolution

    indices = ((points - min_bound) / voxel_size).astype(int)
    indices = np.clip(indices, 0, resolution)

    # Mark occupied voxels
    for idx in indices:
        grid[idx[0], idx[1], idx[2]] = True

    # Convert to bitarray (no compression)
    flat_grid = grid.flatten()
    bits = bitarray(flat_grid.tolist())

    min_binary, max_binary = encode_bounds(min_bound, max_bound)

    return {
        'grid': bits,
        'min_bound': min_binary,
        'max_bound': max_binary,
        'resolution': resolution,
        'num_points': len(points),
        'num_occupied': int(np.sum(flat_grid)),
        'method': 'voxel_grid'
    }


# ============================================================================
# Method 4b: Voxelization with SC Encoding (fair comparison to binary_encoder)
# ============================================================================

def compress_voxel_grid_sc(points, min_bound, max_bound, resolution=32):
    """
    Compress points using dense voxel grid WITH SC encoding.
    This provides a fair comparison against binary_encoder methods which
    also apply SC encoding on top of a voxel grid.

    Args:
        points: (N, 3) array of points
        min_bound: (3,) minimum bounds
        max_bound: (3,) maximum bounds
        resolution: voxel grid resolution

    Returns:
        dict with compressed data and metadata
    """
    # Create voxel grid (same as voxel_grid)
    grid_size = resolution + 1
    grid = np.zeros((grid_size, grid_size, grid_size), dtype=bool)

    size = max_bound - min_bound
    voxel_size = size / resolution

    indices = ((points - min_bound) / voxel_size).astype(int)
    indices = np.clip(indices, 0, resolution)

    for idx in indices:
        grid[idx[0], idx[1], idx[2]] = True

    flat_grid = grid.flatten()
    grid_bits = bitarray(flat_grid.tolist())

    # Encode bounds as bitarray header (same as binary_encoder's sc_encoder)
    min_binary, max_binary = encode_bounds(min_bound, max_bound)
    header = bitarray()
    for val in min_binary:
        header.extend(bitarray(val))
    for val in max_binary:
        header.extend(bitarray(val))

    # Combine header + grid and apply SC encoding
    full_bits = header + grid_bits
    encoded = sc_encode(full_bits)

    return {
        'encoded': encoded,
        'resolution': resolution,
        'num_points': len(points),
        'num_occupied': int(np.sum(flat_grid)),
        'method': 'voxel_grid_sc'
    }


# ============================================================================
# Method 5: K-D Tree
# ============================================================================

class KDNode:
    """Node for K-D tree."""
    __slots__ = ['point', 'axis', 'left', 'right']

    def __init__(self, point, axis):
        self.point = point
        self.axis = axis
        self.left = None
        self.right = None


def build_kdtree(points, depth=0):
    """
    Build a K-D tree from points.

    Args:
        points: (N, 3) array of points
        depth: current depth in tree

    Returns:
        KDNode root
    """
    if len(points) == 0:
        return None

    axis = depth % 3
    points_sorted = points[points[:, axis].argsort()]
    median_idx = len(points_sorted) // 2

    node = KDNode(points_sorted[median_idx], axis)
    node.left = build_kdtree(points_sorted[:median_idx], depth + 1)
    node.right = build_kdtree(points_sorted[median_idx + 1:], depth + 1)

    return node


def kdtree_to_dict(node):
    """Convert K-D tree to serializable dictionary."""
    if node is None:
        return None

    data = {
        'point': node.point.tolist(),
        'axis': node.axis,
        'left': kdtree_to_dict(node.left),
        'right': kdtree_to_dict(node.right)
    }

    return data


def compress_kdtree(points, min_bound, max_bound):
    """
    Compress points using K-D tree.

    Args:
        points: (N, 3) array of points
        min_bound: (3,) minimum bounds
        max_bound: (3,) maximum bounds

    Returns:
        dict with compressed data and metadata
    """
    root = build_kdtree(points)
    tree_dict = kdtree_to_dict(root)

    min_binary, max_binary = encode_bounds(min_bound, max_bound)

    return {
        'kdtree': tree_dict,
        'min_bound': min_binary,
        'max_bound': max_binary,
        'num_points': len(points),
        'method': 'kdtree'
    }


# ============================================================================
# Method 6: Binary Space Partitioning (BSP)
# ============================================================================

class BSPNode:
    """Node for BSP tree."""
    __slots__ = ['plane_normal', 'plane_point', 'front', 'back', 'points']

    def __init__(self):
        self.plane_normal = None
        self.plane_point = None
        self.front = None
        self.back = None
        self.points = None


def build_bsp_tree(points, max_depth, current_depth=0, min_points=10):
    """
    Build a BSP tree from points using PCA-based splitting planes.

    Args:
        points: (N, 3) array of points
        max_depth: maximum tree depth
        current_depth: current depth in tree
        min_points: minimum points to subdivide

    Returns:
        BSPNode root
    """
    node = BSPNode()

    if len(points) <= min_points or current_depth >= max_depth:
        node.points = points
        return node

    # Find splitting plane using PCA
    centered = points - points.mean(axis=0)
    cov = np.cov(centered.T)
    eigenvalues, eigenvectors = np.linalg.eig(cov)

    # Use principal component as plane normal
    normal = eigenvectors[:, 0].real
    point = points.mean(axis=0)

    node.plane_normal = normal
    node.plane_point = point

    # Split points
    distances = (points - point) @ normal
    front_mask = distances >= 0
    back_mask = ~front_mask

    front_points = points[front_mask]
    back_points = points[back_mask]

    # Recursively build subtrees
    if len(front_points) > 0:
        node.front = build_bsp_tree(front_points, max_depth, current_depth + 1, min_points)
    if len(back_points) > 0:
        node.back = build_bsp_tree(back_points, max_depth, current_depth + 1, min_points)

    return node


def bsp_tree_to_dict(node):
    """Convert BSP tree to serializable dictionary."""
    if node is None:
        return None

    data = {}

    if node.points is not None:
        data['points'] = node.points.tolist()
    else:
        data['plane_normal'] = node.plane_normal.tolist()
        data['plane_point'] = node.plane_point.tolist()
        data['front'] = bsp_tree_to_dict(node.front)
        data['back'] = bsp_tree_to_dict(node.back)

    return data


def compress_bsp_tree(points, min_bound, max_bound, max_depth=10):
    """
    Compress points using Binary Space Partitioning.

    Args:
        points: (N, 3) array of points
        min_bound: (3,) minimum bounds
        max_bound: (3,) maximum bounds
        max_depth: maximum tree depth

    Returns:
        dict with compressed data and metadata
    """
    root = build_bsp_tree(points, max_depth)
    tree_dict = bsp_tree_to_dict(root)

    min_binary, max_binary = encode_bounds(min_bound, max_bound)

    return {
        'bsp_tree': tree_dict,
        'min_bound': min_binary,
        'max_bound': max_binary,
        'num_points': len(points),
        'max_depth': max_depth,
        'method': 'bsp_tree'
    }


# ============================================================================
# Method 7: Run-Length Encoding (RLE) on Voxel Grid
# ============================================================================

def compress_rle_voxel(points, min_bound, max_bound, resolution=32):
    """
    Compress points using voxel grid with Run-Length Encoding.

    Args:
        points: (N, 3) array of points
        min_bound: (3,) minimum bounds
        max_bound: (3,) maximum bounds
        resolution: voxel grid resolution

    Returns:
        dict with compressed data and metadata
    """
    # Create voxel grid
    grid_size = resolution + 1
    grid = np.zeros((grid_size, grid_size, grid_size), dtype=bool)

    # Compute voxel indices
    size = max_bound - min_bound
    voxel_size = size / resolution

    indices = ((points - min_bound) / voxel_size).astype(int)
    indices = np.clip(indices, 0, resolution)

    # Mark occupied voxels
    for idx in indices:
        grid[idx[0], idx[1], idx[2]] = True

    # Flatten and apply RLE
    flat_grid = grid.flatten()

    # Run-length encoding
    rle = []
    current_val = flat_grid[0]
    count = 1

    for i in range(1, len(flat_grid)):
        if flat_grid[i] == current_val:
            count += 1
        else:
            rle.append((int(current_val), count))
            current_val = flat_grid[i]
            count = 1
    rle.append((int(current_val), count))

    min_binary, max_binary = encode_bounds(min_bound, max_bound)

    return {
        'rle': rle,
        'min_bound': min_binary,
        'max_bound': max_binary,
        'resolution': resolution,
        'num_points': len(points),
        'num_occupied': int(np.sum(flat_grid)),
        'method': 'rle_voxel'
    }


# ============================================================================
# Method 8: Quantized Point Cloud (Novel)
# ============================================================================

def compress_quantized_points(points, min_bound, max_bound, bits=16):
    """
    Compress points by quantizing coordinates to lower bit depth.
    This is a novel approach that balances accuracy with compression.

    Args:
        points: (N, 3) array of points
        min_bound: (3,) minimum bounds
        max_bound: (3,) maximum bounds
        bits: number of bits per coordinate (8, 10, 12, or 16)

    Returns:
        dict with compressed data and metadata
    """
    # Normalize to [0, 1]
    size = max_bound - min_bound
    normalized = (points - min_bound) / size

    # Quantize to integer range using appropriately-sized numpy dtype
    # (pickle handles numpy arrays efficiently vs Python int lists)
    max_val = (2 ** bits) - 1
    if bits <= 8:
        dtype = np.uint8
    elif bits <= 16:
        dtype = np.int16
    else:
        dtype = np.int32
    quantized = (normalized * max_val).astype(dtype)
    quantized = np.clip(quantized, 0, max_val)

    min_binary, max_binary = encode_bounds(min_bound, max_bound)

    return {
        'quantized_points': quantized,  # numpy array, not Python list
        'min_bound': min_binary,
        'max_bound': max_binary,
        'bits': bits,
        'num_points': len(points),
        'method': 'quantized_points'
    }


# ============================================================================
# Method 9: Adaptive Voxel Grid (Novel)
# ============================================================================

def compress_adaptive_voxel(points, min_bound, max_bound, base_resolution=16, density_threshold=10):
    """
    Compress points using adaptive voxel grid (subdivide dense regions).
    Novel approach that provides higher resolution in dense areas.

    Args:
        points: (N, 3) array of points
        min_bound: (3,) minimum bounds
        max_bound: (3,) maximum bounds
        base_resolution: base grid resolution
        density_threshold: points per voxel to trigger subdivision

    Returns:
        dict with compressed data and metadata
    """
    # Create base grid
    grid_size = base_resolution + 1
    size = max_bound - min_bound
    voxel_size = size / base_resolution

    indices = ((points - min_bound) / voxel_size).astype(int)
    indices = np.clip(indices, 0, base_resolution)

    # Count points per voxel
    voxel_dict = {}
    for idx, point in zip(indices, points):
        key = tuple(idx)
        if key not in voxel_dict:
            voxel_dict[key] = []
        voxel_dict[key].append(point)

    # Adaptive structure: store voxel index + subdivision flag + optional sub-points
    adaptive_grid = []

    for voxel_idx, voxel_points in voxel_dict.items():
        if len(voxel_points) > density_threshold:
            # Subdivide: store voxel index and sub-voxel indices
            voxel_min = min_bound + np.array(voxel_idx) * voxel_size
            voxel_max = voxel_min + voxel_size

            # Sub-voxelize
            sub_res = 4
            sub_voxel_size = voxel_size / sub_res
            sub_indices = ((np.array(voxel_points) - voxel_min) / sub_voxel_size).astype(int)
            sub_indices = np.clip(sub_indices, 0, sub_res - 1)

            adaptive_grid.append({
                'voxel': voxel_idx,
                'subdivided': True,
                'sub_indices': sub_indices.tolist()
            })
        else:
            # Just mark as occupied
            adaptive_grid.append({
                'voxel': voxel_idx,
                'subdivided': False
            })

    min_binary, max_binary = encode_bounds(min_bound, max_bound)

    return {
        'adaptive_grid': adaptive_grid,
        'min_bound': min_binary,
        'max_bound': max_binary,
        'base_resolution': base_resolution,
        'density_threshold': density_threshold,
        'num_points': len(points),
        'method': 'adaptive_voxel'
    }


# ============================================================================
# Unified Compression Interface
# ============================================================================

COMPRESSION_METHODS = {
    'octree': compress_octree,
    'binary_octree': compress_binary_octree,
    'binary_octree_sc': compress_binary_octree_sc,
    'voxel_grid': compress_voxel_grid,
    'voxel_grid_sc': compress_voxel_grid_sc,
    'kdtree': compress_kdtree,
    'bsp_tree': compress_bsp_tree,
    'rle_voxel': compress_rle_voxel,
    'quantized_points': compress_quantized_points,
    'adaptive_voxel': compress_adaptive_voxel,
}


def compress_point_cloud(points, min_bound, max_bound, method, **kwargs):
    """
    Unified interface for compressing point clouds.

    Args:
        points: (N, 3) array of points
        min_bound: (3,) minimum bounds
        max_bound: (3,) maximum bounds
        method: compression method name
        **kwargs: method-specific parameters

    Returns:
        dict with compressed data and metadata
    """
    if method not in COMPRESSION_METHODS:
        raise ValueError(f"Unknown method: {method}. Available: {list(COMPRESSION_METHODS.keys())}")

    compress_fn = COMPRESSION_METHODS[method]
    return compress_fn(points, min_bound, max_bound, **kwargs)


# ============================================================================
# Decompression Functions
# ============================================================================

def decompress_to_points(compressed_data):
    """
    Decompress various formats back to point cloud for comparison.

    Returns:
        np.ndarray (N, 3) of points, or None if not implemented
    """
    method = compressed_data.get('method', '')

    try:
        if 'binary_encoder' in method:
            # Note: This is handled separately in compare_methods.py
            # using binary_encoder.sc_decoder and binary_decoder
            return None

        elif method == 'voxel_grid':
            # Decompress voxel grid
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

            # Extract occupied voxel centers
            size = max_bound - min_bound
            voxel_size = size / resolution

            occupied_indices = np.argwhere(grid_array)
            points = min_bound + (occupied_indices + 0.5) * voxel_size

            return points

        elif method == 'quantized_points':
            # Decompress quantized points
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

            # Extract occupied voxel centers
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
