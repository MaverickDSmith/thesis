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

    # Vectorized octant assignment: compute which octant each point belongs to
    # octant = 4*(z>=center_z) + 2*(y>=center_y) + 1*(x>=center_x)
    above_center = points >= center  # (N, 3) bool array
    octant_indices = (above_center[:, 2].astype(np.int32) * 4 +
                      above_center[:, 1].astype(np.int32) * 2 +
                      above_center[:, 0].astype(np.int32))

    # 8 octants - use consistent ordering (Morton/Z-order style)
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

    for octant, offset in enumerate(offsets):
        child_center = center + offset

        # Use vectorized octant mask instead of bounds checking
        mask = octant_indices == octant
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

    # Vectorized octant assignment: compute which octant each point belongs to
    # octant = 4*(z>=center_z) + 2*(y>=center_y) + 1*(x>=center_x)
    above_center = points >= center  # (N, 3) bool array
    octant_indices = (above_center[:, 2].astype(np.int32) * 4 +
                      above_center[:, 1].astype(np.int32) * 2 +
                      above_center[:, 0].astype(np.int32))

    # 8 octants - use consistent ordering (Morton/Z-order style)
    # octant 0: (-,-,-), 1: (+,-,-), 2: (-,+,-), 3: (+,+,-),
    # octant 4: (-,-,+), 5: (+,-,+), 6: (-,+,+), 7: (+,+,+)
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

    for octant, offset in enumerate(offsets):
        child_center = center + offset

        # Use vectorized octant mask instead of bounds checking
        mask = octant_indices == octant
        child_points = points[mask]

        child = build_binary_octree(
            child_points, child_center, half_size,
            max_depth, current_depth + 1
        )
        node.children.append(child)

    return node


def build_binary_octree_optimized(points, min_bound, max_bound, max_depth):
    """
    Build a binary octree using optimized vectorized operations.

    This is an optimized version that:
    1. Uses vectorized octant assignment instead of per-child filtering
    2. Processes all points at each level simultaneously
    3. Avoids repeated array allocations

    The algorithm is equivalent to the recursive version but faster for large point clouds.

    Args:
        points: (N, 3) array of points
        min_bound: (3,) minimum bounds of the root
        max_bound: (3,) maximum bounds of the root
        max_depth: maximum tree depth

    Returns:
        BinaryOctreeNode root
    """
    if len(points) == 0:
        node = BinaryOctreeNode()
        node.is_occupied = False
        return node

    # Ensure bounds are valid
    size = max_bound - min_bound
    size = np.where(size == 0, 1e-10, size)  # Avoid division by zero

    # Compute Morton codes / octant indices for each point at each level
    # At each level, we need 3 bits (one per axis) to identify the octant
    # Level 0: root, Level 1: 8 children, etc.

    def build_node_recursive(point_indices, depth, node_min, node_max):
        """Recursively build octree nodes with pre-filtered point indices."""
        node = BinaryOctreeNode()

        if len(point_indices) == 0:
            node.is_occupied = False
            return node

        node.is_occupied = True

        if depth >= max_depth:
            node.is_leaf = True
            return node

        # Subdivide using vectorized octant assignment
        node.is_leaf = False
        node.children = []

        node_center = (node_min + node_max) / 2

        # Get points for this node
        node_points = points[point_indices]

        # Compute which octant each point belongs to (vectorized)
        # octant = 4*(z>=center_z) + 2*(y>=center_y) + 1*(x>=center_x)
        # But we use < for upper bound consistency
        above_center = node_points >= node_center  # (N, 3) bool array

        # Compute octant index for each point: z*4 + y*2 + x*1
        octant_indices = (above_center[:, 2].astype(np.int32) * 4 +
                          above_center[:, 1].astype(np.int32) * 2 +
                          above_center[:, 0].astype(np.int32))

        # Process each of the 8 octants
        for octant in range(8):
            # Compute child bounds based on octant index
            # octant bits: z(bit2), y(bit1), x(bit0)
            child_min = node_min.copy()
            child_max = node_max.copy()

            if octant & 1:  # x bit
                child_min[0] = node_center[0]
            else:
                child_max[0] = node_center[0]

            if octant & 2:  # y bit
                child_min[1] = node_center[1]
            else:
                child_max[1] = node_center[1]

            if octant & 4:  # z bit
                child_min[2] = node_center[2]
            else:
                child_max[2] = node_center[2]

            # Get indices of points in this octant
            child_mask = octant_indices == octant
            child_point_indices = point_indices[child_mask]

            # Recursively build child
            child = build_node_recursive(child_point_indices, depth + 1, child_min, child_max)
            node.children.append(child)

        return node

    # Start recursion from root
    root = build_node_recursive(np.arange(len(points)), 0, min_bound.copy(), max_bound.copy())
    return root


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

def binary_octree_to_bitarray_efficient(node):
    """
    Convert binary octree to efficient bitarray representation.

    Uses breadth-first encoding where each internal node stores 8 bits
    (one per child indicating occupancy). Coordinates are implicit from
    tree structure - no coordinate data stored per node.

    Format (breadth-first):
    - For each internal node: 8 bits indicating which children are occupied
    - Nodes are processed level by level
    - Leaf nodes don't store anything (their presence is implicit)
    """
    bits = bitarray()

    # Use BFS to encode the tree
    from collections import deque
    queue = deque([node])

    while queue:
        current = queue.popleft()

        # If this node is occupied and not a leaf, encode its children
        if current.is_occupied and not current.is_leaf and current.children is not None:
            # Encode 8 bits for child occupancy
            for child in current.children:
                bits.append(child.is_occupied)
                # Add occupied non-leaf children to queue for further processing
                if child.is_occupied and not child.is_leaf:
                    queue.append(child)

    return bits


def compress_binary_octree_sc(points, min_bound, max_bound, max_depth=5):
    """
    Compress points using binary octree with SC encoding.

    Resolution terminology:
    - max_depth=5 means the octree subdivides 5 times
    - This creates effective_resolution = 2^max_depth = 32 cells per axis
    - Equivalent grid_size = 32 (for octree, grid_size equals resolution)

    Uses efficient encoding where only child occupancy bits are stored.
    Coordinates are implicit from tree structure - only bounds needed for decoding.

    Args:
        points: (N, 3) array of points
        min_bound: (3,) minimum bounds
        max_bound: (3,) maximum bounds
        max_depth: maximum octree depth (effective_resolution = 2^max_depth)

    Returns:
        dict with compressed data and metadata including grid_size
    """
    # Use optimized vectorized builder for better performance
    root = build_binary_octree_optimized(points, min_bound, max_bound, max_depth)

    # Convert to efficient bitarray (only child occupancy bits)
    octree_bits = binary_octree_to_bitarray_efficient(root)

    # Encode bounds as bitarray (6 x 32-bit IEEE 754 floats = 192 bits)
    bounds_bits = bitarray()
    for val in min_bound:
        bounds_bits.extend(bitarray(float_to_binary32(val)))
    for val in max_bound:
        bounds_bits.extend(bitarray(float_to_binary32(val)))

    # Encode max_depth as 8-bit unsigned integer
    depth_bits = bitarray()
    depth_bits.frombytes(struct.pack('B', max_depth))

    # Encode root occupied flag (1 bit)
    root_bits = bitarray()
    root_bits.append(root.is_occupied)

    # Combine: bounds (192) + max_depth (8) + root_occupied (1) + octree data
    full_bits = bounds_bits + depth_bits + root_bits + octree_bits
    encoded_bits = sc_encode(full_bits)

    return {
        'encoded': encoded_bits,
        'max_depth': max_depth,
        'grid_size': 2 ** max_depth,  # Explicit: effective resolution = 2^max_depth
        'num_points': len(points),
        'method': 'binary_octree_sc'
    }


# ============================================================================
# Method 4: Standard Voxelization (Dense Grid) with SC Encoding
# ============================================================================

def compress_voxel_grid(points, min_bound, max_bound, resolution=32):
    """
    Compress points using standard dense voxel grid with SC encoding.

    Resolution terminology:
    - resolution=32 means exactly 32 voxels along each axis
    - Grid dimension = resolution (e.g., 32^3 = 32,768 voxels)
    - Voxels fully tile the bounding box with no edge shaving

    Voxel layout:
    - The bounding box [min_bound, max_bound] is divided into exactly `resolution` voxels
    - Each voxel spans: [min_bound + i * edge, min_bound + (i+1) * edge]
    - Points exactly on max_bound are assigned to the last voxel (index resolution-1)

    Args:
        points: (N, 3) array of points
        min_bound: (3,) minimum bounds
        max_bound: (3,) maximum bounds
        resolution: number of voxels along each axis (grid dimension = resolution)

    Returns:
        dict with compressed data and metadata
    """
    # Create voxel grid with exactly `resolution` voxels per axis
    grid = np.zeros((resolution, resolution, resolution), dtype=bool)

    # Compute voxel indices
    size = max_bound - min_bound
    # Protect against division by zero for degenerate bounding boxes
    size = np.where(size == 0, 1e-6, size)
    voxel_size = size / resolution

    # Compute indices and clamp to [0, resolution-1]
    # Points exactly on max_bound get index resolution, clamp to resolution-1
    indices = ((points - min_bound) / voxel_size).astype(int)
    indices = np.clip(indices, 0, resolution - 1)

    # Mark occupied voxels
    for idx in indices:
        grid[idx[0], idx[1], idx[2]] = True

    # Convert to bitarray
    flat_grid = grid.flatten()
    grid_bits = bitarray(flat_grid.tolist())

    # Encode bounds as bitarray (6 x 32-bit IEEE 754 floats = 192 bits)
    bounds_bits = bitarray()
    for val in min_bound:
        bounds_bits.extend(bitarray(float_to_binary32(val)))
    for val in max_bound:
        bounds_bits.extend(bitarray(float_to_binary32(val)))

    # Combine bounds + grid and apply SC encoding
    combined = bounds_bits + grid_bits
    encoded = sc_encode(combined)

    return {
        'encoded': encoded,
        'resolution': resolution,
        'num_points': len(points),
        'num_occupied': int(np.sum(flat_grid)),
        'method': 'voxel_grid'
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
# Method 7: Run-Length Encoding (RLE) on Voxel Grid with SC Encoding
# ============================================================================

def compress_rle_voxel(points, min_bound, max_bound, resolution=32):
    """
    Compress points using voxel grid with Run-Length Encoding and SC encoding.

    Resolution terminology:
    - resolution=32 means exactly 32 voxels along each axis
    - Grid dimension = resolution (e.g., 32^3 = 32,768 voxels)
    - Voxels fully tile the bounding box with no edge shaving

    RLE is encoded as bitarray:
    - Each run is: 1 bit for value (0 or 1), followed by variable-length count
    - Count is encoded using a simple prefix-free code:
      - Counts 1-255: 8 bits
      - Counts > 255: split into multiple runs

    Args:
        points: (N, 3) array of points
        min_bound: (3,) minimum bounds
        max_bound: (3,) maximum bounds
        resolution: number of voxels along each axis (grid dimension = resolution)

    Returns:
        dict with compressed data and metadata
    """
    # Create voxel grid with exactly `resolution` voxels per axis
    grid = np.zeros((resolution, resolution, resolution), dtype=bool)

    # Compute voxel indices
    size = max_bound - min_bound
    # Protect against division by zero for degenerate bounding boxes
    size = np.where(size == 0, 1e-6, size)
    voxel_size = size / resolution

    # Compute indices and clamp to [0, resolution-1]
    indices = ((points - min_bound) / voxel_size).astype(int)
    indices = np.clip(indices, 0, resolution - 1)

    # Mark occupied voxels
    for idx in indices:
        grid[idx[0], idx[1], idx[2]] = True

    # Flatten and compute RLE
    flat_grid = grid.flatten()

    # Run-length encoding as list of (value, count) tuples
    runs = []
    current_val = flat_grid[0]
    count = 1

    for i in range(1, len(flat_grid)):
        if flat_grid[i] == current_val:
            count += 1
        else:
            runs.append((int(current_val), count))
            current_val = flat_grid[i]
            count = 1
    runs.append((int(current_val), count))

    # Encode RLE as bitarray
    # Format: each run is 1 bit (value) + 16 bits (count, max 65535)
    # For very long runs, split into multiple
    rle_bits = bitarray()
    for val, cnt in runs:
        while cnt > 0:
            run_count = min(cnt, 65535)
            rle_bits.append(val)  # 1 bit for value
            # Encode count as 16-bit unsigned integer (big-endian)
            count_bits = bitarray()
            count_bits.frombytes(struct.pack('>H', run_count))
            rle_bits.extend(count_bits)
            cnt -= run_count

    # Store number of runs for decoding
    num_runs = len(rle_bits) // 17  # Each run is 17 bits (1 + 16)

    # Encode bounds as bitarray (6 x 32-bit IEEE 754 floats = 192 bits)
    bounds_bits = bitarray()
    for val in min_bound:
        bounds_bits.extend(bitarray(float_to_binary32(val)))
    for val in max_bound:
        bounds_bits.extend(bitarray(float_to_binary32(val)))

    # Encode resolution as 16-bit unsigned integer
    res_bits = bitarray()
    res_bits.frombytes(struct.pack('>H', resolution))

    # Encode number of runs as 32-bit unsigned integer
    num_runs_bits = bitarray()
    num_runs_bits.frombytes(struct.pack('>I', num_runs))

    # Combine: bounds (192) + resolution (16) + num_runs (32) + rle data
    combined = bounds_bits + res_bits + num_runs_bits + rle_bits
    encoded = sc_encode(combined)

    return {
        'encoded': encoded,
        'resolution': resolution,
        'num_points': len(points),
        'num_occupied': int(np.sum(flat_grid)),
        'method': 'rle_voxel'
    }


# ============================================================================
# Method 8: Quantized Point Cloud with SC Encoding
# ============================================================================

def compress_quantized_points(points, min_bound, max_bound, bits=16):
    """
    Compress points by quantizing coordinates to lower bit depth and packing as bits.
    Uses SC encoding for final compression.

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
    # Avoid division by zero
    size = np.where(size == 0, 1.0, size)
    normalized = (points - min_bound) / size

    # Quantize to integer range
    max_val = (2 ** bits) - 1
    quantized = (normalized * max_val).astype(np.uint32)
    quantized = np.clip(quantized, 0, max_val)

    # Pack quantized coordinates as bits
    # Each point has 3 coordinates, each coordinate uses 'bits' bits
    # Total bits per point = 3 * bits
    point_bits = bitarray()
    for point in quantized:
        for coord in point:
            # Convert coordinate to binary string with fixed width
            coord_bits = bitarray(format(int(coord), f'0{bits}b'))
            point_bits.extend(coord_bits)

    # Encode bounds as bitarray (6 x 32-bit IEEE 754 floats = 192 bits)
    bounds_bits = bitarray()
    for val in min_bound:
        bounds_bits.extend(bitarray(float_to_binary32(val)))
    for val in max_bound:
        bounds_bits.extend(bitarray(float_to_binary32(val)))

    # Encode bits-per-coordinate as 8-bit unsigned integer
    bits_config = bitarray()
    bits_config.frombytes(struct.pack('B', bits))

    # Encode number of points as 32-bit unsigned integer
    num_points_bits = bitarray()
    num_points_bits.frombytes(struct.pack('>I', len(points)))

    # Combine: bounds (192) + bits_config (8) + num_points (32) + point data
    combined = bounds_bits + bits_config + num_points_bits + point_bits
    encoded = sc_encode(combined)

    return {
        'encoded': encoded,
        'bits': bits,
        'num_points': len(points),
        'method': 'quantized_points'
    }


# ============================================================================
# Method 9: Morton/Hilbert Curve Point Compression (Standard approach)
# ============================================================================

def _compress_curve_sorted_points(points, min_bound, max_bound, bits_per_coord, curve_type):
    """
    Compress points using space-filling curve sorting with delta encoding.

    This is the standard approach used in real-world point cloud compression
    (Draco, G-PCC): quantize points, compute curve indices, sort by curve
    index, and delta-encode the sorted indices.

    For decoding we store the sorted quantized coordinates directly (not curve
    indices), since the 3D Hilbert inverse is complex. This matches the Draco
    approach where sorted coordinates are stored with predictive coding.

    Args:
        points: (N, 3) array of points
        min_bound: (3,) minimum bounds
        max_bound: (3,) maximum bounds
        bits_per_coord: bits per coordinate for quantization
        curve_type: 'morton' or 'hilbert'

    Returns:
        dict with compressed data and metadata
    """
    from encoders.spacefilling_encoder import xyz_to_morton
    from encoders.spacefilling_encoder import _hilbert_xyz_to_d

    # Quantize points to integer grid
    size = max_bound - min_bound
    size = np.where(size == 0, 1.0, size)
    max_val = (2 ** bits_per_coord) - 1

    normalized = (points - min_bound) / size
    normalized = np.clip(normalized, 0, 1)
    quantized = (normalized * max_val).astype(np.uint32)
    quantized = np.clip(quantized, 0, max_val)

    # Compute curve index for each point
    n_points = len(points)
    curve_indices = np.zeros(n_points, dtype=np.int64)

    if curve_type == 'morton':
        for i in range(n_points):
            curve_indices[i] = xyz_to_morton(
                int(quantized[i, 0]), int(quantized[i, 1]), int(quantized[i, 2])
            )
    else:  # hilbert
        # Hilbert requires power-of-2 grid size
        n = 1
        while n < (max_val + 1):
            n *= 2
        for i in range(n_points):
            curve_indices[i] = _hilbert_xyz_to_d(
                n, int(quantized[i, 0]), int(quantized[i, 1]), int(quantized[i, 2])
            )

    # Sort points by curve index (this is the key step — spatial locality)
    sort_order = np.argsort(curve_indices)
    sorted_quantized = quantized[sort_order]

    # Delta encode the sorted quantized coordinates per axis
    # First point is stored absolute, rest as deltas from previous point
    # Deltas can be negative, so we use signed encoding (offset by max_val)
    deltas = np.zeros_like(sorted_quantized, dtype=np.int32)
    deltas[0] = sorted_quantized[0]
    if n_points > 1:
        deltas[1:] = sorted_quantized[1:].astype(np.int32) - sorted_quantized[:-1].astype(np.int32)

    # Offset deltas to make them non-negative: delta + max_val
    # Range of deltas: [-max_val, +max_val], after offset: [0, 2*max_val]
    offset_deltas = deltas.copy()
    offset_deltas[1:] = deltas[1:] + max_val  # first row stays absolute
    delta_bits_per_val = (2 * max_val).bit_length()  # bits needed for offset deltas

    # Pack as bitarray
    point_bits = bitarray()
    # First point: 3 absolute coords at bits_per_coord each
    for coord in sorted_quantized[0]:
        point_bits.extend(bitarray(format(int(coord), f'0{bits_per_coord}b')))
    # Remaining points: 3 offset deltas at delta_bits_per_val each
    for i in range(1, n_points):
        for j in range(3):
            val = int(offset_deltas[i, j])
            point_bits.extend(bitarray(format(val, f'0{delta_bits_per_val}b')))

    # Encode header
    bounds_bits = bitarray()
    for val in min_bound:
        bounds_bits.extend(bitarray(float_to_binary32(val)))
    for val in max_bound:
        bounds_bits.extend(bitarray(float_to_binary32(val)))

    # curve_type (8 bits) + bits_per_coord (8 bits) + num_points (32 bits)
    header_bits = bitarray()
    curve_byte = 0 if curve_type == 'morton' else 1
    header_bits.frombytes(struct.pack('B', curve_byte))
    header_bits.frombytes(struct.pack('B', bits_per_coord))
    header_bits.frombytes(struct.pack('>I', n_points))

    # Combine: bounds (192) + header (48) + point data
    combined = bounds_bits + header_bits + point_bits
    encoded = sc_encode(combined)

    return {
        'encoded': encoded,
        'bits_per_coord': bits_per_coord,
        'num_points': n_points,
        'curve_type': curve_type,
        'method': f'{curve_type}_points'
    }


def compress_morton_points(points, min_bound, max_bound, bits_per_coord=10):
    """
    Compress points using Morton curve sorting with delta encoding.

    Standard point cloud compression approach: quantize → compute Morton
    codes → sort → delta encode → SC compress.

    Args:
        points: (N, 3) array of points
        min_bound: (3,) minimum bounds
        max_bound: (3,) maximum bounds
        bits_per_coord: bits per coordinate for quantization (default 10)

    Returns:
        dict with compressed data and metadata
    """
    return _compress_curve_sorted_points(
        points, min_bound, max_bound, bits_per_coord, 'morton'
    )


def compress_hilbert_points(points, min_bound, max_bound, bits_per_coord=10):
    """
    Compress points using Hilbert curve sorting with delta encoding.

    Standard point cloud compression approach: quantize → compute Hilbert
    codes → sort → delta encode → SC compress.

    Args:
        points: (N, 3) array of points
        min_bound: (3,) minimum bounds
        max_bound: (3,) maximum bounds
        bits_per_coord: bits per coordinate for quantization (default 10)

    Returns:
        dict with compressed data and metadata
    """
    return _compress_curve_sorted_points(
        points, min_bound, max_bound, bits_per_coord, 'hilbert'
    )


# ============================================================================
# Method 10: Adaptive Voxel Grid (Novel)
# ============================================================================

def compress_adaptive_voxel(points, min_bound, max_bound, base_resolution=16, density_threshold=10):
    """
    Compress points using adaptive voxel grid (subdivide dense regions).
    Novel approach that provides higher resolution in dense areas.

    Args:
        points: (N, 3) array of points
        min_bound: (3,) minimum bounds
        max_bound: (3,) maximum bounds
        base_resolution: base grid resolution (number of voxels per axis)
        density_threshold: points per voxel to trigger subdivision

    Returns:
        dict with compressed data and metadata
    """
    # Create base grid with exactly `base_resolution` voxels per axis
    size = max_bound - min_bound
    # Protect against division by zero for degenerate bounding boxes
    size = np.where(size == 0, 1e-6, size)
    voxel_size = size / base_resolution

    # Compute indices and clamp to [0, base_resolution-1]
    indices = ((points - min_bound) / voxel_size).astype(int)
    indices = np.clip(indices, 0, base_resolution - 1)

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
# Method 10: Octree with SC Encoding (stores points at leaves with quantization)
# ============================================================================

def compress_octree_sc(points, min_bound, max_bound, max_depth=8, bits_per_coord=8):
    """
    Compress points using octree with SC encoding.

    This is a point-preserving octree that stores quantized point coordinates
    at leaf nodes. Uses efficient bit-packing:
    - BFS traversal storing 8 bits per internal node (child occupancy)
    - Leaf nodes store quantized point coordinates

    Args:
        points: (N, 3) array of points
        min_bound: (3,) minimum bounds
        max_bound: (3,) maximum bounds
        max_depth: maximum octree depth
        bits_per_coord: bits for quantizing point coordinates within leaf cells

    Returns:
        dict with compressed data and metadata
    """
    center = (min_bound + max_bound) / 2
    size = np.max(max_bound - min_bound)

    # Build the octree structure and collect leaf data
    # We'll use a different approach: encode tree structure + leaf point counts + quantized points

    # First pass: build tree and collect leaf info
    leaf_data = []  # List of (leaf_center, leaf_size, points_in_leaf)

    def build_and_collect(pts, node_center, node_size, depth):
        """Build octree and collect leaf information."""
        if len(pts) == 0:
            return None

        if depth >= max_depth or len(pts) <= 1:
            # Leaf node - store points
            leaf_data.append((node_center.copy(), node_size, pts.copy()))
            return True  # Occupied leaf

        # Internal node - subdivide
        half_size = node_size / 2
        quarter_size = node_size / 4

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

        children = []
        for offset in offsets:
            child_center = node_center + offset
            lower = child_center - quarter_size
            upper = child_center + quarter_size
            mask = np.all((pts >= lower) & (pts <= upper), axis=1)
            child_pts = pts[mask]

            child_result = build_and_collect(child_pts, child_center, half_size, depth + 1)
            children.append(child_result)

        return children  # List of 8 children (None or True or list)

    tree = build_and_collect(points, center, size, 0)

    # Second pass: encode tree structure using BFS
    tree_bits = bitarray()

    from collections import deque
    if tree is None:
        # Empty tree
        tree_bits.append(0)
    elif tree is True:
        # Single leaf at root
        tree_bits.append(1)
    else:
        tree_bits.append(1)  # Root is occupied
        queue = deque([tree])

        while queue:
            node = queue.popleft()
            if isinstance(node, list):
                # Internal node - encode 8 child occupancy bits
                for child in node:
                    tree_bits.append(1 if child is not None else 0)
                # Add non-leaf children to queue
                for child in node:
                    if isinstance(child, list):
                        queue.append(child)

    # Third pass: encode leaf points
    # For each leaf, store: num_points (16 bits) + quantized coordinates
    # Quantize relative to GLOBAL bounds for simpler decoding
    point_bits = bitarray()
    max_val = (2 ** bits_per_coord) - 1
    global_size = max_bound - min_bound
    global_size = np.where(global_size == 0, 1.0, global_size)

    for leaf_center, leaf_size, leaf_pts in leaf_data:
        # Store number of points in this leaf (16 bits, max 65535)
        num_pts = min(len(leaf_pts), 65535)
        point_bits.frombytes(struct.pack('>H', num_pts))

        # Quantize points relative to GLOBAL bounds
        for pt in leaf_pts[:num_pts]:
            # Normalize to [0, 1] within global bounds
            normalized = (pt - min_bound) / global_size
            normalized = np.clip(normalized, 0, 1)
            quantized = (normalized * max_val).astype(np.uint32)

            # Pack each coordinate
            for coord in quantized:
                coord_bits = bitarray(format(int(coord), f'0{bits_per_coord}b'))
                point_bits.extend(coord_bits)

    # Encode header
    bounds_bits = bitarray()
    for val in min_bound:
        bounds_bits.extend(bitarray(float_to_binary32(val)))
    for val in max_bound:
        bounds_bits.extend(bitarray(float_to_binary32(val)))

    # max_depth (8 bits) + bits_per_coord (8 bits) + num_leaves (32 bits)
    header_bits = bitarray()
    header_bits.frombytes(struct.pack('B', max_depth))
    header_bits.frombytes(struct.pack('B', bits_per_coord))
    header_bits.frombytes(struct.pack('>I', len(leaf_data)))

    # Tree structure length (32 bits) for parsing
    tree_len_bits = bitarray()
    tree_len_bits.frombytes(struct.pack('>I', len(tree_bits)))

    # Combine all: bounds (192) + header (48) + tree_len (32) + tree + points
    combined = bounds_bits + header_bits + tree_len_bits + tree_bits + point_bits
    encoded = sc_encode(combined)

    return {
        'encoded': encoded,
        'max_depth': max_depth,
        'bits_per_coord': bits_per_coord,
        'num_points': len(points),
        'num_leaves': len(leaf_data),
        'method': 'octree_sc'
    }


# ============================================================================
# Method 11: K-D Tree with SC Encoding
# ============================================================================

def compress_kdtree_sc(points, min_bound, max_bound, bits_per_coord=16):
    """
    Compress points using K-D tree with SC encoding.

    K-D tree implicitly encodes the median split structure. We store:
    - Tree structure as bits (0=leaf, 1=internal node with left/right children)
    - For leaves: quantized point coordinates

    Since K-D tree stores one point per node, the structure is implicit
    in the traversal order. We use in-order traversal.

    Args:
        points: (N, 3) array of points
        min_bound: (3,) minimum bounds
        max_bound: (3,) maximum bounds
        bits_per_coord: bits for quantizing coordinates

    Returns:
        dict with compressed data and metadata
    """
    # For K-D tree, we can store points in sorted order per axis
    # The tree structure is implicit - each level splits on axis = depth % 3
    # We store points in pre-order traversal order

    # Quantize all points first
    size = max_bound - min_bound
    size = np.where(size == 0, 1.0, size)
    max_val = (2 ** bits_per_coord) - 1

    normalized = (points - min_bound) / size
    quantized = (normalized * max_val).astype(np.uint32)
    quantized = np.clip(quantized, 0, max_val)

    # Store points in KD-tree order (pre-order traversal)
    ordered_points = []

    def kd_order(pts_indices, depth=0):
        """Get point indices in KD-tree pre-order."""
        if len(pts_indices) == 0:
            return

        axis = depth % 3
        # Sort by current axis
        sorted_idx = pts_indices[np.argsort(quantized[pts_indices, axis])]
        median_idx = len(sorted_idx) // 2

        # Pre-order: root, left, right
        ordered_points.append(sorted_idx[median_idx])
        kd_order(sorted_idx[:median_idx], depth + 1)
        kd_order(sorted_idx[median_idx + 1:], depth + 1)

    kd_order(np.arange(len(points)))

    # Pack quantized points in KD-tree order
    point_bits = bitarray()
    for idx in ordered_points:
        for coord in quantized[idx]:
            coord_bits = bitarray(format(int(coord), f'0{bits_per_coord}b'))
            point_bits.extend(coord_bits)

    # Encode header
    bounds_bits = bitarray()
    for val in min_bound:
        bounds_bits.extend(bitarray(float_to_binary32(val)))
    for val in max_bound:
        bounds_bits.extend(bitarray(float_to_binary32(val)))

    # bits_per_coord (8 bits) + num_points (32 bits)
    header_bits = bitarray()
    header_bits.frombytes(struct.pack('B', bits_per_coord))
    header_bits.frombytes(struct.pack('>I', len(points)))

    # Combine: bounds (192) + header (40) + points
    combined = bounds_bits + header_bits + point_bits
    encoded = sc_encode(combined)

    return {
        'encoded': encoded,
        'bits': bits_per_coord,
        'num_points': len(points),
        'method': 'kdtree_sc'
    }


# ============================================================================
# Method 12: Adaptive Voxel Grid with SC Encoding
# ============================================================================

def compress_adaptive_voxel_sc(points, min_bound, max_bound, base_resolution=8,
                                sub_resolution=4, density_threshold=5):
    """
    Compress points using adaptive voxel grid with SC encoding.

    Resolution terminology:
    - base_resolution=8 means 8 base voxels per axis
    - sub_resolution=4 means dense voxels are subdivided into 4x4x4
    - effective_max_resolution = base_resolution * sub_resolution = 32
    - This matches the resolution of other voxel methods for fair comparison

    Two-level voxelization:
    - Base grid at base_resolution
    - Dense voxels subdivided to sub_resolution

    Encoding:
    - Base grid occupancy as bitarray
    - For each occupied base voxel: 1 bit (subdivided or not)
    - For subdivided voxels: sub_resolution^3 bits for sub-voxel occupancy

    Args:
        points: (N, 3) array of points
        min_bound: (3,) minimum bounds
        max_bound: (3,) maximum bounds
        base_resolution: base grid divisions (default 8)
        sub_resolution: subdivision factor for dense voxels (default 4)
        density_threshold: points per voxel to trigger subdivision

    Returns:
        dict with compressed data and metadata including grid_size
    """
    size = max_bound - min_bound
    # Protect against division by zero for degenerate bounding boxes
    size = np.where(size == 0, 1e-6, size)
    voxel_size = size / base_resolution

    # Compute base voxel indices
    indices = ((points - min_bound) / voxel_size).astype(int)
    indices = np.clip(indices, 0, base_resolution - 1)

    # Count points per base voxel
    voxel_points = {}
    for idx, point in zip(indices, points):
        key = tuple(idx)
        if key not in voxel_points:
            voxel_points[key] = []
        voxel_points[key].append(point)

    # Create base occupancy grid
    base_grid = np.zeros((base_resolution, base_resolution, base_resolution), dtype=bool)
    for key in voxel_points:
        base_grid[key] = True

    # Encode base grid
    base_bits = bitarray(base_grid.flatten().tolist())

    # For each occupied voxel, determine if subdivided and encode
    subdivision_bits = bitarray()
    sub_grid_bits = bitarray()

    # Process in same order as base grid (flattened)
    for i in range(base_resolution):
        for j in range(base_resolution):
            for k in range(base_resolution):
                key = (i, j, k)
                if key not in voxel_points:
                    continue

                pts = voxel_points[key]
                if len(pts) > density_threshold:
                    # Subdivide
                    subdivision_bits.append(1)

                    # Create sub-grid
                    voxel_min = min_bound + np.array(key) * voxel_size
                    sub_voxel_size = voxel_size / sub_resolution

                    sub_grid = np.zeros((sub_resolution, sub_resolution, sub_resolution), dtype=bool)
                    for pt in pts:
                        sub_idx = ((np.array(pt) - voxel_min) / sub_voxel_size).astype(int)
                        sub_idx = np.clip(sub_idx, 0, sub_resolution - 1)
                        sub_grid[sub_idx[0], sub_idx[1], sub_idx[2]] = True

                    sub_grid_bits.extend(bitarray(sub_grid.flatten().tolist()))
                else:
                    # Not subdivided
                    subdivision_bits.append(0)

    # Encode header
    bounds_bits = bitarray()
    for val in min_bound:
        bounds_bits.extend(bitarray(float_to_binary32(val)))
    for val in max_bound:
        bounds_bits.extend(bitarray(float_to_binary32(val)))

    # base_resolution (8 bits) + sub_resolution (8 bits) + num_occupied (32 bits)
    header_bits = bitarray()
    header_bits.frombytes(struct.pack('B', base_resolution))
    header_bits.frombytes(struct.pack('B', sub_resolution))
    header_bits.frombytes(struct.pack('>I', len(voxel_points)))

    # Combine: bounds (192) + header (48) + base_grid + subdivision flags + sub_grids
    combined = bounds_bits + header_bits + base_bits + subdivision_bits + sub_grid_bits
    encoded = sc_encode(combined)

    return {
        'encoded': encoded,
        'base_resolution': base_resolution,
        'sub_resolution': sub_resolution,
        'grid_size': base_resolution * sub_resolution,  # Effective max resolution
        'num_points': len(points),
        'num_occupied': len(voxel_points),
        'method': 'adaptive_voxel_sc'
    }


# ============================================================================
# Unified Compression Interface
# ============================================================================

# Only include efficiently-encoded methods that actually compress
# Note: kdtree_sc was removed - it's essentially quantized points in KD-tree traversal order,
# which provides no benefit over quantized_points. The KD-tree structure is not stored.
COMPRESSION_METHODS = {
    'binary_octree_sc': compress_binary_octree_sc,
    'octree_sc': compress_octree_sc,
    'voxel_grid': compress_voxel_grid,
    'rle_voxel': compress_rle_voxel,
    'quantized_points': compress_quantized_points,
    'adaptive_voxel_sc': compress_adaptive_voxel_sc,
    'morton_points': compress_morton_points,
    'hilbert_points': compress_hilbert_points,
}

# Method categories for fair comparison
# - voxel: Lossy methods that convert points to voxel occupancy grids
# - point: Methods that preserve original point coordinates (quantized)
METHOD_CATEGORIES = {
    'binary_octree_sc': 'voxel',
    'voxel_grid': 'voxel',
    'rle_voxel': 'voxel',
    'adaptive_voxel_sc': 'voxel',
    'octree_sc': 'point',
    'quantized_points': 'point',
    'morton_points': 'point',
    'hilbert_points': 'point',
    # For binary_encoder methods (handled separately in compress_dataset.py)
    'binary_encoder_distance': 'voxel',
    'binary_encoder_approx': 'voxel',
    # Space-filling curve methods (Morton and Hilbert)
    # These use space-filling curves for better spatial locality in 1D representation
    'spacefilling_morton_approx': 'voxel',
    'spacefilling_morton_distance': 'voxel',
    'spacefilling_hilbert_approx': 'voxel',
    'spacefilling_hilbert_distance': 'voxel',
}

# Legacy methods (inefficient, for reference only - not included in comparisons)
LEGACY_METHODS = {
    'octree': compress_octree,
    'binary_octree': compress_binary_octree,
    'kdtree': compress_kdtree,
    'bsp_tree': compress_bsp_tree,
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

def decompress_binary_octree_sc(compressed_data):
    """
    Decompress binary octree SC format back to points (voxel centers).

    The octree is reconstructed from the breadth-first encoded bits,
    and leaf nodes at max_depth produce voxel center points.

    The encoding format (BFS order):
    - For each internal node (depth < max_depth): 8 bits indicating child occupancy
    - Occupied children at max_depth are leaf nodes (no bits stored for them)
    - Only occupied non-leaf children are queued for further processing

    Octant ordering (Morton/Z-order, matches build_binary_octree_optimized):
    - octant = x_bit + 2*y_bit + 4*z_bit
    - octant 0: x<center, y<center, z<center
    - octant 1: x>=center, y<center, z<center
    - octant 2: x<center, y>=center, z<center
    - etc.

    Returns:
        np.ndarray (N, 3) of voxel center points
    """
    encoded = compressed_data['encoded']

    # Decode SC encoding
    decoded = sc_decode(encoded)

    # Extract bounds from header (192 bits = 6 x 32-bit floats)
    header_bytes = decoded[:192].tobytes()
    bounds = struct.unpack('!6f', header_bytes)
    min_bound = np.array(bounds[:3], dtype=np.float32)
    max_bound = np.array(bounds[3:], dtype=np.float32)

    # Extract max_depth (8 bits)
    max_depth = struct.unpack('B', decoded[192:200].tobytes())[0]

    # Extract root occupied flag (1 bit)
    root_occupied = decoded[200]

    if not root_occupied:
        return np.array([]).reshape(0, 3)

    # Extract octree data
    octree_bits = decoded[201:]

    points = []
    bit_idx = 0

    def get_child_bounds(node_min, node_max, octant):
        """
        Compute child bounds for given octant index.
        Octant ordering matches build_binary_octree_optimized:
        - octant = x_bit + 2*y_bit + 4*z_bit
        """
        node_center = (node_min + node_max) / 2
        child_min = node_min.copy()
        child_max = node_max.copy()

        # x bit (bit 0)
        if octant & 1:
            child_min[0] = node_center[0]
        else:
            child_max[0] = node_center[0]

        # y bit (bit 1)
        if octant & 2:
            child_min[1] = node_center[1]
        else:
            child_max[1] = node_center[1]

        # z bit (bit 2)
        if octant & 4:
            child_min[2] = node_center[2]
        else:
            child_max[2] = node_center[2]

        return child_min, child_max

    # BFS queue: (node_min, node_max, depth)
    # The queue ordering must match the encoder: we process nodes level by level,
    # and within each level, we add children in octant order (0-7)
    from collections import deque
    queue = deque([(min_bound.copy(), max_bound.copy(), 0)])

    while queue:
        node_min, node_max, depth = queue.popleft()

        # At max_depth, this node is a leaf - but we shouldn't reach here
        # because leaves are handled when their parent reads child occupancy
        if depth >= max_depth:
            # This case shouldn't happen with correct encoding, but handle it
            node_center = (node_min + node_max) / 2
            points.append(node_center)
            continue

        # Read 8 bits for child occupancy
        if bit_idx + 8 > len(octree_bits):
            break

        child_occupancy = [octree_bits[bit_idx + i] for i in range(8)]
        bit_idx += 8

        # Process children in order - must match encoding order (0-7)
        for octant, occupied in enumerate(child_occupancy):
            if occupied:
                child_min, child_max = get_child_bounds(node_min, node_max, octant)
                child_depth = depth + 1

                if child_depth >= max_depth:
                    # Child is a leaf at max_depth - add its center as a point
                    child_center = (child_min + child_max) / 2
                    points.append(child_center)
                else:
                    # Child is an internal node - add to queue for BFS processing
                    # The encoder queued occupied non-leaf children in this same order
                    queue.append((child_min, child_max, child_depth))

    if len(points) == 0:
        return np.array([]).reshape(0, 3)

    return np.array(points)


def decompress_octree(compressed_data):
    """
    Decompress standard octree back to points.

    For leaf nodes with stored points, returns those points.
    For leaf nodes without points, returns the node center.

    Returns:
        np.ndarray (N, 3) of points
    """
    octree_dict = compressed_data['octree']
    min_bound, max_bound = decode_bounds(
        compressed_data['min_bound'],
        compressed_data['max_bound']
    )

    points = []

    def traverse(node_dict):
        if node_dict.get('points') is not None:
            # Leaf with stored points
            points.extend(node_dict['points'])
        elif node_dict.get('children') is not None:
            # Internal node - traverse children
            for child in node_dict['children']:
                traverse(child)
        elif node_dict.get('has_points', False):
            # Leaf without points but marked as having points - use center
            points.append(node_dict['center'])

    traverse(octree_dict)

    if len(points) == 0:
        return np.array([]).reshape(0, 3)

    return np.array(points)


def decompress_binary_octree(compressed_data):
    """
    Decompress binary octree (dict format) back to voxel centers.

    Returns:
        np.ndarray (N, 3) of voxel center points
    """
    octree_dict = compressed_data['octree']
    min_bound, max_bound = decode_bounds(
        compressed_data['min_bound'],
        compressed_data['max_bound']
    )
    max_depth = compressed_data['max_depth']

    center = (min_bound + max_bound) / 2
    size = np.max(max_bound - min_bound)

    points = []

    def traverse(node_dict, node_center, node_size, depth):
        if not node_dict.get('is_occupied', False):
            return

        if node_dict.get('is_leaf', True) or depth >= max_depth:
            # Leaf node - add center as point
            points.append(node_center)
            return

        # Internal node - traverse children
        if node_dict.get('children') is not None:
            half_size = node_size / 2
            quarter_size = node_size / 4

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

            for i, child in enumerate(node_dict['children']):
                child_center = node_center + offsets[i]
                traverse(child, child_center, half_size, depth + 1)

    traverse(octree_dict, center, size, 0)

    if len(points) == 0:
        return np.array([]).reshape(0, 3)

    return np.array(points)


def decompress_kdtree(compressed_data):
    """
    Decompress K-D tree back to points.

    K-D tree stores actual point coordinates at each node,
    so we just collect all points from the tree.

    Returns:
        np.ndarray (N, 3) of points
    """
    tree_dict = compressed_data['kdtree']

    points = []

    def traverse(node_dict):
        if node_dict is None:
            return
        # Each node stores a point
        if 'point' in node_dict:
            points.append(node_dict['point'])
        # Traverse children
        if node_dict.get('left') is not None:
            traverse(node_dict['left'])
        if node_dict.get('right') is not None:
            traverse(node_dict['right'])

    traverse(tree_dict)

    if len(points) == 0:
        return np.array([]).reshape(0, 3)

    return np.array(points)


def decompress_bsp_tree(compressed_data):
    """
    Decompress BSP tree back to points.

    BSP tree stores points at leaf nodes.

    Returns:
        np.ndarray (N, 3) of points
    """
    tree_dict = compressed_data['bsp_tree']

    points = []

    def traverse(node_dict):
        if node_dict is None:
            return
        # Leaf node has points
        if 'points' in node_dict:
            points.extend(node_dict['points'])
        else:
            # Internal node - traverse children
            if node_dict.get('front') is not None:
                traverse(node_dict['front'])
            if node_dict.get('back') is not None:
                traverse(node_dict['back'])

    traverse(tree_dict)

    if len(points) == 0:
        return np.array([]).reshape(0, 3)

    return np.array(points)


def decompress_adaptive_voxel(compressed_data):
    """
    Decompress adaptive voxel grid back to points (voxel centers).

    For non-subdivided voxels, returns the voxel center.
    For subdivided voxels, returns sub-voxel centers.

    Returns:
        np.ndarray (N, 3) of voxel center points
    """
    adaptive_grid = compressed_data['adaptive_grid']
    min_bound, max_bound = decode_bounds(
        compressed_data['min_bound'],
        compressed_data['max_bound']
    )
    base_resolution = compressed_data['base_resolution']

    size = max_bound - min_bound
    voxel_size = size / base_resolution

    points = []

    for entry in adaptive_grid:
        voxel_idx = np.array(entry['voxel'])
        voxel_min = min_bound + voxel_idx * voxel_size

        if entry.get('subdivided', False):
            # Subdivided voxel - reconstruct sub-voxel centers
            sub_res = 4
            sub_voxel_size = voxel_size / sub_res
            sub_indices = np.array(entry['sub_indices'])

            # Get unique sub-voxel indices
            unique_sub = np.unique(sub_indices, axis=0)
            for sub_idx in unique_sub:
                sub_center = voxel_min + (sub_idx + 0.5) * sub_voxel_size
                points.append(sub_center)
        else:
            # Non-subdivided - use voxel center
            voxel_center = voxel_min + voxel_size / 2
            points.append(voxel_center)

    if len(points) == 0:
        return np.array([]).reshape(0, 3)

    return np.array(points)


def decompress_octree_sc(compressed_data):
    """
    Decompress octree SC format back to points.

    Reconstructs points from quantized coordinates stored at leaf nodes.

    Returns:
        np.ndarray (N, 3) of points
    """
    encoded = compressed_data['encoded']

    # Decode SC encoding
    decoded = sc_decode(encoded)

    # Extract bounds (192 bits)
    header_bytes = decoded[:192].tobytes()
    bounds = struct.unpack('!6f', header_bytes)
    min_bound = np.array(bounds[:3], dtype=np.float32)
    max_bound = np.array(bounds[3:], dtype=np.float32)

    # Extract header: max_depth (8) + bits_per_coord (8) + num_leaves (32) + tree_len (32)
    max_depth = struct.unpack('B', decoded[192:200].tobytes())[0]
    bits_per_coord = struct.unpack('B', decoded[200:208].tobytes())[0]
    num_leaves = struct.unpack('>I', decoded[208:240].tobytes())[0]
    tree_len = struct.unpack('>I', decoded[240:272].tobytes())[0]

    # Extract tree bits and point bits
    tree_bits = decoded[272:272 + tree_len]
    point_bits = decoded[272 + tree_len:]

    # Decode points from leaves
    # Each leaf has: num_points (16 bits) + quantized coords (bits_per_coord * 3 per point)
    points = []
    max_val = (2 ** bits_per_coord) - 1
    size = max_bound - min_bound
    size = np.where(size == 0, 1.0, size)

    bit_idx = 0
    for _ in range(num_leaves):
        # Read num_points (16 bits)
        if bit_idx + 16 > len(point_bits):
            break
        num_pts_bytes = point_bits[bit_idx:bit_idx + 16].tobytes()
        num_pts = struct.unpack('>H', num_pts_bytes)[0]
        bit_idx += 16

        # Read quantized points
        for _ in range(num_pts):
            coords = []
            for _ in range(3):
                if bit_idx + bits_per_coord > len(point_bits):
                    break
                coord_bits = point_bits[bit_idx:bit_idx + bits_per_coord]
                coord_val = 0
                for bit in coord_bits:
                    coord_val = (coord_val << 1) | bit
                coords.append(coord_val)
                bit_idx += bits_per_coord

            if len(coords) == 3:
                # Dequantize - note: this is approximate as we lost leaf cell info
                # We dequantize relative to global bounds
                normalized = np.array(coords) / max_val
                point = min_bound + normalized * size
                points.append(point)

    if len(points) == 0:
        return np.array([]).reshape(0, 3)

    return np.array(points)


def decompress_curve_sorted_points(compressed_data):
    """
    Decompress Morton/Hilbert curve sorted points back to point cloud.

    Reverses the curve-sorting compression:
    1. SC decode → extract header
    2. Read first point (absolute quantized coords)
    3. Read remaining points as offset deltas, reconstruct quantized coords
    4. Dequantize to original coordinate space

    Returns:
        np.ndarray (N, 3) of points
    """
    encoded = compressed_data['encoded']

    # Decode SC encoding
    decoded = sc_decode(encoded)

    # Extract bounds (192 bits)
    header_bytes = decoded[:192].tobytes()
    bounds = struct.unpack('!6f', header_bytes)
    min_bound = np.array(bounds[:3], dtype=np.float32)
    max_bound = np.array(bounds[3:], dtype=np.float32)

    # Extract header: curve_type (8) + bits_per_coord (8) + num_points (32)
    bits_per_coord = struct.unpack('B', decoded[200:208].tobytes())[0]
    num_points = struct.unpack('>I', decoded[208:240].tobytes())[0]

    max_val = (2 ** bits_per_coord) - 1
    delta_bits_per_val = (2 * max_val).bit_length()

    # Extract point data
    point_data = decoded[240:]

    def read_bits(start, width):
        """Read an integer from bitarray at given position."""
        val = 0
        for bit in point_data[start:start + width]:
            val = (val << 1) | bit
        return val

    # Read first point (absolute)
    quantized = np.zeros((num_points, 3), dtype=np.int32)
    bit_idx = 0
    for j in range(3):
        quantized[0, j] = read_bits(bit_idx, bits_per_coord)
        bit_idx += bits_per_coord

    # Read remaining points (offset deltas)
    for i in range(1, num_points):
        for j in range(3):
            if bit_idx + delta_bits_per_val > len(point_data):
                break
            offset_delta = read_bits(bit_idx, delta_bits_per_val)
            # Remove offset: actual_delta = offset_delta - max_val
            quantized[i, j] = quantized[i - 1, j] + (offset_delta - max_val)
            bit_idx += delta_bits_per_val

    # Dequantize
    size = max_bound - min_bound
    size = np.where(size == 0, 1.0, size)
    normalized = quantized.astype(np.float64) / max_val
    points = min_bound + normalized * size

    return points


def decompress_kdtree_sc(compressed_data):
    """
    Decompress K-D tree SC format back to points.

    Points are stored in KD-tree pre-order traversal, quantized.

    Returns:
        np.ndarray (N, 3) of points
    """
    encoded = compressed_data['encoded']

    # Decode SC encoding
    decoded = sc_decode(encoded)

    # Extract bounds (192 bits)
    header_bytes = decoded[:192].tobytes()
    bounds = struct.unpack('!6f', header_bytes)
    min_bound = np.array(bounds[:3], dtype=np.float32)
    max_bound = np.array(bounds[3:], dtype=np.float32)

    # Extract header: bits_per_coord (8) + num_points (32)
    bits_per_coord = struct.unpack('B', decoded[192:200].tobytes())[0]
    num_points = struct.unpack('>I', decoded[200:232].tobytes())[0]

    # Extract point data
    point_data = decoded[232:]

    # Decode points
    max_val = (2 ** bits_per_coord) - 1
    size = max_bound - min_bound
    size = np.where(size == 0, 1.0, size)

    points = []
    bits_per_point = 3 * bits_per_coord

    for i in range(num_points):
        start = i * bits_per_point
        if start + bits_per_point > len(point_data):
            break

        coords = []
        for j in range(3):
            coord_start = start + j * bits_per_coord
            coord_bits = point_data[coord_start:coord_start + bits_per_coord]
            coord_val = 0
            for bit in coord_bits:
                coord_val = (coord_val << 1) | bit
            coords.append(coord_val)

        # Dequantize
        normalized = np.array(coords) / max_val
        point = min_bound + normalized * size
        points.append(point)

    if len(points) == 0:
        return np.array([]).reshape(0, 3)

    return np.array(points)


def decompress_adaptive_voxel_sc(compressed_data):
    """
    Decompress adaptive voxel SC format back to voxel centers.

    Returns:
        np.ndarray (N, 3) of voxel center points
    """
    encoded = compressed_data['encoded']

    # Decode SC encoding
    decoded = sc_decode(encoded)

    # Extract bounds (192 bits)
    header_bytes = decoded[:192].tobytes()
    bounds = struct.unpack('!6f', header_bytes)
    min_bound = np.array(bounds[:3], dtype=np.float32)
    max_bound = np.array(bounds[3:], dtype=np.float32)

    # Extract header: base_resolution (8) + sub_resolution (8) + num_occupied (32)
    base_resolution = struct.unpack('B', decoded[192:200].tobytes())[0]
    sub_resolution = struct.unpack('B', decoded[200:208].tobytes())[0]
    num_occupied = struct.unpack('>I', decoded[208:240].tobytes())[0]

    # Extract base grid
    base_grid_size = base_resolution ** 3
    base_grid_bits = decoded[240:240 + base_grid_size]
    base_grid = np.array(base_grid_bits.tolist()).reshape(
        base_resolution, base_resolution, base_resolution
    )

    # Extract subdivision flags and sub-grids
    subdivision_bits = decoded[240 + base_grid_size:240 + base_grid_size + num_occupied]
    sub_grid_start = 240 + base_grid_size + num_occupied

    size = max_bound - min_bound
    voxel_size = size / base_resolution
    sub_voxel_size = voxel_size / sub_resolution
    sub_grid_size = sub_resolution ** 3

    points = []
    sub_grid_idx = 0
    occ_idx = 0

    # Process in same order as encoding (flattened base grid)
    for i in range(base_resolution):
        for j in range(base_resolution):
            for k in range(base_resolution):
                if not base_grid[i, j, k]:
                    continue

                voxel_min = min_bound + np.array([i, j, k]) * voxel_size
                voxel_center = voxel_min + voxel_size / 2

                if occ_idx < len(subdivision_bits) and subdivision_bits[occ_idx]:
                    # Subdivided - extract sub-grid
                    sub_start = sub_grid_start + sub_grid_idx * sub_grid_size
                    sub_end = sub_start + sub_grid_size

                    if sub_end <= len(decoded):
                        sub_bits = decoded[sub_start:sub_end]
                        sub_grid = np.array(sub_bits.tolist()).reshape(
                            sub_resolution, sub_resolution, sub_resolution
                        )

                        # Add centers of occupied sub-voxels
                        for si in range(sub_resolution):
                            for sj in range(sub_resolution):
                                for sk in range(sub_resolution):
                                    if sub_grid[si, sj, sk]:
                                        sub_center = voxel_min + (np.array([si, sj, sk]) + 0.5) * sub_voxel_size
                                        points.append(sub_center)

                    sub_grid_idx += 1
                else:
                    # Not subdivided - use voxel center
                    points.append(voxel_center)

                occ_idx += 1

    if len(points) == 0:
        return np.array([]).reshape(0, 3)

    return np.array(points)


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

        elif method == 'binary_octree_sc':
            return decompress_binary_octree_sc(compressed_data)

        elif method == 'octree_sc':
            return decompress_octree_sc(compressed_data)

        elif method == 'kdtree_sc':
            return decompress_kdtree_sc(compressed_data)

        elif method == 'adaptive_voxel_sc':
            return decompress_adaptive_voxel_sc(compressed_data)

        elif method in ('morton_points', 'hilbert_points'):
            return decompress_curve_sorted_points(compressed_data)

        # Legacy methods (kept for backwards compatibility)
        elif method == 'binary_octree':
            return decompress_binary_octree(compressed_data)

        elif method == 'octree':
            return decompress_octree(compressed_data)

        elif method == 'kdtree':
            return decompress_kdtree(compressed_data)

        elif method == 'bsp_tree':
            return decompress_bsp_tree(compressed_data)

        elif method == 'adaptive_voxel':
            return decompress_adaptive_voxel(compressed_data)

        elif method == 'voxel_grid':
            # Decompress voxel grid (SC encoded format)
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

        else:
            # For tree-based methods, we can't easily reconstruct points
            # without implementing full decompression
            return None

    except Exception as e:
        return None
