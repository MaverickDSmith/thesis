"""
Space-filling curve encoder for 3D voxel grids.

Implements Morton (Z-order) and Hilbert curve linearization for voxel grids.
These curves preserve spatial locality better than row-major ordering,
meaning nearby voxels in 3D space are more likely to be nearby in the 1D representation.

This is beneficial for:
1. Better compression ratios with run-length encoding (longer runs of 0s and 1s)
2. Sequence models (Transformers, RNNs) can learn spatial relationships as sequential patterns
3. Spiking neural networks see correlated spike trains for coherent surfaces

Usage:
    from encoders.spacefilling_encoder import (
        spacefilling_encoder_torch,
        spacefilling_sc_encoder,
        spacefilling_sc_decoder,
        spacefilling_bitarray_to_tensor
    )
"""

import os
import sys
import torch
import numpy as np
from bitarray import bitarray
from bitarray.util import sc_encode, sc_decode
import struct
from functools import lru_cache

# Add parent directory to path for imports when running as script
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# =============================================================================
# Morton Code (Z-order curve) Implementation
# =============================================================================

def _part1by2(x):
    """
    Spread bits of x by inserting two 0 bits between each bit.
    Used for Morton encoding.
    Example: 0b101 -> 0b100001
    """
    x = x & 0x000003ff  # Only consider 10 bits (for up to 1024 resolution)
    x = (x ^ (x << 16)) & 0xff0000ff
    x = (x ^ (x << 8)) & 0x0300f00f
    x = (x ^ (x << 4)) & 0x030c30c3
    x = (x ^ (x << 2)) & 0x09249249
    return x


def _compact1by2(x):
    """
    Inverse of _part1by2: extract every third bit.
    Used for Morton decoding.
    """
    x = x & 0x09249249
    x = (x ^ (x >> 2)) & 0x030c30c3
    x = (x ^ (x >> 4)) & 0x0300f00f
    x = (x ^ (x >> 8)) & 0xff0000ff
    x = (x ^ (x >> 16)) & 0x000003ff
    return x


def xyz_to_morton(x, y, z):
    """Convert 3D coordinates to Morton code (Z-order)."""
    return _part1by2(x) | (_part1by2(y) << 1) | (_part1by2(z) << 2)


def morton_to_xyz(morton):
    """Convert Morton code back to 3D coordinates."""
    x = _compact1by2(morton)
    y = _compact1by2(morton >> 1)
    z = _compact1by2(morton >> 2)
    return x, y, z


def _build_morton_lut(slices):
    """
    Build lookup tables for Morton curve ordering.

    Returns:
        xyz_to_morton_idx: Array where xyz_to_morton_idx[z, y, x] = morton index
        morton_to_xyz_coords: Array of shape (slices^3, 3) mapping morton index to (x, y, z)
    """
    num_voxels = slices ** 3

    # Build morton index for each (x, y, z)
    xyz_to_morton_idx = np.zeros((slices, slices, slices), dtype=np.int32)
    morton_to_xyz_coords = np.zeros((num_voxels, 3), dtype=np.int32)

    # Generate all morton codes and sort them
    morton_codes = []
    for z in range(slices):
        for y in range(slices):
            for x in range(slices):
                morton = xyz_to_morton(x, y, z)
                morton_codes.append((morton, x, y, z))

    # Sort by morton code to get the Z-order traversal
    morton_codes.sort(key=lambda t: t[0])

    # Build the lookup tables
    for idx, (morton, x, y, z) in enumerate(morton_codes):
        xyz_to_morton_idx[z, y, x] = idx
        morton_to_xyz_coords[idx] = [x, y, z]

    return xyz_to_morton_idx, morton_to_xyz_coords


# =============================================================================
# Hilbert Curve Implementation
# =============================================================================

def _hilbert_xyz_to_d(n, x, y, z):
    """
    Convert 3D coordinates to Hilbert curve distance.

    Args:
        n: Number of cells per dimension (must be power of 2)
        x, y, z: Coordinates in range [0, n-1]

    Returns:
        d: Hilbert distance (position along curve)
    """
    rx, ry, rz = 0, 0, 0
    d = 0
    s = n // 2

    while s > 0:
        rx = 1 if (x & s) > 0 else 0
        ry = 1 if (y & s) > 0 else 0
        rz = 1 if (z & s) > 0 else 0
        d += s * s * s * ((3 * rx) ^ ry ^ (rz * 2))
        x, y, z = _hilbert_rot(s, x, y, z, rx, ry, rz)
        s //= 2

    return d


def _hilbert_d_to_xyz(n, d):
    """
    Convert Hilbert curve distance to 3D coordinates.

    NOTE: This inverse function is not fully reliable for large n values.
    The point-preserving curve compression methods (morton_points, hilbert_points)
    store quantized coordinates directly rather than relying on this inverse.

    Args:
        n: Number of cells per dimension (must be power of 2)
        d: Hilbert distance

    Returns:
        x, y, z: Coordinates
    """
    x, y, z = 0, 0, 0
    s = 1

    while s < n:
        rx = 1 & (d // (s * s * s) // 3)
        ry = 1 & ((d // (s * s * s)) ^ rx)
        rz = 1 & ((d // (s * s * s)) // 2)
        x, y, z = _hilbert_rot(s, x, y, z, rx, ry, rz)
        x += s * rx
        y += s * ry
        z += s * rz
        d %= s * s * s
        s *= 2

    return x, y, z


def _hilbert_rot(n, x, y, z, rx, ry, rz):
    """Rotate/flip coordinates for Hilbert curve."""
    if ry == 0:
        if rx == 1:
            x = n - 1 - x
            y = n - 1 - y
        if rz == 1:
            x = n - 1 - x
            z = n - 1 - z
        x, y = y, x
        if rz == 1:
            x, z = z, x
    return x, y, z


def _build_hilbert_lut(slices):
    """
    Build lookup tables for Hilbert curve ordering.

    Note: Hilbert curves work best with power-of-2 dimensions.
    For non-power-of-2, we pad conceptually but only store actual voxels.

    Returns:
        xyz_to_hilbert_idx: Array where xyz_to_hilbert_idx[z, y, x] = hilbert index
        hilbert_to_xyz_coords: Array of shape (slices^3, 3) mapping hilbert index to (x, y, z)
    """
    num_voxels = slices ** 3

    # Find next power of 2 >= slices
    n = 1
    while n < slices:
        n *= 2

    # Build hilbert distances for each (x, y, z) within slices
    xyz_to_hilbert_idx = np.zeros((slices, slices, slices), dtype=np.int32)
    hilbert_codes = []

    for z in range(slices):
        for y in range(slices):
            for x in range(slices):
                # Compute Hilbert distance in the padded space
                d = _hilbert_xyz_to_d(n, x, y, z)
                hilbert_codes.append((d, x, y, z))

    # Sort by hilbert distance
    hilbert_codes.sort(key=lambda t: t[0])

    # Build lookup tables with sequential indices
    hilbert_to_xyz_coords = np.zeros((num_voxels, 3), dtype=np.int32)

    for idx, (d, x, y, z) in enumerate(hilbert_codes):
        xyz_to_hilbert_idx[z, y, x] = idx
        hilbert_to_xyz_coords[idx] = [x, y, z]

    return xyz_to_hilbert_idx, hilbert_to_xyz_coords


# =============================================================================
# Cached LUT Generation
# =============================================================================

@lru_cache(maxsize=8)
def get_curve_luts(slices, curve_type):
    """
    Get cached lookup tables for the specified curve type.

    Args:
        slices: Grid resolution
        curve_type: 'morton' or 'hilbert'

    Returns:
        xyz_to_idx: (slices, slices, slices) array mapping (z, y, x) to curve index
        idx_to_xyz: (slices^3, 3) array mapping curve index to (x, y, z)
    """
    if curve_type == 'morton':
        return _build_morton_lut(slices)
    elif curve_type == 'hilbert':
        return _build_hilbert_lut(slices)
    else:
        raise ValueError(f"Unknown curve type: {curve_type}. Use 'morton' or 'hilbert'.")


# =============================================================================
# IEEE 754 Float Encoding (same as binary_encoder.py)
# =============================================================================

def float_to_binary32_torch(t):
    """Convert float32 tensor to a bitarray of IEEE 754 binary representations."""
    t = t.to(torch.float32).contiguous()
    raw_bytes = t.numpy().tobytes()
    num_floats = len(raw_bytes) // 4
    native_floats = struct.unpack(f'{num_floats}f', raw_bytes)
    be_bytes = struct.pack(f'!{num_floats}I',
                           *[struct.unpack('!I', struct.pack('!f', f))[0] for f in native_floats])
    result = bitarray()
    result.frombytes(be_bytes)
    return result


# =============================================================================
# Main Encoder Functions
# =============================================================================

def spacefilling_encoder_torch(
    pcd,
    slices,
    min_bound,
    max_bound,
    voxel_size,
    occupancy_threshold=1,
    method="approx",
    curve_type="morton",
    return_tensor=False,
    verbose=False,
):
    """
    Converts a point cloud to a binary voxel occupancy grid linearized with a space-filling curve.

    This function mirrors binary_encoder_torch but outputs the voxels in Morton or Hilbert order
    instead of row-major order. This improves spatial locality in the 1D representation.

    Args:
        pcd (torch.Tensor): (N, 3) input point cloud
        slices (int): Number of voxels along each axis
        min_bound (torch.Tensor): (3,) min coordinate
        max_bound (torch.Tensor): (3,) max coordinate
        voxel_size (float): Scalar multiplier for voxel query size
        occupancy_threshold (int): Minimum number of points per voxel
        method (str): "distance" or "approx" (same as binary_encoder)
        curve_type (str): "morton" or "hilbert"
        return_tensor (bool): If True, returns PyTorch BoolTensor instead of bitarray
        verbose (bool): Print debug info

    Returns:
        grid: bitarray or BoolTensor in space-filling curve order
        num_of_ones: Number of occupied voxels
        min_bound_binary: IEEE 754 encoded min bounds
        max_bound_binary: IEEE 754 encoded max bounds
    """
    device = pcd.device
    pcd = pcd.to(torch.float32)
    min_bound = min_bound.to(torch.float32).to(device)
    max_bound = max_bound.to(torch.float32).to(device)

    if verbose:
        print(f"Input Min_Bound: {min_bound}, Max_Bound: {max_bound}")
        print(f"Using {curve_type} curve linearization")

    # Voxel edge length
    voxel_edge_lengths = (max_bound - min_bound) / slices

    num_voxels = slices ** 3

    # First, compute occupancy in standard (z, y, x) order
    if method == "approx":
        # Compute voxel indices for each point
        rel_coords = (pcd - min_bound) / voxel_edge_lengths
        voxel_indices = rel_coords.floor().to(torch.int32)
        voxel_indices = torch.clamp(voxel_indices, 0, slices - 1)

        # Flat index in row-major (z, y, x) order
        flat_indices = (
            voxel_indices[:, 2] * slices * slices +
            voxel_indices[:, 1] * slices +
            voxel_indices[:, 0]
        )

        unique_indices, counts = flat_indices.unique(return_counts=True)
        mask = counts >= occupancy_threshold
        occupied_indices = unique_indices[mask]

        # Build standard-order occupancy grid
        occupied_standard = torch.zeros(num_voxels, dtype=torch.bool, device=device)
        occupied_standard[occupied_indices] = True

    elif method == "distance":
        # Import batch_distance_occupancy from binary_encoder
        try:
            from encoders.binary_encoder import batch_distance_occupancy
        except ImportError:
            from binary_encoder import batch_distance_occupancy

        # Create voxel centers in standard order
        indices = torch.arange(slices, device=device, dtype=torch.float32)
        center_offsets = indices + 0.5
        gz, gy, gx = torch.meshgrid(center_offsets, center_offsets, center_offsets, indexing="ij")
        centers = torch.stack([gx, gy, gz], dim=-1)
        centers_flat = centers.reshape(-1, 3) * voxel_edge_lengths + min_bound

        voxel_query_size = voxel_edge_lengths * voxel_size
        occupied_standard = batch_distance_occupancy(
            pcd, centers_flat, voxel_query_size, occupancy_threshold, batch_size=20000
        )
    else:
        raise ValueError("method must be 'distance' or 'approx'")

    # Reshape to 3D for curve reordering
    occupied_3d = occupied_standard.reshape(slices, slices, slices)

    # Get the space-filling curve lookup tables
    xyz_to_curve_idx, curve_to_xyz = get_curve_luts(slices, curve_type)

    # Reorder from 3D grid to space-filling curve order
    # curve_to_xyz[i] = (x, y, z) for curve position i
    # We need to gather occupied_3d[z, y, x] for each curve position
    curve_to_xyz_torch = torch.from_numpy(curve_to_xyz).to(device)

    # Index into the 3D grid
    x_coords = curve_to_xyz_torch[:, 0]
    y_coords = curve_to_xyz_torch[:, 1]
    z_coords = curve_to_xyz_torch[:, 2]

    # Gather values in curve order
    occupied_curve_order = occupied_3d[z_coords, y_coords, x_coords]

    num_of_ones = int(occupied_curve_order.sum().item())

    if return_tensor:
        grid = occupied_curve_order
    else:
        # Convert to bitarray
        occupied_cpu = occupied_curve_order.cpu()
        grid = bitarray()
        grid.pack(occupied_cpu.numpy().tobytes())

    min_bound_binary = float_to_binary32_torch(min_bound.cpu())
    max_bound_binary = float_to_binary32_torch(max_bound.cpu())

    return grid, num_of_ones, min_bound_binary, max_bound_binary


def spacefilling_sc_encoder(bitarr, min_bound_bits, max_bound_bits, curve_type):
    """
    Encodes a bitarray using sc_encode, storing curve type in header.

    Header format (200 bits total):
        - min_bound: 96 bits (3x float32)
        - max_bound: 96 bits (3x float32)
        - curve_type: 8 bits (0 = morton, 1 = hilbert)

    Args:
        bitarr: Input bitarray (in space-filling curve order)
        min_bound_bits: Min bounds as 96-bit bitarray
        max_bound_bits: Max bounds as 96-bit bitarray
        curve_type: 'morton' or 'hilbert'

    Returns:
        encoded: SC-encoded bitarray with header
    """
    # Encode curve type as 8 bits
    curve_byte = 0 if curve_type == 'morton' else 1
    curve_bits = bitarray()
    curve_bits.frombytes(bytes([curve_byte]))

    # Build header + data
    combined = min_bound_bits + max_bound_bits + curve_bits + bitarr
    encoded = sc_encode(combined)

    return encoded


def spacefilling_sc_decoder(encoded_bitarr):
    """
    Decodes a bitarray encoded with spacefilling_sc_encoder.

    Args:
        encoded_bitarr: SC-encoded bitarray

    Returns:
        decoded: Decoded voxel grid bitarray (in space-filling curve order)
        min_bound: Min bounds as numpy array
        max_bound: Max bounds as numpy array
        curve_type: 'morton' or 'hilbert'
    """
    decoded_bitarr = sc_decode(encoded_bitarr)

    # Extract header: 192 bits for bounds + 8 bits for curve type = 200 bits
    header_bytes = decoded_bitarr[:192].tobytes()
    bounds = struct.unpack('!6f', header_bytes)
    min_bound = np.array(bounds[:3], dtype=np.float32)
    max_bound = np.array(bounds[3:], dtype=np.float32)

    # Extract curve type (next 8 bits)
    curve_byte = decoded_bitarr[192:200].tobytes()[0]
    curve_type = 'morton' if curve_byte == 0 else 'hilbert'

    # Strip header
    decoded_bitarr = decoded_bitarr[200:]

    return decoded_bitarr, min_bound, max_bound, curve_type


def spacefilling_bitarray_to_tensor(decoded_bitarr, slices, curve_type):
    """
    Convert a space-filling curve ordered bitarray back to a 3D tensor.

    Args:
        decoded_bitarr: Bitarray in curve order
        slices: Grid resolution
        curve_type: 'morton' or 'hilbert'

    Returns:
        voxel_grid: Float tensor of shape (slices, slices, slices) in standard order
    """
    num_voxels = slices ** 3

    # Convert bitarray to numpy
    np_arr = np.frombuffer(decoded_bitarr.unpack(), dtype=np.uint8)

    # Get curve LUTs
    xyz_to_curve_idx, curve_to_xyz = get_curve_luts(slices, curve_type)

    # Reorder from curve order back to 3D grid
    voxel_grid = np.zeros((slices, slices, slices), dtype=np.float32)

    for curve_idx in range(num_voxels):
        x, y, z = curve_to_xyz[curve_idx]
        voxel_grid[z, y, x] = np_arr[curve_idx]

    return torch.from_numpy(voxel_grid)


def spacefilling_bitarray_to_1d_tensor(decoded_bitarr):
    """
    Convert a space-filling curve ordered bitarray to a 1D tensor.

    This preserves the curve ordering for use with sequence models.

    Args:
        decoded_bitarr: Bitarray in curve order

    Returns:
        tensor: Float tensor of shape (num_voxels,) preserving curve order
    """
    np_arr = np.frombuffer(decoded_bitarr.unpack(), dtype=np.uint8)
    return torch.from_numpy(np_arr.copy()).float()


# =============================================================================
# Decoder back to point cloud
# =============================================================================

def spacefilling_decoder(bits, slices, size, min_bound, curve_type):
    """
    Decodes a space-filling curve ordered bitarray to 3D point coordinates.

    Args:
        bits: Bitarray in curve order
        slices: Grid resolution
        size: Size of bounding box (max_bound - min_bound)
        min_bound: Minimum bounds
        curve_type: 'morton' or 'hilbert'

    Returns:
        grid_points: (N, 3) array of voxel center coordinates for occupied voxels
    """
    # Convert bitarray to numpy
    np_arr = np.frombuffer(bits.unpack(), dtype=np.uint8).astype(bool)

    # Get curve LUT
    _, curve_to_xyz = get_curve_luts(slices, curve_type)

    # Find occupied voxels in curve order
    occupied_curve_indices = np.where(np_arr)[0]

    if len(occupied_curve_indices) == 0:
        return np.empty((0, 3), dtype=np.float64)

    # Get (x, y, z) for each occupied voxel
    occupied_xyz = curve_to_xyz[occupied_curve_indices]  # (N, 3)

    # Calculate voxel edge length and centers
    voxel_edge = size / slices
    grid_points = min_bound + (occupied_xyz + 0.5) * voxel_edge

    return grid_points


# =============================================================================
# Comparison utilities
# =============================================================================

def compute_run_statistics(bitarr):
    """
    Compute run-length statistics for a bitarray.

    Returns:
        dict with:
            - num_runs: Total number of runs
            - avg_run_length: Average run length
            - max_run_length: Maximum run length
            - zero_runs: Number of runs of 0s
            - one_runs: Number of runs of 1s
    """
    if len(bitarr) == 0:
        return {'num_runs': 0, 'avg_run_length': 0, 'max_run_length': 0,
                'zero_runs': 0, 'one_runs': 0}

    runs = []
    current_val = bitarr[0]
    current_len = 1

    for i in range(1, len(bitarr)):
        if bitarr[i] == current_val:
            current_len += 1
        else:
            runs.append((current_val, current_len))
            current_val = bitarr[i]
            current_len = 1
    runs.append((current_val, current_len))

    zero_runs = sum(1 for v, l in runs if not v)
    one_runs = sum(1 for v, l in runs if v)
    run_lengths = [l for v, l in runs]

    return {
        'num_runs': len(runs),
        'avg_run_length': np.mean(run_lengths),
        'max_run_length': max(run_lengths),
        'zero_runs': zero_runs,
        'one_runs': one_runs
    }


def compare_linearizations(pcd, slices, min_bound, max_bound, voxel_size=1.0):
    """
    Compare row-major, Morton, and Hilbert linearizations for compression.

    Args:
        pcd: (N, 3) point cloud tensor
        slices: Grid resolution
        min_bound: Min bounds tensor
        max_bound: Max bounds tensor

    Returns:
        dict with compression statistics for each method
    """
    try:
        from encoders.binary_encoder import binary_encoder_torch, sc_encoder
    except ImportError:
        from binary_encoder import binary_encoder_torch, sc_encoder

    results = {}

    # Row-major (standard)
    grid_std, num_ones, min_bits, max_bits = binary_encoder_torch(
        pcd, slices, min_bound, max_bound, voxel_size, method='approx'
    )
    encoded_std = sc_encoder(grid_std, min_bits, max_bits)
    results['row_major'] = {
        'raw_bits': len(grid_std),
        'encoded_bits': len(encoded_std),
        'compression_ratio': len(grid_std) / len(encoded_std),
        'num_occupied': num_ones,
        'run_stats': compute_run_statistics(grid_std)
    }

    # Morton
    grid_morton, num_ones, min_bits, max_bits = spacefilling_encoder_torch(
        pcd, slices, min_bound, max_bound, voxel_size, method='approx', curve_type='morton'
    )
    encoded_morton = spacefilling_sc_encoder(grid_morton, min_bits, max_bits, 'morton')
    results['morton'] = {
        'raw_bits': len(grid_morton),
        'encoded_bits': len(encoded_morton),
        'compression_ratio': len(grid_morton) / len(encoded_morton),
        'num_occupied': num_ones,
        'run_stats': compute_run_statistics(grid_morton)
    }

    # Hilbert
    grid_hilbert, num_ones, min_bits, max_bits = spacefilling_encoder_torch(
        pcd, slices, min_bound, max_bound, voxel_size, method='approx', curve_type='hilbert'
    )
    encoded_hilbert = spacefilling_sc_encoder(grid_hilbert, min_bits, max_bits, 'hilbert')
    results['hilbert'] = {
        'raw_bits': len(grid_hilbert),
        'encoded_bits': len(encoded_hilbert),
        'compression_ratio': len(grid_hilbert) / len(encoded_hilbert),
        'num_occupied': num_ones,
        'run_stats': compute_run_statistics(grid_hilbert)
    }

    return results


# =============================================================================
# Test / Demo
# =============================================================================

if __name__ == "__main__":
    print("Space-Filling Curve Encoder Test")
    print("=" * 60)

    # Create a simple test point cloud (a cube)
    slices = 32
    num_points = 1000

    # Generate points in a sphere shape
    np.random.seed(42)
    theta = np.random.uniform(0, 2 * np.pi, num_points)
    phi = np.random.uniform(0, np.pi, num_points)
    r = np.random.uniform(0.3, 0.5, num_points)

    x = r * np.sin(phi) * np.cos(theta)
    y = r * np.sin(phi) * np.sin(theta)
    z = r * np.cos(phi)

    pcd = torch.tensor(np.column_stack([x, y, z]), dtype=torch.float32)
    min_bound = torch.tensor([-1.0, -1.0, -1.0])
    max_bound = torch.tensor([1.0, 1.0, 1.0])

    print(f"Test point cloud: {num_points} points")
    print(f"Grid resolution: {slices}^3 = {slices**3} voxels")
    print()

    # Compare all three linearizations
    results = compare_linearizations(pcd, slices, min_bound, max_bound)

    print("Compression Results:")
    print("-" * 60)
    for method, stats in results.items():
        print(f"\n{method.upper()}:")
        print(f"  Raw bits:         {stats['raw_bits']:,}")
        print(f"  Encoded bits:     {stats['encoded_bits']:,}")
        print(f"  Compression:      {stats['compression_ratio']:.2f}x")
        print(f"  Occupied voxels:  {stats['num_occupied']:,}")
        print(f"  Run statistics:")
        print(f"    - Num runs:     {stats['run_stats']['num_runs']:,}")
        print(f"    - Avg run len:  {stats['run_stats']['avg_run_length']:.1f}")
        print(f"    - Max run len:  {stats['run_stats']['max_run_length']:,}")

    # Test encode/decode round-trip
    print("\n" + "=" * 60)
    print("Round-trip test (Morton):")

    grid, num_ones, min_bits, max_bits = spacefilling_encoder_torch(
        pcd, slices, min_bound, max_bound, 1.0, method='approx', curve_type='morton'
    )
    encoded = spacefilling_sc_encoder(grid, min_bits, max_bits, 'morton')
    decoded, dec_min, dec_max, dec_curve = spacefilling_sc_decoder(encoded)

    print(f"  Original grid bits: {len(grid)}")
    print(f"  Decoded grid bits:  {len(decoded)}")
    print(f"  Grids match:        {grid == decoded}")
    print(f"  Curve type:         {dec_curve}")
    print(f"  Min bound:          {dec_min}")
    print(f"  Max bound:          {dec_max}")

    # Test conversion back to 3D tensor
    tensor_3d = spacefilling_bitarray_to_tensor(decoded, slices, dec_curve)
    print(f"  3D tensor shape:    {tensor_3d.shape}")
    print(f"  3D tensor sum:      {tensor_3d.sum().item():.0f} (should be {num_ones})")

    # Test 1D tensor (for sequence models)
    tensor_1d = spacefilling_bitarray_to_1d_tensor(decoded)
    print(f"  1D tensor shape:    {tensor_1d.shape}")
    print(f"  1D tensor sum:      {tensor_1d.sum().item():.0f} (should be {num_ones})")
