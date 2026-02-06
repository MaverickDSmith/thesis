import torch
from bitarray import bitarray
from bitarray.util import sc_encode, sc_decode
import numpy as np
import struct

def float_to_binary32_torch(t: torch.Tensor) -> bitarray:
    """
    Convert float32 tensor to a bitarray of IEEE 754 binary representations.
    Args:
        t: torch.Tensor of shape (N,) with dtype=torch.float32 or convertible
    Returns:
        bitarray containing the concatenated 32-bit IEEE 754 representations
    """
    t = t.to(torch.float32).contiguous()
    # Get raw bytes directly from the tensor's memory (native byte order)
    raw_bytes = t.numpy().tobytes()
    # Convert to network byte order (big-endian) for each float32
    # struct: unpack as native floats, repack as big-endian unsigned ints
    num_floats = len(raw_bytes) // 4
    native_floats = struct.unpack(f'{num_floats}f', raw_bytes)
    be_bytes = struct.pack(f'!{num_floats}I',
                           *[struct.unpack('!I', struct.pack('!f', f))[0] for f in native_floats])
    result = bitarray()
    result.frombytes(be_bytes)
    return result

# Convert float to 32-bit binary representation (IEEE 754 binary representation)
def float_to_binary32(value):
    [binary_representation] = struct.unpack('!I', struct.pack('!f', value))
    return f'{binary_representation:032b}'

# Convert 32-bit binary string back to float (IEEE 754 binary representation)
def binary32_to_float(binary_str):
    # Convert binary string to an integer
    int_representation = int(binary_str, 2)
    # Pack the integer as a 32-bit binary and unpack it as a float
    [float_value] = struct.unpack('!f', struct.pack('!I', int_representation))
    return float_value

def batch_distance_occupancy(pcd, centers_flat, voxel_size, occupancy_threshold, batch_size=10000):
    """
    Check occupancy of voxels by counting points inside axis-aligned bounding boxes.
    """
    device = pcd.device
    num_voxels = centers_flat.shape[0]
    voxel_size = voxel_size.to(device)

    half_size = voxel_size / 2
    occupied = torch.zeros(num_voxels, dtype=torch.bool, device=device)

    for start_idx in range(0, num_voxels, batch_size):
        end_idx = min(start_idx + batch_size, num_voxels)
        centers_batch = centers_flat[start_idx:end_idx]  # (B, 3)

        pcd_exp = pcd.unsqueeze(1)          # (N, 1, 3)
        centers_exp = centers_batch.unsqueeze(0)  # (1, B, 3)

        lower_bounds = centers_exp - half_size  # (1, B, 3)
        upper_bounds = centers_exp + half_size  # (1, B, 3)

        inside_mask = (pcd_exp >= lower_bounds) & (pcd_exp <= upper_bounds)  # (N, B, 3)
        inside_voxel = inside_mask.all(dim=2)  # (N, B)
        counts = inside_voxel.sum(dim=0)       # (B,)

        occupied[start_idx:end_idx] = counts >= occupancy_threshold

    return occupied


def binary_encoder_torch(
    pcd: torch.Tensor,
    slices: int,
    min_bound: torch.Tensor,
    max_bound: torch.Tensor,
    voxel_size: float,
    occupancy_threshold: int = 1,
    method: str = "distance",  # "distance" or "approx"
    return_tensor: bool = False,
    verbose: bool = False,
):
    """
    Converts a point cloud to a binary voxel occupancy grid.

    Resolution terminology:
    - slices=32 means exactly 32 voxels along each axis
    - Grid dimension = slices (e.g., 32^3 = 32,768 voxels for slices=32)
    - Voxels fully tile the bounding box with no edge shaving

    Voxel layout:
    - The bounding box [min_bound, max_bound] is divided into exactly `slices` voxels
    - Voxel centers are at: min_bound + (i + 0.5) * voxel_edge_length for i in [0, slices-1]
    - Each voxel spans: [min_bound + i * edge, min_bound + (i+1) * edge]
    - Points exactly on max_bound are assigned to the last voxel (index slices-1)

    Args:
        pcd (torch.Tensor): (N, 3) input point cloud
        slices (int): number of voxels along each axis (grid dimension = slices)
        min_bound (torch.Tensor): (3,) min coordinate
        max_bound (torch.Tensor): (3,) max coordinate
        voxel_size (float or torch.Tensor): scalar multiplier for voxel query size
        occupancy_threshold (int): minimum number of points per voxel
        method (str): "distance" or "approx"
        return_tensor (bool): if True, returns a PyTorch BoolTensor instead of bitarray
    """

    device = pcd.device
    pcd = pcd.to(torch.float32)
    min_bound = min_bound.to(torch.float32).to(device)
    max_bound = max_bound.to(torch.float32).to(device)

    if verbose:
        print(f"Input Min_Bound: {min_bound}, Max_Bound: {max_bound}")

    # Voxel edge length: divide bounding box into exactly `slices` voxels
    voxel_edge_lengths = (max_bound - min_bound) / slices

    # Create voxel center coordinates
    # For slices=32: indices 0, 1, ..., 31, centers at 0.5, 1.5, ..., 31.5 (in index space)
    indices = torch.arange(slices, device=device, dtype=torch.float32)
    center_offsets = indices + 0.5  # Center of each voxel in index space

    # Create 3D grid of voxel centers
    gz, gy, gx = torch.meshgrid(center_offsets, center_offsets, center_offsets, indexing="ij")
    centers = torch.stack([gx, gy, gz], dim=-1)
    centers_flat = centers.reshape(-1, 3) * voxel_edge_lengths + min_bound

    # Voxel query size (for distance method): can be scaled by voxel_size parameter
    voxel_query_size = voxel_edge_lengths * voxel_size

    num_voxels = centers_flat.shape[0]  # slices^3

    if method == "distance":
        occupied = batch_distance_occupancy(
            pcd, centers_flat, voxel_query_size, occupancy_threshold, batch_size=20000
        )

    elif method == "approx":
        # Compute relative position in [0, slices] range
        rel_coords = (pcd - min_bound) / voxel_edge_lengths
        # Floor to get voxel index, clamp to [0, slices-1]
        # Points exactly on max_bound get index slices, clamp to slices-1
        voxel_indices = rel_coords.floor().to(torch.int32)
        voxel_indices = torch.clamp(voxel_indices, 0, slices - 1)

        # Flatten indices for slices^3 grid
        flat_indices = (
            voxel_indices[:, 2] * slices * slices +
            voxel_indices[:, 1] * slices +
            voxel_indices[:, 0]
        )

        unique_indices, counts = flat_indices.unique(return_counts=True)
        mask = counts >= occupancy_threshold
        occupied_indices = unique_indices[mask]

        occupied = torch.zeros(num_voxels, dtype=torch.bool, device=device)
        occupied[occupied_indices] = True

    else:
        raise ValueError("method must be 'distance' or 'approx'")

    num_of_ones = int(occupied.sum().item())

    if return_tensor:
        grid = occupied
    else:
        # Bulk convert bool tensor to bitarray using pack()
        # pack() interprets each byte (0x00 or 0x01) as a single bit
        occupied_cpu = occupied.cpu()
        grid = bitarray()
        grid.pack(occupied_cpu.numpy().tobytes())

    min_bound_binary = float_to_binary32_torch(min_bound.cpu())
    max_bound_binary = float_to_binary32_torch(max_bound.cpu())

    return grid, num_of_ones, min_bound_binary, max_bound_binary




## Binary Voxelization Functions (Modified Voxelization) with bitarray's SC encoding
def sc_encoder(bitarr, min_bound_bits, max_bound_bits):
    """
    Encodes a bitarray using sc_encode from the bitarray library.
    Parameters:
        bitarr (bitarray): Input bitarray to be encoded.
        min_bound_bits (bitarray): Minimum bounds as a 96-bit bitarray (3x 32-bit IEEE 754 floats).
        max_bound_bits (bitarray): Maximum bounds as a 96-bit bitarray (3x 32-bit IEEE 754 floats).
    Returns:
        encoded (bitarray): Encoded bitarray using sc_encode.
    """
    # Build header + data, then compress in one shot
    combined = min_bound_bits + max_bound_bits + bitarr
    encoded = sc_encode(combined)

    return encoded

def sc_decoder(encoded_bitarr):
    """
    Decodes a bitarray encoded with sc_encode from the bitarray library.
    Parameters:
        encoded_bitarr (bitarray): Encoded bitarray to be decoded.
    Returns:
        decoded (bitarray): Decoded bitarray (voxel grid only, header stripped).
        min_bound (np.ndarray): Minimum bounds of the point cloud (x, y, z).
        max_bound (np.ndarray): Maximum bounds of the point cloud (x, y, z).
    """
    # Decode the compressed sparse bitarray
    decoded_bitarr = sc_decode(encoded_bitarr)

    # Extract header: 6 x 32-bit IEEE 754 floats = 192 bits = 24 bytes
    header_bytes = decoded_bitarr[:192].tobytes()
    # Unpack 6 big-endian floats (min_x, min_y, min_z, max_x, max_y, max_z)
    bounds = struct.unpack('!6f', header_bytes)
    min_bound = np.array(bounds[:3], dtype=np.float32)
    max_bound = np.array(bounds[3:], dtype=np.float32)

    # Strip the 192-bit header, return only the voxel grid data
    decoded_bitarr = decoded_bitarr[192:]

    return decoded_bitarr, min_bound, max_bound


## General Decode function (bits to points)
def binary_decoder(points, slices, size, min_bound):
    """
    Decodes a binary representation of a point cloud into 3D coordinates (voxel centers).

    Parameters:
        points (bitarray): Input bitarray representing the voxel occupancy grid.
        slices (int): Number of voxels along each axis (grid dimension = slices).
        size (np.ndarray): Size of the bounding box of the point cloud (x, y, z).
        min_bound (np.ndarray): Minimum bounds of the point cloud (x, y, z).

    Returns:
        grid_points (np.ndarray): Array of 3D coordinates (voxel centers) for occupied voxels.

    Voxel center formula:
        center = min_bound + (index + 0.5) * (size / slices)
    """
    dim = slices  # Grid dimension equals slices (no +1)

    # Convert bitarray to numpy bool array in bulk
    grid_np = np.frombuffer(points.unpack(), dtype=np.uint8).astype(bool)
    grid_3d = grid_np.reshape((dim, dim, dim))

    # Find all occupied voxel indices (z, y, x) at once
    z_idx, y_idx, x_idx = np.nonzero(grid_3d)

    if len(x_idx) == 0:
        return np.empty((0, 3), dtype=np.float64)

    # Calculate voxel edge length
    voxel_edge = size / slices  # (3,) array

    # Vectorized coordinate computation: voxel centers at (index + 0.5) * edge
    indices = np.column_stack([x_idx, y_idx, z_idx])
    grid_points = min_bound + (indices + 0.5) * voxel_edge

    return grid_points


def bitarray_to_tensor(decoded_bitarr, slices):
    """
    Efficiently convert a decoded bitarray to a 3D float tensor for CNN processing.

    This is a utility to avoid repeated Python-level loops in data loaders.

    Parameters:
        decoded_bitarr (bitarray): Decoded voxel grid bitarray.
        slices (int): Number of voxels along each axis (grid dim = slices).
    Returns:
        voxel_grid (torch.Tensor): Float tensor of shape (slices, slices, slices).
    """
    dim = slices  # Grid dimension equals slices (no +1)
    # unpack() returns bytes of 0x00/0x01; convert to numpy then torch in bulk
    np_arr = np.frombuffer(decoded_bitarr.unpack(), dtype=np.uint8)
    voxel_grid = torch.from_numpy(np_arr).reshape(dim, dim, dim).float()
    return voxel_grid
