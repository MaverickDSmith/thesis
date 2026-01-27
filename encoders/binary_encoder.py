import torch
from bitarray import bitarray
from bitarray.util import sc_encode, sc_decode
import numpy as np
import struct

def float_to_binary32_torch(t: torch.Tensor) -> list[str]:
    """
    Convert float32 tensor to list of binary32 strings (IEEE 754).
    Args:
        t: torch.Tensor of shape (3,) with dtype=torch.float32 or convertible
    Returns:
        List of binary strings
    """
    t = t.to(torch.float32)
    i = t.view(torch.uint32)  # Use unsigned to get proper bit representation
    return [f'{x.item():032b}' for x in i]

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

    Args:
        pcd (torch.Tensor): (N, 3) input point cloud
        slices (int): number of grid slices (resolution is (slices + 1)^3)
        min_bound (torch.Tensor): (3,) min coordinate
        max_bound (torch.Tensor): (3,) max coordinate
        voxel_size (float or torch.Tensor): scalar multiplier for voxel size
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



    grid_extent = (max_bound - min_bound) * voxel_size   # scale the overall bounding box
    voxel_size_xyz = grid_extent / slices    

    # Shift grid center around original center
    voxel_edge_lengths = (max_bound - min_bound) / slices
    coords = torch.linspace(0, slices, steps=slices + 1, device=device)
    voxel_edge_lengths = (max_bound - min_bound) / slices
    gz, gy, gx = torch.meshgrid(coords, coords, coords, indexing="ij")
    centers = torch.stack([gx, gy, gz], dim=-1)
    centers_flat = centers.reshape(-1, 3) * voxel_edge_lengths + min_bound

    voxel_query_size = voxel_edge_lengths * voxel_size  # elementwise scale

    num_voxels = centers_flat.shape[0]

    if method == "distance":
        occupied = batch_distance_occupancy(
            pcd, centers_flat, voxel_query_size, occupancy_threshold, batch_size=20000
        )

    elif method == "approx":
        # Use fixed grid based on (slices + 1)^3 layout
        voxel_edge_lengths = (max_bound - min_bound) / slices
        rel_coords = (pcd - min_bound) / voxel_edge_lengths
        voxel_indices = rel_coords.floor().to(torch.int32)
        voxel_indices = torch.clamp(voxel_indices, 0, slices)

        flat_indices = (
            voxel_indices[:, 2] * (slices + 1) ** 2 +
            voxel_indices[:, 1] * (slices + 1) +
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
        grid = bitarray(num_voxels)
        grid.setall(0)
        for idx in occupied.nonzero(as_tuple=True)[0].tolist():
            grid[idx] = 1

    min_bound_binary = float_to_binary32_torch(min_bound)
    max_bound_binary = float_to_binary32_torch(max_bound)

    return grid, num_of_ones, min_bound_binary, max_bound_binary




## Binary Voxelization Functions (Modified Voxelization) with bitarray's SC encoding
def sc_encoder(bitarr, min_bound, max_bound):
    """
    Encodes a bitarray using sc_encode from the bitarray library.
    Parameters:
        bitarr (bitarray): Input bitarray to be encoded.
        min_bound (list): Minimum bounds of the point cloud (x, y, z).
        max_bound (list): Maximum bounds of the point cloud (x, y, z).
    Returns:
        encoded (bitarray): Encoded bitarray using sc_encode.
    """
    # First, create the header with min_bound and max_bound
    encoded = bitarray()

    # Append min_bound (3 sets of 32-bit floats)
    for val in min_bound:
        encoded.extend(bitarray(val))  # Convert float to 32-bit binary

    # Append max_bound (3 sets of 32-bit floats)
    for val in max_bound:
        encoded.extend(bitarray(val))  # Convert float to 32-bit binary

    # Now, compress the bitarray using sc_encode
    encoded.extend(bitarr)
    encoded = sc_encode(encoded)
    
    
    return encoded

def sc_decoder(encoded_bitarr):
    """
    Decodes a bitarray encoded with sc_encode from the bitarray library.
    Parameters:
        encoded_bitarr (bitarray): Encoded bitarray to be decoded.
    Returns:
        decoded (bitarray): Decoded bitarray.
        min_bound (np.ndarray): Minimum bounds of the point cloud (x, y, z).
        max_bound (np.ndarray): Maximum bounds of the point cloud (x, y, z).
    """
    # Start by extracting the header (min_bound and max_bound)
    index = 0
    min_bound = []
    max_bound = []

    # Decode the compressed sparse bitarray
    decoded_bitarr = sc_decode(encoded_bitarr)

    for i in range(3):  # Decode the first 3 sets for min_bound (XYZ)
        min_bound_bin = decoded_bitarr[index:index + 32].to01()
        min_bound.append(binary32_to_float(min_bound_bin))
        index += 32

    for i in range(3):  # Decode the next 3 sets for max_bound (XYZ)
        max_bound_bin = decoded_bitarr[index:index + 32].to01()
        max_bound.append(binary32_to_float(max_bound_bin))
        index += 32

    # Remove the first 192 values from decoded_bitarr
    decoded_bitarr = decoded_bitarr[index:]

    return decoded_bitarr, np.array(min_bound), np.array(max_bound)


## General Decode function (bits to points)
def binary_decoder(points, slices, size, min_bound):
    """
    Decodes a binary representation of a point cloud into 3D coordinates.
    Parameters:
        points (bitarray): Input bitarray representing the point cloud.
        slices (int): Number of slices (voxels) along each axis.
        size (np.ndarray): Size of the bounding box of the point cloud (x, y, z).
        min_bound (np.ndarray): Minimum bounds of the point cloud (x, y, z).
    Returns:
        grid_points (np.ndarray): Array of 3D coordinates representing the point cloud.
    """
    # Reshape the binary vector into a 3D grid
    grid = points.reshape(((slices + 1), (slices + 1), (slices + 1)))
    # Calculate step sizes
    step_x = size[0] / slices
    step_y = size[1] / slices
    step_z = size[2] / slices

    # Generate point cloud from the grid
    grid_points = []
    # Iterate through points and mark the grid
    x_count = 0
    y_count = 0
    z_count = 0

    for i in range(len(grid.flatten())):
        # If 1, point is there. Place point based on index.
        if points[i] == 1:
            x_pos = min_bound[0] + x_count * (step_x)
            y_pos = min_bound[1] + y_count * (step_y)
            z_pos = min_bound[2] + z_count * (step_z)
            grid_points.append([x_pos, y_pos, z_pos])
        
        # Update specific x, y, and z counts
        x_count = x_count + 1
        if x_count == slices + 1:
            x_count = 0
            y_count = y_count + 1
            if y_count == slices + 1:
                y_count = 0
                z_count = z_count + 1


    # Convert to NumPy array
    grid_points = np.array(grid_points)

    return grid_points