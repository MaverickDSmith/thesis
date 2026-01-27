import os
import sys
import numpy as np
import open3d as o3d
import torch
from utils import normalize
from tqdm import tqdm

# Add parent directory to path to import encoders
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from encoders.binary_encoder import binary_encoder_torch, sc_encoder


def sample_and_normalize_mesh(mesh_file, num_points):
    """
    Uniformly samples points from a mesh and normalizes them into a unit sphere.

    Returns:
        points_normalized (np.ndarray): Normalized point cloud
        min_bound (np.ndarray): Minimum bounds after normalization
        max_bound (np.ndarray): Maximum bounds after normalization
    """
    # Load the mesh
    mesh = o3d.io.read_triangle_mesh(mesh_file)

    # Check if the mesh has triangles
    if mesh.triangles is None or len(mesh.triangles) == 0:
        raise ValueError(f"{mesh_file} does not contain any triangles and is not a valid triangle mesh.")

    # Compute uniform sampling
    sampled_pcd = mesh.sample_points_uniformly(number_of_points=num_points)

    # Convert to numpy array
    points = np.asarray(sampled_pcd.points)

    points_normalized = normalize(points)
    min_bound = np.min(points_normalized, axis=0)
    max_bound = np.max(points_normalized, axis=0)

    voxel_size = (max_bound - min_bound)
    if voxel_size[0] == 0 or voxel_size[1] == 0 or voxel_size[2] == 0:
        return None, None, None

    return points_normalized, min_bound, max_bound


def voxelize_and_encode_mesh(
    mesh_file,
    num_points=2048,
    slices=32,
    voxel_size=1.0,
    occupancy_threshold=1,
    method="distance",
    device="cpu"
):
    """
    Processes a single mesh file: samples points, normalizes, voxelizes, and encodes.

    Args:
        mesh_file (str): Path to mesh file
        num_points (int): Number of points to sample
        slices (int): Voxel grid resolution (creates (slices+1)^3 grid)
        voxel_size (float): Scaling factor for voxel grid
        occupancy_threshold (int): Minimum points per voxel to be occupied
        method (str): "distance" or "approx" for voxelization
        device (str): "cpu" or "cuda"

    Returns:
        encoded_bitarray: SC-encoded voxel data
        label: Class label
        num_ones: Number of occupied voxels
    """
    # Sample and normalize the mesh
    points, min_bound, max_bound = sample_and_normalize_mesh(mesh_file, num_points)
    if points is None:
        return None, None, None

    # Convert to torch tensors
    pcd_tensor = torch.from_numpy(points).float().to(device)
    min_bound_tensor = torch.from_numpy(min_bound).float().to(device)
    max_bound_tensor = torch.from_numpy(max_bound).float().to(device)

    # Voxelize using binary_encoder_torch
    grid, num_ones, min_bound_binary, max_bound_binary = binary_encoder_torch(
        pcd=pcd_tensor,
        slices=slices,
        min_bound=min_bound_tensor,
        max_bound=max_bound_tensor,
        voxel_size=voxel_size,
        occupancy_threshold=occupancy_threshold,
        method=method,
        return_tensor=False  # Returns bitarray
    )

    # Encode using SC encoder
    encoded = sc_encoder(grid, min_bound_binary, max_bound_binary)

    return encoded, num_ones


def process_dataset(
    root_dir,
    output_dir,
    num_points=2048,
    slices=32,
    voxel_size=1.0,
    occupancy_threshold=1,
    method="distance",
    split="train",
    log_file=None,
    device="cpu"
):
    """
    Processes a dataset of meshes to generate voxelized and encoded point clouds.

    Args:
        root_dir (str): Root directory of the dataset (e.g., ModelNet40 structure).
        output_dir (str): Directory to save the voxelized data.
        num_points (int): Number of points to sample per mesh.
        slices (int): Voxel grid resolution.
        voxel_size (float): Scaling factor for voxel grid.
        occupancy_threshold (int): Minimum points per voxel.
        method (str): "distance" or "approx" for voxelization.
        split (str): Dataset split to process ('train' or 'test').
        log_file (str): Path to log file for errors.
        device (str): "cpu" or "cuda"
    """
    # Create metadata file to store class labels and info
    metadata = {
        'classes': [],
        'num_points': num_points,
        'slices': slices,
        'voxel_size': voxel_size,
        'occupancy_threshold': occupancy_threshold,
        'method': method
    }

    class_to_idx = {}
    idx = 0

    for class_name in sorted(os.listdir(root_dir)):
        class_dir = os.path.join(root_dir, class_name, split)
        if not os.path.isdir(class_dir):
            continue

        class_to_idx[class_name] = idx
        metadata['classes'].append(class_name)
        idx += 1

        output_class_dir = os.path.join(output_dir, class_name, split)
        os.makedirs(output_class_dir, exist_ok=True)

        # Get list of mesh files
        mesh_files = [f for f in os.listdir(class_dir) if f.endswith(('.obj', '.off', '.ply'))]

        # Initialize progress bar with shorter description
        desc = f"{split}/{class_name[:15]}" if len(class_name) > 15 else f"{split}/{class_name}"
        with tqdm(total=len(mesh_files), desc=desc, unit="obj", ncols=100,
                  bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]') as pbar:
            for mesh_file in mesh_files:
                mesh_path = os.path.join(class_dir, mesh_file)

                # Truncate filename for display (max 20 chars)
                display_name = mesh_file if len(mesh_file) <= 20 else mesh_file[:17] + "..."
                pbar.set_description(f"{split}/{class_name[:12]:<12} {display_name:<20}")

                try:
                    encoded, num_ones = voxelize_and_encode_mesh(
                        mesh_path,
                        num_points=num_points,
                        slices=slices,
                        voxel_size=voxel_size,
                        occupancy_threshold=occupancy_threshold,
                        method=method,
                        device=device
                    )

                    if encoded is None:
                        if log_file:
                            with open(log_file, "a") as f:
                                f.write(f"Failed to process {mesh_path}: Invalid mesh\n")
                        pbar.update(1)
                        continue

                    # Save encoded data
                    output_file = os.path.join(
                        output_class_dir,
                        mesh_file.replace('.obj', '.voxel')
                                .replace('.off', '.voxel')
                                .replace('.ply', '.voxel')
                    )

                    # Save as pickle with metadata
                    data = {
                        'encoded': encoded,
                        'num_ones': num_ones,
                        'class': class_name,
                        'class_idx': class_to_idx[class_name]
                    }

                    import pickle
                    with open(output_file, 'wb') as f:
                        pickle.dump(data, f)

                except Exception as e:
                    tqdm.write(f"ERROR: {mesh_file}: {str(e)[:50]}")
                    if log_file:
                        with open(log_file, "a") as f:
                            f.write(f"Failed to process {mesh_path}: {e}\n")

                # Update progress bar
                pbar.update(1)

    # Save metadata
    import json
    metadata_file = os.path.join(output_dir, f'{split}_metadata.json')
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved metadata to {metadata_file}")
    print(f"Total classes: {len(metadata['classes'])}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Voxelize ModelNet40 dataset')
    parser.add_argument('--input_dir', type=str,
                        default='C:/Users/jaj33/Desktop/github/github_ander/voxelization_code/data/ModelNet40',
                        help='Input directory containing ModelNet40 dataset')
    parser.add_argument('--output_dir', type=str,
                        default='C:/Users/jaj33/Desktop/github/github_ander/voxelization_code/data/VoxelizedModelNet40',
                        help='Output directory for voxelized data')
    parser.add_argument('--num_points', type=int, default=2048,
                        help='Number of points to sample from each mesh')
    parser.add_argument('--slices', type=int, default=32,
                        help='Voxel grid resolution (creates (slices+1)^3 grid)')
    parser.add_argument('--voxel_size', type=float, default=1.0,
                        help='Scaling factor for voxel grid')
    parser.add_argument('--occupancy_threshold', type=int, default=1,
                        help='Minimum points per voxel to be occupied')
    parser.add_argument('--method', type=str, default='distance', choices=['distance', 'approx'],
                        help='Voxelization method: distance (accurate) or approx (fast)')
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'],
                        help='Device to use for computation')
    parser.add_argument('--log_file', type=str, default='voxelization.log',
                        help='Log file for errors')

    args = parser.parse_args()

    print(f"Voxelization Configuration:")
    print(f"  Input: {args.input_dir}")
    print(f"  Output: {args.output_dir}")
    print(f"  Points per mesh: {args.num_points}")
    print(f"  Voxel resolution: {args.slices}^3 = {(args.slices + 1)**3} voxels")
    print(f"  Method: {args.method}")
    print(f"  Device: {args.device}")
    print()

    for dataset_split in ["train", "test"]:
        print(f"\n{'='*60}")
        print(f"Processing {dataset_split.upper()} split")
        print(f"{'='*60}")
        process_dataset(
            root_dir=args.input_dir,
            output_dir=args.output_dir,
            num_points=args.num_points,
            slices=args.slices,
            voxel_size=args.voxel_size,
            occupancy_threshold=args.occupancy_threshold,
            method=args.method,
            split=dataset_split,
            log_file=args.log_file,
            device=args.device
        )

    print(f"\n{'='*60}")
    print("Voxelization complete!")
    print(f"{'='*60}")
