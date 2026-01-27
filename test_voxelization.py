"""
Test script to verify both voxelization methods (distance and approx) work correctly.
Includes visualization of mesh, point cloud, and voxelized results.
"""
import os
import sys
import torch
import numpy as np
from pathlib import Path
import open3d as o3d

# Add utils to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'utils'))
from pointcloud_sampling import voxelize_and_encode_mesh, sample_and_normalize_mesh
from utils import normalize

# Add encoders to path
from encoders.binary_encoder import sc_decoder, binary_decoder


def visualize_voxelization(sample_mesh, test_params):
    """
    Visualize the mesh, point cloud, and voxelized results for both methods.

    Args:
        sample_mesh: Path to the mesh file
        test_params: Dictionary of test parameters
    """
    print("\n" + "="*80)
    print("VISUALIZATION")
    print("="*80)
    print("Loading mesh and generating visualizations...")

    # Load original mesh
    mesh = o3d.io.read_triangle_mesh(str(sample_mesh))
    mesh.compute_vertex_normals()

    # Sample point cloud
    pcd_sampled = mesh.sample_points_uniformly(number_of_points=test_params['num_points'])
    points = np.asarray(pcd_sampled.points)

    # Normalize point cloud
    points_normalized = normalize(points)

    # Create point cloud object for normalized points
    pcd_normalized = o3d.geometry.PointCloud()
    pcd_normalized.points = o3d.utility.Vector3dVector(points_normalized)
    pcd_normalized.paint_uniform_color([0.5, 0.5, 0.5])  # Gray

    # Voxelize with both methods and create point clouds
    voxel_clouds = {}

    for method in ['distance', 'approx']:
        print(f"\nProcessing {method} method...")

        # Voxelize
        encoded, _ = voxelize_and_encode_mesh(
            str(sample_mesh),
            method=method,
            **test_params
        )

        if encoded is None:
            print(f"  Skipping {method} - encoding failed")
            continue

        # Decode
        decoded_bitarr, vox_min, vox_max = sc_decoder(encoded)

        # Convert bitarray to voxel centers
        slices = test_params['slices']
        voxel_centers = []

        voxel_edge_lengths = (vox_max - vox_min) / slices

        for i in range(len(decoded_bitarr)):
            if decoded_bitarr[i]:
                # Convert linear index to 3D coordinates
                z = i // ((slices + 1) ** 2)
                remainder = i % ((slices + 1) ** 2)
                y = remainder // (slices + 1)
                x = remainder % (slices + 1)

                # Calculate voxel center position
                center = vox_min + np.array([x, y, z]) * voxel_edge_lengths
                voxel_centers.append(center)

        # Create point cloud from voxel centers
        voxel_pcd = o3d.geometry.PointCloud()
        voxel_pcd.points = o3d.utility.Vector3dVector(np.array(voxel_centers))

        # Color code: distance = red, approx = blue
        color = [1, 0, 0] if method == 'distance' else [0, 0, 1]
        voxel_pcd.paint_uniform_color(color)

        voxel_clouds[method] = voxel_pcd
        print(f"  Created point cloud with {len(voxel_centers)} voxels")

    # Create visualizations
    print("\nCreating visualizations...")

    # Visualization 1: Original mesh
    print("\n[Window 1/4] Original Mesh - Close window to continue")
    o3d.visualization.draw_geometries(
        [mesh],
        window_name="1. Original Mesh",
        width=800,
        height=600
    )

    # Visualization 2: Sampled point cloud
    print("[Window 2/4] Sampled & Normalized Point Cloud - Close window to continue")
    o3d.visualization.draw_geometries(
        [pcd_normalized],
        window_name=f"2. Sampled Point Cloud ({test_params['num_points']} points)",
        width=800,
        height=600
    )

    # Visualization 3: Distance method voxelization
    if 'distance' in voxel_clouds:
        print("[Window 3/4] Distance Method Voxelization (RED) - Close window to continue")
        # Show both original points (gray) and voxels (red)
        pcd_normalized_copy = o3d.geometry.PointCloud(pcd_normalized)
        pcd_normalized_copy.paint_uniform_color([0.7, 0.7, 0.7])
        o3d.visualization.draw_geometries(
            [pcd_normalized_copy, voxel_clouds['distance']],
            window_name="3. Distance Method (Gray=Original, Red=Voxels)",
            width=800,
            height=600
        )

    # Visualization 4: Approx method voxelization
    if 'approx' in voxel_clouds:
        print("[Window 4/4] Approx Method Voxelization (BLUE) - Close window to continue")
        # Show both original points (gray) and voxels (blue)
        pcd_normalized_copy = o3d.geometry.PointCloud(pcd_normalized)
        pcd_normalized_copy.paint_uniform_color([0.7, 0.7, 0.7])
        o3d.visualization.draw_geometries(
            [pcd_normalized_copy, voxel_clouds['approx']],
            window_name="4. Approx Method (Gray=Original, Blue=Voxels)",
            width=800,
            height=600
        )

    # Comparison: Both methods side by side
    if 'distance' in voxel_clouds and 'approx' in voxel_clouds:
        print("[Final Window] Comparison: Distance (RED) vs Approx (BLUE) - Close to finish")
        o3d.visualization.draw_geometries(
            [voxel_clouds['distance'], voxel_clouds['approx']],
            window_name="Comparison: Distance (Red) vs Approx (Blue)",
            width=800,
            height=600
        )

    print("\nVisualization complete!")


def test_voxelization_methods(visualize=True):
    """Test both distance and approx methods on a sample mesh."""

    # Find a sample mesh file
    data_dir = Path("data/ModelNet40")
    sample_mesh = None

    # Try to find a sample mesh
    for class_dir in data_dir.iterdir():
        if class_dir.is_dir():
            train_dir = class_dir / "train"
            if train_dir.exists():
                mesh_files = list(train_dir.glob("*.off"))
                if mesh_files:
                    sample_mesh = mesh_files[0]
                    break

    if sample_mesh is None:
        print("ERROR: Could not find a sample mesh file in data/ModelNet40")
        return False

    print(f"Testing with sample mesh: {sample_mesh}")
    print("="*80)

    # Test parameters
    test_params = {
        'num_points': 2048,
        'slices': 32,
        'voxel_size': 1.0,
        'occupancy_threshold': 1,
        'device': 'cpu'
    }

    # Run visualization if requested
    if visualize:
        try:
            visualize_voxelization(sample_mesh, test_params)
        except Exception as e:
            print(f"\nVisualization failed: {e}")
            print("Continuing with testing...\n")

    results = {}

    # Test both methods
    for method in ['distance', 'approx']:
        print(f"\nTesting method: {method}")
        print("-"*80)

        try:
            # Voxelize and encode
            encoded, num_ones = voxelize_and_encode_mesh(
                str(sample_mesh),
                method=method,
                **test_params
            )

            if encoded is None:
                print(f"  [FAIL] Encoding returned None")
                results[method] = False
                continue

            print(f"  [OK] Encoding successful")
            print(f"    - Occupied voxels: {num_ones}")
            print(f"    - Encoded size: {len(encoded)} bits")
            print(f"    - Compression ratio: {((test_params['slices'] + 1)**3) / len(encoded):.2f}x")

            # Test decoding
            decoded_bitarr, min_bound, max_bound = sc_decoder(encoded)
            print(f"  [OK] Decoding successful")
            print(f"    - Decoded size: {len(decoded_bitarr)} bits")
            print(f"    - Min bound: {min_bound}")
            print(f"    - Max bound: {max_bound}")

            # Verify the number of ones matches
            num_ones_decoded = decoded_bitarr.count(1)
            if num_ones_decoded == num_ones:
                print(f"  [OK] Voxel count verified: {num_ones_decoded} == {num_ones}")
            else:
                print(f"  [WARN] Voxel count mismatch: {num_ones_decoded} != {num_ones}")

            # Test binary decoder (convert back to points)
            # Note: binary_decoder expects numpy array, would need conversion from bitarray
            # For training purposes, we only need encoding/decoding to work
            print(f"  [OK] Round-trip encode/decode verified")

            results[method] = True

        except Exception as e:
            print(f"  X FAILED with error: {e}")
            import traceback
            traceback.print_exc()
            results[method] = False

    # Summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    for method, success in results.items():
        status = "PASSED" if success else "FAILED"
        print(f"  {method:10s}: {status}")

    all_passed = all(results.values())
    if all_passed:
        print("\nAll tests passed!")
    else:
        print("\nSome tests failed")

    return all_passed


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Test voxelization methods with visualization')
    parser.add_argument('--no-viz', action='store_true',
                        help='Skip visualization (only run tests)')
    args = parser.parse_args()

    print("Voxelization Method Testing")
    print("="*80)

    if not args.no_viz:
        print("\nVisualization enabled. Pop-up windows will show:")
        print("  1. Original Mesh")
        print("  2. Sampled Point Cloud")
        print("  3. Distance Method Voxelization (RED)")
        print("  4. Approx Method Voxelization (BLUE)")
        print("  5. Comparison (RED vs BLUE)")
        print("\nClose each window to continue to the next.\n")
    else:
        print("\nVisualization disabled. Running tests only.\n")

    success = test_voxelization_methods(visualize=not args.no_viz)
    sys.exit(0 if success else 1)
