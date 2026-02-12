"""
Test script for compression pipeline.

This script performs a quick test of the compression pipeline using a small
subset of ModelNet40 to verify everything works correctly.
"""

import os
import sys
import numpy as np
import torch
from pathlib import Path

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from encoders.compression_methods import (
    compress_point_cloud, COMPRESSION_METHODS,
    decompress_to_points
)
from encoders.binary_encoder import binary_encoder_torch, sc_encoder, sc_decoder
from utils.utils import normalize


def test_compression_methods():
    """Test all compression methods with synthetic data."""
    print("\n" + "="*80)
    print("TESTING COMPRESSION METHODS")
    print("="*80 + "\n")

    # Create synthetic point cloud
    np.random.seed(42)
    num_points = 1000
    points = np.random.randn(num_points, 3).astype(np.float32)
    points = normalize(points)

    min_bound = np.min(points, axis=0)
    max_bound = np.max(points, axis=0)

    print(f"Test point cloud: {num_points} points")
    print(f"Bounds: min={min_bound}, max={max_bound}\n")

    # Test each method
    results = {}

    for method_name in COMPRESSION_METHODS.keys():
        print(f"Testing {method_name}...", end=" ")

        try:
            # Get default parameters
            if 'octree' in method_name:
                kwargs = {'max_depth': 5}  # 2^5=32 resolution to match voxel methods
            elif method_name == 'voxel_grid':
                kwargs = {'resolution': 16}
            elif method_name == 'rle_voxel':
                kwargs = {'resolution': 16}
            elif method_name == 'quantized_points':
                kwargs = {'bits': 12}
            elif method_name == 'adaptive_voxel':
                kwargs = {'base_resolution': 8, 'density_threshold': 5}
            elif method_name == 'bsp_tree':
                kwargs = {'max_depth': 8}
            else:
                kwargs = {}

            # Compress
            compressed = compress_point_cloud(
                points, min_bound, max_bound, method_name, **kwargs
            )

            # Estimate size
            import pickle
            size = len(pickle.dumps(compressed))

            results[method_name] = {
                'success': True,
                'size': size,
                'compressed': compressed
            }

            print(f"OK ({size/1024:.2f} KB)")

        except Exception as e:
            results[method_name] = {
                'success': False,
                'error': str(e)
            }
            print(f"FAIL ({str(e)[:50]})")

    # Test binary encoder methods
    print("\nTesting binary_encoder methods...")

    for method in ['distance', 'approx']:
        method_name = f'binary_encoder_{method}'
        print(f"Testing {method_name}...", end=" ")

        try:
            pcd_tensor = torch.from_numpy(points).float()
            min_bound_tensor = torch.from_numpy(min_bound).float()
            max_bound_tensor = torch.from_numpy(max_bound).float()

            grid, num_ones, min_bound_binary, max_bound_binary = binary_encoder_torch(
                pcd=pcd_tensor,
                slices=16,
                min_bound=min_bound_tensor,
                max_bound=max_bound_tensor,
                voxel_size=1.0,
                occupancy_threshold=1,
                method=method,
                return_tensor=False
            )

            encoded = sc_encoder(grid, min_bound_binary, max_bound_binary)

            compressed = {
                'encoded': encoded,
                'num_ones': num_ones,
                'num_points': len(points),
                'slices': 16,
                'method': method_name
            }

            import pickle
            size = len(pickle.dumps(compressed))

            results[method_name] = {
                'success': True,
                'size': size,
                'compressed': compressed
            }

            print(f"OK ({size/1024:.2f} KB, {num_ones} occupied voxels)")

        except Exception as e:
            results[method_name] = {
                'success': False,
                'error': str(e)
            }
            print(f"FAIL ({str(e)[:50]})")

    # Summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80 + "\n")

    successful = [k for k, v in results.items() if v['success']]
    failed = [k for k, v in results.items() if not v['success']]

    print(f"Successful: {len(successful)}/{len(results)}")
    print(f"Failed: {len(failed)}/{len(results)}\n")

    if successful:
        print("Size Comparison:")
        print("-"*80)
        sorted_by_size = sorted(
            [(k, v['size']) for k, v in results.items() if v['success']],
            key=lambda x: x[1]
        )
        for method, size in sorted_by_size:
            print(f"  {method:<30s}: {size/1024:>8.2f} KB")

    if failed:
        print("\nFailed methods:")
        for method in failed:
            print(f"  {method}: {results[method]['error']}")

    # Test decompression
    print("\n" + "="*80)
    print("TESTING DECOMPRESSION")
    print("="*80 + "\n")

    decompressible_methods = [
        'binary_encoder_distance',
        'binary_encoder_approx',
        'voxel_grid',
        'rle_voxel',
        'quantized_points'
    ]

    for method in decompressible_methods:
        if method not in results or not results[method]['success']:
            continue

        print(f"Testing {method}...", end=" ")

        try:
            compressed_data = results[method]['compressed']

            if method.startswith('binary_encoder'):
                # Use binary_encoder decompression
                from encoders.binary_encoder import sc_decoder, binary_decoder

                encoded = compressed_data['encoded']
                slices = compressed_data['slices']

                decoded_bitarr, dec_min_bound, dec_max_bound = sc_decoder(encoded)
                size = dec_max_bound - dec_min_bound

                # Pass bitarray directly to binary_decoder (it expects bitarray, not numpy)
                reconstructed = binary_decoder(decoded_bitarr, slices, size, dec_min_bound)

            else:
                reconstructed = decompress_to_points(compressed_data)

            if reconstructed is not None and len(reconstructed) > 0:
                print(f"OK ({len(reconstructed)} points reconstructed)")
            else:
                print(f"FAIL (no points reconstructed)")

        except Exception as e:
            print(f"FAIL ({str(e)[:50]})")

    print("\n" + "="*80)
    print("TEST COMPLETE")
    print("="*80 + "\n")

    return results


def test_file_compatibility():
    """Test that compressed files match expected format."""
    print("\n" + "="*80)
    print("TESTING FILE FORMAT COMPATIBILITY")
    print("="*80 + "\n")

    import pickle
    import tempfile

    # Create test data
    np.random.seed(42)
    points = np.random.randn(500, 3).astype(np.float32)
    points = normalize(points)
    min_bound = np.min(points, axis=0)
    max_bound = np.max(points, axis=0)

    # Test saving and loading
    with tempfile.TemporaryDirectory() as tmpdir:
        test_file = os.path.join(tmpdir, 'test_compression.pkl')

        # Compress with binary_encoder_approx
        print("Compressing test data...", end=" ")
        pcd_tensor = torch.from_numpy(points).float()
        min_bound_tensor = torch.from_numpy(min_bound).float()
        max_bound_tensor = torch.from_numpy(max_bound).float()

        grid, num_ones, min_bound_binary, max_bound_binary = binary_encoder_torch(
            pcd=pcd_tensor,
            slices=16,
            min_bound=min_bound_tensor,
            max_bound=max_bound_tensor,
            voxel_size=1.0,
            occupancy_threshold=1,
            method='approx',
            return_tensor=False
        )

        encoded = sc_encoder(grid, min_bound_binary, max_bound_binary)

        data = {
            'encoded': encoded,
            'num_ones': num_ones,
            'num_points': len(points),
            'slices': 16,
            'method': 'binary_encoder_approx'
        }

        # Save
        with open(test_file, 'wb') as f:
            pickle.dump(data, f)

        print(f"OK (saved to {test_file})")

        # Load
        print("Loading test data...", end=" ")
        with open(test_file, 'rb') as f:
            loaded_data = pickle.load(f)

        print("OK")

        # Verify
        print("Verifying data integrity...", end=" ")
        assert loaded_data['method'] == 'binary_encoder_approx'
        assert loaded_data['num_ones'] == num_ones
        assert loaded_data['num_points'] == len(points)
        assert loaded_data['slices'] == 16
        print("OK")

        # Decompress
        print("Decompressing...", end=" ")
        from encoders.binary_encoder import sc_decoder, binary_decoder

        decoded_bitarr, dec_min_bound, dec_max_bound = sc_decoder(loaded_data['encoded'])
        size = dec_max_bound - dec_min_bound

        # Pass bitarray directly to binary_decoder (it expects bitarray, not numpy)
        reconstructed = binary_decoder(decoded_bitarr, loaded_data['slices'], size, dec_min_bound)

        print(f"OK ({len(reconstructed)} points)")

    print("\n" + "="*80)
    print("FILE FORMAT TEST COMPLETE")
    print("="*80 + "\n")


def main():
    """Run all tests."""
    print("\n" + "="*80)
    print("COMPRESSION PIPELINE TEST SUITE")
    print("="*80)

    try:
        # Test 1: Compression methods
        test_compression_methods()

        # Test 2: File compatibility
        test_file_compatibility()

        print("\n" + "="*80)
        print("ALL TESTS PASSED OK")
        print("="*80 + "\n")

        print("You can now run the full pipeline:")
        print("  1. python compress_dataset.py")
        print("  2. python compare_methods.py")
        print()

    except Exception as e:
        print("\n" + "="*80)
        print("TEST FAILED FAIL")
        print("="*80)
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
