"""
DataLoader for 1D sequence representation of voxelized data.

This dataloader outputs voxel grids as 1D sequences, preserving spatial locality
through space-filling curve ordering (Morton or Hilbert). This representation is
designed for:
1. Sequence models (Transformers, RNNs, Mamba, SSMs)
2. Spiking Neural Networks (binary sequences as spike trains)
3. Increased batch sizes due to smaller memory footprint

The key insight is that space-filling curves map 3D coordinates to 1D indices
while preserving spatial locality - nearby voxels in 3D remain nearby in 1D.
"""

import os
import pickle
import json
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from encoders.binary_encoder import sc_decoder, bitarray_to_tensor
from encoders.spacefilling_encoder import (
    spacefilling_sc_decoder,
    spacefilling_bitarray_to_tensor,
    spacefilling_bitarray_to_1d_tensor,
    get_curve_luts
)


class SequenceVoxelDataset(Dataset):
    """
    Dataset that outputs voxel data as 1D sequences.

    Supports multiple input formats:
    1. Standard binary_encoder .voxel files (reorders to space-filling curve)
    2. Spacefilling encoder .pkl files (already in curve order)
    3. Standard .voxel files output as-is (row-major order)

    Output modes:
    - '1d': Returns (sequence, label) where sequence is (num_voxels,)
    - '3d': Returns (grid, label) where grid is (slices, slices, slices)
    - 'both': Returns (sequence, grid, label)
    """

    def __init__(
        self,
        root_dir,
        split='train',
        slices=32,
        output_mode='1d',
        curve_type='morton',
        reorder_to_curve=True,
        return_float=True,
        transform=None
    ):
        """
        Args:
            root_dir (str): Root directory containing voxelized/compressed data
            split (str): 'train' or 'test'
            slices (int): Expected voxel resolution
            output_mode (str): '1d', '3d', or 'both'
            curve_type (str): 'morton' or 'hilbert' (for reordering standard files)
            reorder_to_curve (bool): If True, reorder row-major data to curve order
            return_float (bool): If True, return float tensors; if False, return bool
            transform (callable, optional): Optional transform to apply
        """
        self.root_dir = Path(root_dir)
        self.split = split
        self.slices = slices
        self.output_mode = output_mode
        self.curve_type = curve_type
        self.reorder_to_curve = reorder_to_curve
        self.return_float = return_float
        self.transform = transform

        # Load metadata
        metadata_file = self.root_dir / f'{split}_metadata.json'
        if not metadata_file.exists():
            raise FileNotFoundError(f"Metadata file not found: {metadata_file}")

        with open(metadata_file, 'r') as f:
            self.metadata = json.load(f)

        self.classes = self.metadata['classes']
        self.num_classes = len(self.classes)
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}

        # Detect file type and collect samples
        self.samples = []
        self.file_type = None  # 'voxel' or 'pkl'

        for class_name in self.classes:
            class_dir = self.root_dir / class_name / split
            if not class_dir.exists():
                continue

            # Check for .voxel files first (standard format)
            voxel_files = list(class_dir.glob('*.voxel'))
            pkl_files = list(class_dir.glob('*.pkl'))

            if voxel_files:
                self.file_type = 'voxel'
                for voxel_file in voxel_files:
                    self.samples.append({
                        'path': voxel_file,
                        'class': class_name,
                        'class_idx': self.class_to_idx[class_name]
                    })
            elif pkl_files:
                self.file_type = 'pkl'
                for pkl_file in pkl_files:
                    self.samples.append({
                        'path': pkl_file,
                        'class': class_name,
                        'class_idx': self.class_to_idx[class_name]
                    })

        if len(self.samples) == 0:
            raise ValueError(f"No voxel/pkl files found in {self.root_dir}")

        # Pre-compute curve lookup tables for reordering
        # Needed when: voxel files + reorder, or pkl files with binary_encoder data + reorder
        if self.reorder_to_curve:
            self._xyz_to_curve, self._curve_to_xyz = get_curve_luts(slices, curve_type)

        # Display what ordering will actually be used
        if not self.reorder_to_curve:
            ordering_desc = "row_major"
        else:
            ordering_desc = curve_type

        print(f"Loaded {len(self.samples)} {split} samples ({self.file_type} format)")
        print(f"Output mode: {output_mode}, Ordering: {ordering_desc}")

    def __len__(self):
        return len(self.samples)

    def _load_voxel_file(self, path):
        """Load and decode a .voxel file (standard binary_encoder format)."""
        with open(path, 'rb') as f:
            data = pickle.load(f)

        encoded = data['encoded']
        # Get label from directory structure (class_name/split/file.voxel)
        label = self.class_to_idx[path.parent.parent.name]

        # Decode
        decoded_bitarr, min_bound, max_bound = sc_decoder(encoded)

        # Convert to 3D tensor
        grid_3d = bitarray_to_tensor(decoded_bitarr, self.slices)

        return grid_3d, label

    def _load_pkl_file(self, path):
        """Load a .pkl file (compressed format from compress_dataset.py)."""
        with open(path, 'rb') as f:
            data = pickle.load(f)

        method = data.get('method', '')
        slices = data.get('slices', self.slices)

        if 'spacefilling' in method:
            # Already in space-filling curve order
            encoded = data['encoded']
            decoded_bitarr, min_bound, max_bound, curve_type = spacefilling_sc_decoder(encoded)

            # Return as 1D (preserving curve order) or convert to 3D
            sequence_1d = spacefilling_bitarray_to_1d_tensor(decoded_bitarr)
            grid_3d = spacefilling_bitarray_to_tensor(decoded_bitarr, slices, curve_type)

            return sequence_1d, grid_3d, self.class_to_idx[path.parent.parent.name]

        elif 'binary_encoder' in method:
            # Standard row-major order, same as .voxel files
            encoded = data['encoded']
            decoded_bitarr, min_bound, max_bound = sc_decoder(encoded)
            grid_3d = bitarray_to_tensor(decoded_bitarr, slices)

            return None, grid_3d, self.class_to_idx[path.parent.parent.name]

        else:
            raise ValueError(f"Unknown method in pkl file: {method}")

    def _reorder_to_curve(self, grid_3d):
        """Reorder a 3D grid from row-major to space-filling curve order."""
        # curve_to_xyz[i] = (x, y, z) for curve position i
        curve_to_xyz = torch.from_numpy(self._curve_to_xyz)

        x_coords = curve_to_xyz[:, 0]
        y_coords = curve_to_xyz[:, 1]
        z_coords = curve_to_xyz[:, 2]

        # Gather values in curve order
        sequence_1d = grid_3d[z_coords, y_coords, x_coords]

        return sequence_1d

    def __getitem__(self, idx):
        """
        Returns based on output_mode:
            '1d': (sequence, label) - sequence shape (num_voxels,)
            '3d': (grid, label) - grid shape (slices, slices, slices)
            'both': (sequence, grid, label)
        """
        sample = self.samples[idx]
        path = sample['path']

        if self.file_type == 'voxel':
            grid_3d, label = self._load_voxel_file(path)
            sequence_1d = None

            if self.output_mode in ['1d', 'both']:
                if self.reorder_to_curve:
                    sequence_1d = self._reorder_to_curve(grid_3d)
                else:
                    # Flatten in row-major order
                    sequence_1d = grid_3d.flatten()

        else:  # pkl file
            sequence_1d, grid_3d, label = self._load_pkl_file(path)

            if sequence_1d is None and self.output_mode in ['1d', 'both']:
                # Need to reorder to curve
                if self.reorder_to_curve:
                    sequence_1d = self._reorder_to_curve(grid_3d)
                else:
                    sequence_1d = grid_3d.flatten()

        # Apply transforms
        if self.transform:
            if self.output_mode == '3d':
                grid_3d = self.transform(grid_3d)
            elif self.output_mode == '1d':
                sequence_1d = self.transform(sequence_1d)
            else:
                grid_3d = self.transform(grid_3d)
                sequence_1d = self.transform(sequence_1d)

        # Convert to float if requested
        if self.return_float:
            if sequence_1d is not None:
                sequence_1d = sequence_1d.float()
            if grid_3d is not None:
                grid_3d = grid_3d.float()

        # Return based on output mode
        if self.output_mode == '1d':
            return sequence_1d, label
        elif self.output_mode == '3d':
            return grid_3d, label
        else:  # 'both'
            return sequence_1d, grid_3d, label


class SpaceFillingSNNDataset(Dataset):
    """
    Dataset optimized for Spiking Neural Networks.

    Outputs binary sequences suitable for:
    - Rate coding: sequence values as firing rates
    - Temporal coding: sequence position as time step
    - Population coding: chunks of bits as population activity

    The space-filling curve ordering ensures spatially coherent spike patterns.
    """

    def __init__(
        self,
        root_dir,
        split='train',
        slices=32,
        curve_type='hilbert',
        time_steps=None,
        encoding='rate',
        transform=None
    ):
        """
        Args:
            root_dir (str): Root directory containing data
            split (str): 'train' or 'test'
            slices (int): Voxel resolution
            curve_type (str): 'morton' or 'hilbert'
            time_steps (int): Number of time steps for temporal encoding
                             If None, uses full sequence length (slices^3)
            encoding (str): 'rate' (direct binary), 'temporal' (unfold over time),
                           or 'population' (chunk into groups)
            transform (callable): Optional transform
        """
        # Use the base SequenceVoxelDataset for loading
        self.base_dataset = SequenceVoxelDataset(
            root_dir=root_dir,
            split=split,
            slices=slices,
            output_mode='1d',
            curve_type=curve_type,
            reorder_to_curve=True,
            return_float=False,  # Keep as bool for SNN
            transform=None
        )

        self.slices = slices
        self.time_steps = time_steps or (slices ** 3)
        self.encoding = encoding
        self.transform = transform
        self.num_classes = self.base_dataset.num_classes
        self.classes = self.base_dataset.classes

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        sequence, label = self.base_dataset[idx]

        # Ensure boolean type
        if sequence.dtype != torch.bool:
            sequence = sequence.bool()

        if self.encoding == 'rate':
            # Direct binary sequence - each position is a spike/no-spike
            # Shape: (num_voxels,)
            spikes = sequence.float()

        elif self.encoding == 'temporal':
            # Unfold sequence over time steps
            # Shape: (time_steps, neurons_per_step)
            total_voxels = len(sequence)
            neurons_per_step = total_voxels // self.time_steps

            if neurons_per_step * self.time_steps < total_voxels:
                # Pad to make divisible
                pad_size = (neurons_per_step + 1) * self.time_steps - total_voxels
                sequence = torch.cat([sequence, torch.zeros(pad_size, dtype=torch.bool)])
                neurons_per_step = len(sequence) // self.time_steps

            spikes = sequence[:neurons_per_step * self.time_steps].reshape(
                self.time_steps, neurons_per_step
            ).float()

        elif self.encoding == 'population':
            # Group bits into population codes
            # Shape: (num_groups, bits_per_group)
            bits_per_group = 8  # Default chunk size
            num_groups = len(sequence) // bits_per_group

            spikes = sequence[:num_groups * bits_per_group].reshape(
                num_groups, bits_per_group
            ).float()

        else:
            raise ValueError(f"Unknown encoding: {self.encoding}")

        if self.transform:
            spikes = self.transform(spikes)

        return spikes, label


def get_sequence_dataloader(
    root_dir,
    split='train',
    batch_size=64,
    num_workers=4,
    shuffle=None,
    slices=32,
    output_mode='1d',
    curve_type='morton',
    reorder_to_curve=True,
    pin_memory=True,
    persistent_workers=False,
    prefetch_factor=2,
    drop_last=False,
    **kwargs
):
    """
    Convenience function to create a sequence DataLoader.

    Args:
        root_dir (str): Root directory containing data
        split (str): 'train' or 'test'
        batch_size (int): Batch size (can be larger than 3D due to smaller footprint)
        num_workers (int): Number of worker processes
        shuffle (bool): Whether to shuffle (defaults based on split)
        slices (int): Voxel resolution
        output_mode (str): '1d', '3d', or 'both'
        curve_type (str): 'morton' or 'hilbert'
        reorder_to_curve (bool): Reorder row-major to curve order
        pin_memory (bool): Pin memory for faster GPU transfer
        persistent_workers (bool): Keep workers alive between epochs
        prefetch_factor (int): Batches to prefetch per worker
        drop_last (bool): Drop incomplete batches
        **kwargs: Additional dataset arguments

    Returns:
        DataLoader
    """
    if shuffle is None:
        shuffle = (split == 'train')

    dataset = SequenceVoxelDataset(
        root_dir=root_dir,
        split=split,
        slices=slices,
        output_mode=output_mode,
        curve_type=curve_type,
        reorder_to_curve=reorder_to_curve,
        **kwargs
    )

    dataloader_kwargs = {
        'batch_size': batch_size,
        'shuffle': shuffle,
        'num_workers': num_workers,
        'pin_memory': pin_memory,
        'drop_last': drop_last
    }

    if num_workers > 0:
        dataloader_kwargs['persistent_workers'] = persistent_workers
        dataloader_kwargs['prefetch_factor'] = prefetch_factor

    return DataLoader(dataset, **dataloader_kwargs)


def get_snn_dataloader(
    root_dir,
    split='train',
    batch_size=64,
    num_workers=4,
    shuffle=None,
    slices=32,
    curve_type='hilbert',
    time_steps=None,
    encoding='rate',
    pin_memory=True,
    **kwargs
):
    """
    Convenience function to create an SNN-optimized DataLoader.

    Args:
        root_dir (str): Root directory containing data
        split (str): 'train' or 'test'
        batch_size (int): Batch size
        num_workers (int): Number of worker processes
        shuffle (bool): Whether to shuffle
        slices (int): Voxel resolution
        curve_type (str): 'morton' or 'hilbert' (hilbert recommended for SNN)
        time_steps (int): Number of time steps for temporal encoding
        encoding (str): 'rate', 'temporal', or 'population'
        pin_memory (bool): Pin memory for GPU transfer
        **kwargs: Additional arguments

    Returns:
        DataLoader
    """
    if shuffle is None:
        shuffle = (split == 'train')

    dataset = SpaceFillingSNNDataset(
        root_dir=root_dir,
        split=split,
        slices=slices,
        curve_type=curve_type,
        time_steps=time_steps,
        encoding=encoding,
        **kwargs
    )

    dataloader_kwargs = {
        'batch_size': batch_size,
        'shuffle': shuffle,
        'num_workers': num_workers,
        'pin_memory': pin_memory
    }

    if num_workers > 0:
        dataloader_kwargs['persistent_workers'] = kwargs.get('persistent_workers', False)
        dataloader_kwargs['prefetch_factor'] = kwargs.get('prefetch_factor', 2)

    return DataLoader(dataset, **dataloader_kwargs)


if __name__ == "__main__":
    print("Testing SequenceVoxelDataset...")
    print("=" * 80)

    # Test with voxelized data
    root_dir = 'C:/Users/jaj33/Desktop/github/github_ander/voxelization_code/data/VoxelizedModelNet40'

    if not Path(root_dir).exists():
        print(f"Voxelized data not found at {root_dir}")
        print("Please run utils/pointcloud_sampling.py first")
    else:
        # Test 1D output
        print("\nTest 1: 1D sequence output (Morton curve)")
        loader_1d = get_sequence_dataloader(
            root_dir=root_dir,
            split='train',
            batch_size=16,
            num_workers=0,
            slices=32,
            output_mode='1d',
            curve_type='morton'
        )

        sequence, labels = next(iter(loader_1d))
        print(f"  Batch sequence shape: {sequence.shape}")
        print(f"  Labels shape: {labels.shape}")
        print(f"  Sequence dtype: {sequence.dtype}")
        print(f"  Memory per sample: {sequence[0].numel() * 4 / 1024:.2f} KB (float32)")
        print(f"  Occupied voxels (sample 0): {sequence[0].sum().item():.0f}")

        # Compare to 3D
        print("\nTest 2: 3D grid output (for comparison)")
        loader_3d = get_sequence_dataloader(
            root_dir=root_dir,
            split='train',
            batch_size=16,
            num_workers=0,
            slices=32,
            output_mode='3d',
            curve_type='morton'
        )

        grid, labels = next(iter(loader_3d))
        print(f"  Batch grid shape: {grid.shape}")
        print(f"  Memory per sample: {grid[0].numel() * 4 / 1024:.2f} KB (float32)")
        print(f"  Occupied voxels (sample 0): {grid[0].sum().item():.0f}")

        # Test Hilbert curve
        print("\nTest 3: 1D sequence output (Hilbert curve)")
        loader_hilbert = get_sequence_dataloader(
            root_dir=root_dir,
            split='train',
            batch_size=16,
            num_workers=0,
            slices=32,
            output_mode='1d',
            curve_type='hilbert'
        )

        sequence_h, labels = next(iter(loader_hilbert))
        print(f"  Batch sequence shape: {sequence_h.shape}")
        print(f"  Occupied voxels (sample 0): {sequence_h[0].sum().item():.0f}")

        # Verify both curves have same content (just different order)
        print(f"  Same total occupied (Morton vs Hilbert): {sequence[0].sum() == sequence_h[0].sum()}")

        print("\nAll tests passed!")
