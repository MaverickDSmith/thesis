"""
DataLoader for voxelized ModelNet40 dataset.
Supports both pre-processed (disk-based) and on-the-fly voxelization.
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
from encoders.binary_encoder import sc_decoder


class VoxelModelNet40Dataset(Dataset):
    """
    Dataset for pre-processed voxelized ModelNet40 data.
    Loads .voxel files created by utils/pointcloud_sampling.py
    """

    def __init__(
        self,
        root_dir,
        split='train',
        slices=32,
        return_tensor=True,
        transform=None
    ):
        """
        Args:
            root_dir (str): Root directory containing voxelized data
            split (str): 'train' or 'test'
            slices (int): Expected voxel resolution
            return_tensor (bool): If True, return torch.BoolTensor; if False, return bitarray
            transform (callable, optional): Optional transform to apply to voxel grid
        """
        self.root_dir = Path(root_dir)
        self.split = split
        self.slices = slices
        self.return_tensor = return_tensor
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

        # Collect all voxel files
        self.samples = []
        for class_name in self.classes:
            class_dir = self.root_dir / class_name / split
            if not class_dir.exists():
                continue

            for voxel_file in class_dir.glob('*.voxel'):
                self.samples.append({
                    'path': voxel_file,
                    'class': class_name,
                    'class_idx': self.class_to_idx[class_name]
                })

        if len(self.samples) == 0:
            raise ValueError(f"No voxel files found in {self.root_dir}")

        print(f"Loaded {len(self.samples)} {split} samples from {self.num_classes} classes")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        """
        Returns:
            voxel_grid: torch.BoolTensor of shape (slices+1, slices+1, slices+1) or bitarray
            label: int class index
        """
        sample = self.samples[idx]

        # Load voxel data
        with open(sample['path'], 'rb') as f:
            data = pickle.load(f)

        encoded = data['encoded']
        label = data['class_idx']

        # Decode the voxel data
        decoded_bitarr, min_bound, max_bound = sc_decoder(encoded)

        if self.return_tensor:
            # Convert bitarray to torch tensor
            voxel_grid = torch.zeros((self.slices + 1) ** 3, dtype=torch.bool)
            for i in range(len(decoded_bitarr)):
                if decoded_bitarr[i]:
                    voxel_grid[i] = True

            # Reshape to 3D grid
            voxel_grid = voxel_grid.reshape(self.slices + 1, self.slices + 1, self.slices + 1)

            if self.transform:
                voxel_grid = self.transform(voxel_grid)

            # Convert to float for CNN processing
            voxel_grid = voxel_grid.float()

            return voxel_grid, label
        else:
            return decoded_bitarr, label


class OnTheFlyVoxelDataset(Dataset):
    """
    Dataset that voxelizes meshes on-the-fly during training.
    Useful for experimentation but slower than pre-processed data.
    """

    def __init__(
        self,
        root_dir,
        split='train',
        num_points=2048,
        slices=32,
        voxel_size=1.0,
        occupancy_threshold=1,
        method='distance',
        device='cpu',
        transform=None
    ):
        """
        Args:
            root_dir (str): Root directory of ModelNet40 dataset
            split (str): 'train' or 'test'
            num_points (int): Points to sample from mesh
            slices (int): Voxel grid resolution
            voxel_size (float): Scaling factor
            occupancy_threshold (int): Min points per voxel
            method (str): 'distance' or 'approx'
            device (str): 'cpu' or 'cuda'
            transform (callable, optional): Optional transform
        """
        self.root_dir = Path(root_dir)
        self.split = split
        self.num_points = num_points
        self.slices = slices
        self.voxel_size = voxel_size
        self.occupancy_threshold = occupancy_threshold
        self.method = method
        self.device = device
        self.transform = transform

        # Import here to avoid circular dependency
        sys.path.append(os.path.join(os.path.dirname(os.path.dirname(__file__)), 'utils'))
        from pointcloud_sampling import voxelize_and_encode_mesh

        self.voxelize_fn = voxelize_and_encode_mesh

        # Collect all mesh files
        self.samples = []
        self.classes = sorted([d.name for d in self.root_dir.iterdir() if d.is_dir()])
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}

        for class_name in self.classes:
            class_dir = self.root_dir / class_name / split
            if not class_dir.exists():
                continue

            for mesh_file in class_dir.glob('*.off'):
                self.samples.append({
                    'path': mesh_file,
                    'class': class_name,
                    'class_idx': self.class_to_idx[class_name]
                })

        if len(self.samples) == 0:
            raise ValueError(f"No mesh files found in {self.root_dir}")

        print(f"Loaded {len(self.samples)} {split} mesh files from {len(self.classes)} classes")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        """
        Voxelizes mesh on-the-fly and returns voxel grid.
        """
        sample = self.samples[idx]

        # Voxelize the mesh
        encoded, num_ones = self.voxelize_fn(
            str(sample['path']),
            num_points=self.num_points,
            slices=self.slices,
            voxel_size=self.voxel_size,
            occupancy_threshold=self.occupancy_threshold,
            method=self.method,
            device=self.device
        )

        if encoded is None:
            # If voxelization fails, return empty grid
            voxel_grid = torch.zeros(self.slices + 1, self.slices + 1, self.slices + 1)
        else:
            # Decode
            decoded_bitarr, _, _ = sc_decoder(encoded)

            # Convert to tensor
            voxel_grid = torch.zeros((self.slices + 1) ** 3, dtype=torch.bool)
            for i in range(len(decoded_bitarr)):
                if decoded_bitarr[i]:
                    voxel_grid[i] = True

            voxel_grid = voxel_grid.reshape(self.slices + 1, self.slices + 1, self.slices + 1)

        if self.transform:
            voxel_grid = self.transform(voxel_grid)

        voxel_grid = voxel_grid.float()
        label = sample['class_idx']

        return voxel_grid, label


def get_dataloader(
    root_dir,
    split='train',
    batch_size=32,
    num_workers=4,
    shuffle=None,
    slices=32,
    on_the_fly=False,
    pin_memory=True,
    persistent_workers=False,
    prefetch_factor=2,
    drop_last=False,
    **kwargs
):
    """
    Convenience function to create a DataLoader.

    Args:
        root_dir (str): Root directory (voxelized data or ModelNet40 meshes)
        split (str): 'train' or 'test'
        batch_size (int): Batch size
        num_workers (int): Number of worker processes
        shuffle (bool): Whether to shuffle. Defaults to True for train, False for test
        slices (int): Voxel resolution
        on_the_fly (bool): If True, use OnTheFlyVoxelDataset; else use VoxelModelNet40Dataset
        pin_memory (bool): Pin memory for faster GPU transfer
        persistent_workers (bool): Keep workers alive between epochs (requires num_workers > 0)
        prefetch_factor (int): Number of batches to prefetch per worker (requires num_workers > 0)
        drop_last (bool): Drop incomplete batches
        **kwargs: Additional arguments for dataset

    Returns:
        DataLoader
    """
    if shuffle is None:
        shuffle = (split == 'train')

    if on_the_fly:
        dataset = OnTheFlyVoxelDataset(
            root_dir=root_dir,
            split=split,
            slices=slices,
            **kwargs
        )
    else:
        dataset = VoxelModelNet40Dataset(
            root_dir=root_dir,
            split=split,
            slices=slices,
            **kwargs
        )

    # Build DataLoader kwargs
    dataloader_kwargs = {
        'batch_size': batch_size,
        'shuffle': shuffle,
        'num_workers': num_workers,
        'pin_memory': pin_memory,
        'drop_last': drop_last
    }

    # Only add persistent_workers and prefetch_factor if num_workers > 0
    if num_workers > 0:
        dataloader_kwargs['persistent_workers'] = persistent_workers
        dataloader_kwargs['prefetch_factor'] = prefetch_factor

    dataloader = DataLoader(dataset, **dataloader_kwargs)

    return dataloader


if __name__ == "__main__":
    # Test the dataloader
    print("Testing VoxelModelNet40Dataset...")
    print("="*80)

    # Assuming data has been voxelized to data/VoxelizedModelNet40
    root_dir = 'C:/Users/jaj33/Desktop/github/github_ander/voxelization_code/data/VoxelizedModelNet40'

    if not Path(root_dir).exists():
        print(f"Voxelized data not found at {root_dir}")
        print("Please run utils/pointcloud_sampling.py first to generate voxelized data")
    else:
        # Create train dataloader
        train_loader = get_dataloader(
            root_dir=root_dir,
            split='train',
            batch_size=8,
            num_workers=0,  # 0 for testing
            slices=32
        )

        print(f"\nDataLoader created with {len(train_loader.dataset)} samples")
        print(f"Number of batches: {len(train_loader)}")
        print(f"Number of classes: {train_loader.dataset.num_classes}")
        print(f"Classes: {train_loader.dataset.classes}")

        # Test loading a batch
        print("\nLoading first batch...")
        voxels, labels = next(iter(train_loader))
        print(f"Voxel batch shape: {voxels.shape}")
        print(f"Labels batch shape: {labels.shape}")
        print(f"Voxel data type: {voxels.dtype}")
        print(f"Sample occupancy: {voxels[0].sum().item()} occupied voxels")
        print("\nDataLoader test successful!")
