"""
Quick start script to test the entire pipeline on a small subset.
"""
import os
import sys
from pathlib import Path

def check_environment():
    """Check if required packages are installed."""
    print("Checking environment...")

    required = {
        'torch': 'PyTorch',
        'pytorch_lightning': 'PyTorch Lightning',
        'open3d': 'Open3D',
        'bitarray': 'bitarray',
        'torchmetrics': 'torchmetrics'
    }

    missing = []
    for module, name in required.items():
        try:
            __import__(module)
            print(f"  ✓ {name}")
        except ImportError:
            print(f"  ✗ {name} - MISSING")
            missing.append(name)

    if missing:
        print(f"\nMissing packages: {', '.join(missing)}")
        print("Install with: pip install -r requirements.txt")
        return False

    print("  All dependencies found!\n")
    return True


def check_data():
    """Check if ModelNet40 data exists."""
    print("Checking for ModelNet40 data...")

    data_dir = Path("data/ModelNet40")
    if not data_dir.exists():
        print(f"  ✗ ModelNet40 not found at {data_dir}")
        print("  Please download and extract ModelNet40 dataset")
        return False

    # Count classes
    classes = [d for d in data_dir.iterdir() if d.is_dir()]
    print(f"  ✓ Found {len(classes)} object classes")

    # Check for train/test splits
    train_count = 0
    test_count = 0
    for cls_dir in classes[:5]:  # Sample first 5 classes
        train_dir = cls_dir / "train"
        test_dir = cls_dir / "test"
        if train_dir.exists():
            train_count += len(list(train_dir.glob("*.off")))
        if test_dir.exists():
            test_count += len(list(test_dir.glob("*.off")))

    print(f"  Sample counts - Train: ~{train_count}, Test: ~{test_count}\n")
    return True


def run_voxelization_test():
    """Run voxelization test."""
    print("="*80)
    print("STEP 1: Testing Voxelization Methods")
    print("="*80)

    import subprocess
    result = subprocess.run(
        [sys.executable, "test_voxelization.py"],
        capture_output=True,
        text=True
    )

    print(result.stdout)
    if result.returncode != 0:
        print("Voxelization test failed!")
        print(result.stderr)
        return False

    print("Voxelization test passed!\n")
    return True


def voxelize_sample():
    """Voxelize a small sample of the dataset."""
    print("="*80)
    print("STEP 2: Voxelizing Sample Data (first 3 classes)")
    print("="*80)

    # Create a small sample dataset
    from utils.pointcloud_sampling import process_dataset

    # Only process first 3 classes for quick test
    input_dir = Path("data/ModelNet40")
    output_dir = Path("data/VoxelizedModelNet40_Sample")

    classes = sorted([d.name for d in input_dir.iterdir() if d.is_dir()])[:3]

    print(f"Processing classes: {', '.join(classes)}")
    print("This may take a few minutes...\n")

    for split in ["train", "test"]:
        # Create limited dataset
        limited_dir = output_dir / "temp"
        limited_dir.mkdir(parents=True, exist_ok=True)

        for cls in classes:
            src = input_dir / cls / split
            if src.exists():
                dst = limited_dir / cls / split
                dst.mkdir(parents=True, exist_ok=True)

                # Copy just a few files
                for i, file in enumerate(src.glob("*.off")):
                    if i >= 10:  # Only 10 files per class
                        break
                    import shutil
                    shutil.copy(file, dst / file.name)

        # Process
        process_dataset(
            root_dir=str(limited_dir),
            output_dir=str(output_dir),
            num_points=2048,
            slices=32,
            voxel_size=1.0,
            occupancy_threshold=1,
            method='distance',
            split=split,
            log_file='voxelization_sample.log',
            device='cpu'
        )

        # Cleanup temp
        import shutil
        shutil.rmtree(limited_dir)

    print("\nSample voxelization complete!\n")
    return True


def train_quick_model():
    """Train a model on the sample data."""
    print("="*80)
    print("STEP 3: Training Quick Model (5 epochs)")
    print("="*80)

    from train import train_model
    import argparse

    args = argparse.Namespace(
        data_dir='data/VoxelizedModelNet40_Sample',
        num_classes=3,  # Only 3 classes in sample
        slices=32,
        on_the_fly=False,
        model_type='hybrid',  # Fastest model
        dropout=0.5,
        batch_size=8,  # Small batch for quick test
        learning_rate=1e-3,
        weight_decay=1e-4,
        max_epochs=5,  # Just 5 epochs for quick test
        patience=10,
        gpus=0,  # CPU only for compatibility
        num_workers=0,
        seed=42,
        precision='32',
        log_dir='logs_sample',
        version='quick_test',
        log_embeddings_every=2,
        num_embedding_samples=50
    )

    print("Training with:")
    print(f"  Model: {args.model_type}")
    print(f"  Epochs: {args.max_epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Classes: {args.num_classes}\n")

    try:
        train_model(args)
        print("\nQuick training complete!")
        print("View results with: tensorboard --logdir logs_sample")
        return True
    except Exception as e:
        print(f"Training failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run quick start pipeline."""
    print("\n" + "="*80)
    print("VOXELNET QUICK START")
    print("="*80 + "\n")

    # Check environment
    if not check_environment():
        return

    # Check data
    if not check_data():
        return

    # Ask user what to do
    print("What would you like to do?")
    print("  1. Test voxelization only")
    print("  2. Voxelize sample data (3 classes)")
    print("  3. Full quick start (test + voxelize + train)")
    print("  4. Skip to training (requires voxelized data)")

    choice = input("\nEnter choice (1-4): ").strip()

    if choice == '1':
        run_voxelization_test()

    elif choice == '2':
        if run_voxelization_test():
            voxelize_sample()

    elif choice == '3':
        if run_voxelization_test():
            if voxelize_sample():
                train_quick_model()

    elif choice == '4':
        sample_dir = Path("data/VoxelizedModelNet40_Sample")
        if not sample_dir.exists():
            print(f"Sample data not found at {sample_dir}")
            print("Please run option 2 or 3 first")
        else:
            train_quick_model()

    else:
        print("Invalid choice")

    print("\n" + "="*80)
    print("Quick start complete!")
    print("="*80)


if __name__ == "__main__":
    main()
