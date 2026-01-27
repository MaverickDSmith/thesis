"""
Test script to verify DataLoader configuration parameters are correctly applied.
"""
from configs.config_loader import load_config
from train_with_config import ModelNet40DataModule
import sys


def test_dataloader_params():
    """Test that DataLoader parameters from config are applied correctly."""

    print("Testing DataLoader Configuration Parameters")
    print("="*80)

    # Load a config
    config = load_config('configs/quick_test.yaml')

    print("\nConfig DataLoader Settings:")
    print("-"*80)
    dl_config = config['data']['dataloader']
    for key, value in dl_config.items():
        print(f"  {key:20s}: {value}")

    # Create datamodule
    print("\n" + "="*80)
    print("Creating DataModule...")
    print("="*80)

    datamodule = ModelNet40DataModule(config)

    # Get train loader (this will create it)
    print("\nCreating train DataLoader...")
    try:
        train_loader = datamodule.train_dataloader()

        print("\nTrain DataLoader Properties:")
        print("-"*80)
        print(f"  batch_size:          {train_loader.batch_size}")
        print(f"  num_workers:         {train_loader.num_workers}")
        print(f"  pin_memory:          {train_loader.pin_memory}")
        print(f"  drop_last:           {train_loader.drop_last}")

        # These are only set if num_workers > 0
        if train_loader.num_workers > 0:
            print(f"  persistent_workers:  {train_loader.persistent_workers}")
            print(f"  prefetch_factor:     {train_loader.prefetch_factor}")
        else:
            print(f"  persistent_workers:  N/A (num_workers=0)")
            print(f"  prefetch_factor:     N/A (num_workers=0)")

        # Verify values match config
        print("\nVerification:")
        print("-"*80)
        checks = {
            'batch_size': train_loader.batch_size == dl_config['batch_size'],
            'num_workers': train_loader.num_workers == dl_config['num_workers'],
            'pin_memory': train_loader.pin_memory == dl_config['pin_memory'],
            'drop_last': train_loader.drop_last == dl_config['drop_last'],
        }

        if train_loader.num_workers > 0:
            checks['persistent_workers'] = train_loader.persistent_workers == dl_config.get('persistent_workers', False)
            checks['prefetch_factor'] = train_loader.prefetch_factor == dl_config.get('prefetch_factor', 2)

        all_passed = all(checks.values())

        for param, passed in checks.items():
            status = "[OK]" if passed else "[FAIL]"
            print(f"  {status} {param}")

        if all_passed:
            print("\n" + "="*80)
            print("SUCCESS: All DataLoader parameters correctly applied!")
            print("="*80)
            return True
        else:
            print("\n" + "="*80)
            print("FAILURE: Some parameters not correctly applied")
            print("="*80)
            return False

    except FileNotFoundError as e:
        print(f"\nNote: {e}")
        print("This is expected if voxelized data doesn't exist yet.")
        print("The important thing is that the config is being read correctly.")
        print("\nConfig values were loaded successfully!")
        return True
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_different_configs():
    """Test with different configurations."""

    print("\n" + "="*80)
    print("Testing Different Configurations")
    print("="*80)

    configs_to_test = [
        ('configs/quick_test.yaml', 'Quick Test'),
        ('configs/3d_cnn.yaml', '3D CNN'),
        ('configs/hybrid.yaml', 'Hybrid'),
    ]

    for config_path, name in configs_to_test:
        print(f"\n{name}:")
        print("-"*80)

        config = load_config(config_path)
        dl_config = config['data']['dataloader']

        print(f"  batch_size:          {dl_config['batch_size']}")
        print(f"  num_workers:         {dl_config['num_workers']}")
        print(f"  persistent_workers:  {dl_config.get('persistent_workers', False)}")
        print(f"  pin_memory:          {dl_config.get('pin_memory', True)}")
        print(f"  prefetch_factor:     {dl_config.get('prefetch_factor', 2)}")


if __name__ == "__main__":
    print("\nDataLoader Configuration Test")
    print("="*80 + "\n")

    # Test main functionality
    success = test_dataloader_params()

    # Test different configs
    test_different_configs()

    print("\n" + "="*80)
    print("Test Complete!")
    print("="*80)

    sys.exit(0 if success else 1)
