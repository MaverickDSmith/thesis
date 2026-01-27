"""
Example script demonstrating config system usage.
Shows how to load, modify, and use configs for reproducible experiments.
"""
from configs.config_loader import load_config, ConfigLoader
from pathlib import Path


def example_basic_usage():
    """Basic config loading."""
    print("="*80)
    print("Example 1: Basic Config Loading")
    print("="*80)

    # Load a config file
    config = load_config('configs/base.yaml')

    print(f"Experiment name: {config['experiment']['name']}")
    print(f"Model type: {config['model']['type']}")
    print(f"Batch size: {config['data']['dataloader']['batch_size']}")
    print(f"Max epochs: {config['training']['max_epochs']}")
    print()


def example_with_overrides():
    """Config loading with overrides."""
    print("="*80)
    print("Example 2: Config with Overrides")
    print("="*80)

    # Load config with overrides
    overrides = {
        'training.max_epochs': 50,
        'data.dataloader.batch_size': 16,
        'model.type': 'hybrid'
    }

    config = load_config('configs/base.yaml', overrides)

    print("After applying overrides:")
    print(f"Model type: {config['model']['type']}")
    print(f"Batch size: {config['data']['dataloader']['batch_size']}")
    print(f"Max epochs: {config['training']['max_epochs']}")
    print()


def example_inheritance():
    """Config inheritance."""
    print("="*80)
    print("Example 3: Config Inheritance")
    print("="*80)

    # Load a config that inherits from base
    config = load_config('configs/3d_cnn.yaml')

    print("3D CNN config (inherits from base):")
    print(f"Experiment name: {config['experiment']['name']}")
    print(f"Model type: {config['model']['type']}")
    print(f"Batch size: {config['data']['dataloader']['batch_size']}")
    print(f"Channels: {config['model']['architecture']['3d']['channels']}")
    print()


def example_save_config():
    """Save a config."""
    print("="*80)
    print("Example 4: Save Modified Config")
    print("="*80)

    # Load and modify config
    config = load_config('configs/base.yaml')
    config['experiment']['name'] = 'my_custom_experiment'
    config['training']['max_epochs'] = 200

    # Save to new file
    loader = ConfigLoader()
    output_path = 'configs/my_experiment.yaml'
    loader.save_config(config, output_path)

    print(f"Saved modified config to: {output_path}")
    print()


def example_access_nested():
    """Access nested config values."""
    print("="*80)
    print("Example 5: Access Nested Values")
    print("="*80)

    config = load_config('configs/base.yaml')

    # Access nested values
    print("DataLoader configuration:")
    print(f"  batch_size: {config['data']['dataloader']['batch_size']}")
    print(f"  num_workers: {config['data']['dataloader']['num_workers']}")
    print(f"  persistent_workers: {config['data']['dataloader']['persistent_workers']}")
    print(f"  pin_memory: {config['data']['dataloader']['pin_memory']}")
    print(f"  prefetch_factor: {config['data']['dataloader']['prefetch_factor']}")
    print()

    print("Optimizer configuration:")
    print(f"  type: {config['training']['optimizer']['type']}")
    print(f"  learning_rate: {config['training']['optimizer']['learning_rate']}")
    print(f"  weight_decay: {config['training']['optimizer']['weight_decay']}")
    print()


def example_print_full_config():
    """Print entire config."""
    print("="*80)
    print("Example 6: Print Full Config")
    print("="*80)

    loader = ConfigLoader()
    config = loader.load_config('configs/quick_test.yaml')

    print("Full configuration:")
    print("-"*80)
    loader.print_config(config)
    print()


def example_reproducibility_setup():
    """Setup for reproducible experiment."""
    print("="*80)
    print("Example 7: Reproducibility Setup")
    print("="*80)

    config = load_config('configs/base.yaml', {
        'seed': 42,
        'system.deterministic': True,
        'system.benchmark': False,
        'data.dataloader.num_workers': 0,
        'experiment.name': 'reproducible_experiment',
        'experiment.notes': 'Experiment with full determinism enabled for reproducibility'
    })

    print("Reproducibility settings:")
    print(f"  Seed: {config['seed']}")
    print(f"  Deterministic: {config['system']['deterministic']}")
    print(f"  Benchmark: {config['system']['benchmark']}")
    print(f"  Num workers: {config['data']['dataloader']['num_workers']}")
    print()
    print("Note: Deterministic mode may be slower but ensures reproducible results")
    print()


def example_hyperparameter_sweep():
    """Example of parameter sweep."""
    print("="*80)
    print("Example 8: Hyperparameter Sweep")
    print("="*80)

    learning_rates = [0.001, 0.0005, 0.0001]
    batch_sizes = [16, 32, 64]

    configs = []
    for lr in learning_rates:
        for bs in batch_sizes:
            config = load_config('configs/base.yaml', {
                'training.optimizer.learning_rate': lr,
                'data.dataloader.batch_size': bs,
                'experiment.name': f'sweep_lr{lr}_bs{bs}'
            })
            configs.append(config)

    print(f"Generated {len(configs)} configurations for sweep:")
    for i, cfg in enumerate(configs):
        print(f"  {i+1}. {cfg['experiment']['name']} - "
              f"LR={cfg['training']['optimizer']['learning_rate']}, "
              f"BS={cfg['data']['dataloader']['batch_size']}")
    print()


def main():
    """Run all examples."""
    print("\n" + "="*80)
    print("CONFIG SYSTEM USAGE EXAMPLES")
    print("="*80 + "\n")

    example_basic_usage()
    example_with_overrides()
    example_inheritance()
    example_access_nested()
    example_reproducibility_setup()
    example_hyperparameter_sweep()
    example_print_full_config()

    print("="*80)
    print("All examples completed!")
    print("="*80)
    print("\nTo train with a config:")
    print("  python train_with_config.py --config configs/3d_cnn.yaml")
    print("\nTo override values:")
    print("  python train_with_config.py --config configs/base.yaml \\")
    print("      --override training.max_epochs=50 model.type=hybrid")
    print()


if __name__ == "__main__":
    main()
