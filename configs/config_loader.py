"""
Configuration loader for experiment management.
Supports YAML config files with inheritance and override capabilities.
"""
import os
import yaml
from pathlib import Path
from typing import Dict, Any, Optional
import copy


class ConfigLoader:
    """Load and merge YAML configuration files."""

    def __init__(self, config_dir: str = "configs"):
        self.config_dir = Path(config_dir)

    def load_config(self, config_path: str, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Load a configuration file with support for inheritance.

        Args:
            config_path: Path to config file (relative to config_dir or absolute)
            overrides: Dictionary of values to override in config

        Returns:
            Merged configuration dictionary
        """
        config_path = Path(config_path)

        # Handle relative paths - only add config_dir if file doesn't exist as-is
        if not config_path.is_absolute() and not config_path.exists():
            config_path = self.config_dir / config_path
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")

        # Load the config file
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)

        # Handle inheritance via _base_ key
        if '_base_' in config:
            base_path = config.pop('_base_')
            base_config = self.load_config(base_path)
            config = self._merge_configs(base_config, config)

        # Apply overrides
        if overrides:
            config = self._apply_overrides(config, overrides)

        # Post-process config
        config = self._post_process(config)

        return config

    def _merge_configs(self, base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
        """
        Deep merge two configuration dictionaries.
        Values in override take precedence over base.
        """
        result = copy.deepcopy(base)

        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = self._merge_configs(result[key], value)
            else:
                result[key] = value

        return result

    def _apply_overrides(self, config: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
        """
        Apply override values to config using dot notation.
        E.g., {'training.max_epochs': 50} sets config['training']['max_epochs'] = 50
        """
        config = copy.deepcopy(config)

        for key, value in overrides.items():
            if '.' in key:
                # Handle nested keys with dot notation
                keys = key.split('.')
                d = config
                for k in keys[:-1]:
                    if k not in d:
                        d[k] = {}
                    d = d[k]
                d[keys[-1]] = value
            else:
                config[key] = value

        return config

    def _post_process(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Post-process configuration after loading."""
        # Auto-calculate input_size from slices
        if 'data' in config and 'slices' in config['data']:
            if 'model' in config and 'architecture' in config['model']:
                config['model']['architecture']['input_size'] = config['data']['slices'] + 1

        # Generate version if not specified
        if 'experiment' in config and config['experiment'].get('version') is None:
            import datetime
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            config['experiment']['version'] = timestamp

        return config

    def save_config(self, config: Dict[str, Any], save_path: str):
        """Save configuration to YAML file."""
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        with open(save_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    def print_config(self, config: Dict[str, Any], indent: int = 0):
        """Pretty print configuration."""
        for key, value in config.items():
            if isinstance(value, dict):
                print("  " * indent + f"{key}:")
                self.print_config(value, indent + 1)
            else:
                print("  " * indent + f"{key}: {value}")


def load_config(config_name: str, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Convenience function to load a configuration.

    Args:
        config_name: Name of config file (e.g., 'base.yaml' or 'configs/base.yaml')
        overrides: Dictionary of override values

    Returns:
        Configuration dictionary

    Example:
        >>> config = load_config('3d_cnn.yaml')
        >>> config = load_config('base.yaml', {'training.max_epochs': 50})
    """
    loader = ConfigLoader()
    return loader.load_config(config_name, overrides)


if __name__ == "__main__":
    # Test config loading
    import sys

    if len(sys.argv) > 1:
        config_file = sys.argv[1]
    else:
        config_file = "base.yaml"

    print(f"Loading config: {config_file}")
    print("=" * 80)

    loader = ConfigLoader()
    config = loader.load_config(config_file)

    print("\nConfiguration:")
    print("=" * 80)
    loader.print_config(config)

    print("\n" + "=" * 80)
    print("Config loaded successfully!")
