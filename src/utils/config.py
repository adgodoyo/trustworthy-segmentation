"""YAML config loader with CLI override support."""
import yaml
import argparse
from pathlib import Path
from copy import deepcopy


def load_config(config_path: str) -> dict:
    """Load YAML config file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def deep_update(base: dict, override: dict) -> dict:
    """Recursively update base dict with override dict."""
    result = deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_update(result[key], value)
        else:
            result[key] = value
    return result


def get_config(args=None) -> dict:
    """Load config from YAML and apply CLI overrides."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/default.yaml')
    parser.add_argument('--data-root', type=str, default=None)
    parser.add_argument('--modality', type=str, default='ct_256')
    parser.add_argument('--split', type=str, default=None)
    parser.add_argument('--checkpoint', type=str, default=None)
    parsed, _ = parser.parse_known_args(args)

    config = load_config(parsed.config)

    if parsed.data_root:
        config['data']['root'] = parsed.data_root
    if parsed.modality:
        config['modality'] = parsed.modality
    if parsed.split:
        config['split'] = parsed.split
    if parsed.checkpoint:
        config['checkpoint'] = parsed.checkpoint

    if config['data']['root'] is None:
        import os
        env_root = os.environ.get('DATA_ROOT')
        if env_root:
            config['data']['root'] = env_root

    return config


class ConfigDict(dict):
    """Dict that supports attribute access."""
    def __getattr__(self, key):
        try:
            val = self[key]
            if isinstance(val, dict):
                return ConfigDict(val)
            return val
        except KeyError:
            raise AttributeError(key)
