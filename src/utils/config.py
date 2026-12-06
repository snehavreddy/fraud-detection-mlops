"""Configuration loading helpers."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]

def load_config() -> dict:
    """Load project YAML configuration and resolve paths from the repository root."""
    with (ROOT / "configs" / "config.yaml").open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    for key, value in config["paths"].items():
        config["paths"][key] = str((ROOT / value).resolve())
    return config
