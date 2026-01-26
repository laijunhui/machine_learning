from pathlib import Path
import yaml


def load_config(path: str):
    """Load YAML config from `path` and return as dict.

    Paths in the config are returned as strings (not Path objects) to keep
    simple usage in scripts. Use `Path(cfg['data']['raw_path'])` if needed.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    with p.open('r') as f:
        cfg = yaml.safe_load(f)
    return cfg


def resolve_path(base: str, maybe_path: str) -> str:
    """Resolve relative paths against `base` (project root) and return string."""
    base_p = Path(base).resolve()
    return str((base_p / maybe_path).resolve())
