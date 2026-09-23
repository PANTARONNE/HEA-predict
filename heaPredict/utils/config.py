"""Configuration loading with recursive single-parent ``defaults`` inheritance."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def _deep_update(base: dict, override: dict) -> dict:
    """Recursively merge override into base (in place) and return base."""
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path: str | Path) -> dict[str, Any]:
    """Load YAML by recursively resolving one ``defaults`` parent per file.

    The `defaults` value is a path relative to the config file's directory.
    Keys in the child override keys in the parent (deep merge).
    """
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    parent_ref = cfg.pop("defaults", None)
    if parent_ref is None:
        return cfg

    parent_path = (path.parent / parent_ref).resolve()
    parent = load_config(parent_path)
    merged = _deep_update(copy.deepcopy(parent), cfg)
    return merged


def get(cfg: dict, dotted_key: str, default: Any = None) -> Any:
    """Fetch a nested value via a dotted key, e.g. get(cfg, 'optim.lr')."""
    node: Any = cfg
    for part in dotted_key.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def set_by_dotted_key(cfg: dict, dotted_key: str, value: Any) -> None:
    """Overwrite an EXISTING nested value via a dotted key, e.g. 'optim.lr'.

    The key must already resolve, so a typo raises instead of silently adding a
    setting the code never reads. This is the inverse of ``get``.
    """
    parts = dotted_key.split(".")
    node: Any = cfg
    for depth, part in enumerate(parts[:-1]):
        if not isinstance(node, dict) or part not in node:
            raise KeyError(
                f"unknown config path {dotted_key!r}: "
                f"{'.'.join(parts[:depth + 1])!r} does not exist"
            )
        node = node[part]
    leaf = parts[-1]
    if not isinstance(node, dict) or leaf not in node:
        raise KeyError(f"unknown config path {dotted_key!r}")
    node[leaf] = value


def apply_overrides(cfg: dict, overrides: list[str] | None) -> dict:
    """Apply ``key.path=value`` CLI overrides in place and return the config.

    Values are parsed as YAML so ``3`` becomes an int, ``true`` a bool and
    ``rbf`` a string, matching how the same value would read from a YAML file.
    """
    for item in overrides or []:
        key, separator, raw = item.partition("=")
        if not separator:
            raise ValueError(f"--set expects key.path=value, got {item!r}")
        set_by_dotted_key(cfg, key.strip(), yaml.safe_load(raw))
    return cfg
