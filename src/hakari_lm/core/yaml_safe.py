from pathlib import Path
from typing import Any

import yaml

DEFAULT_MAX_YAML_BYTES = 1_048_576  # 1 MiB


def safe_load_yaml_mapping(
    path: Path,
    *,
    max_bytes: int = DEFAULT_MAX_YAML_BYTES,
    label: str = "YAML file",
) -> dict[str, Any]:
    """Safely load a bounded YAML mapping while rejecting anchors (&) and aliases (*).

    Defends against CWE-776 (Billion Laughs / YAML entity expansion bombs) and
    unsafe object tags by scanning the ``yaml.SafeLoader`` event stream before
    calling ``yaml.safe_load()``.
    """
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")

    size_bytes = path.stat().st_size
    if size_bytes > max_bytes:
        raise ValueError(
            f"{label} exceeds {max_bytes} byte safety limit (got {size_bytes} bytes)"
        )

    raw_text = path.read_text(encoding="utf-8")
    for event in yaml.parse(raw_text, Loader=yaml.SafeLoader):
        if (
            isinstance(event, yaml.AliasEvent)
            or getattr(event, "anchor", None) is not None
        ):
            raise yaml.YAMLError(
                f"YAML anchors and aliases are disabled in {label} (anti-YAML-bomb)"
            )

    loaded = yaml.safe_load(raw_text)
    if not isinstance(loaded, dict):
        raise ValueError(f"{label} YAML root must be a mapping")
    return loaded
