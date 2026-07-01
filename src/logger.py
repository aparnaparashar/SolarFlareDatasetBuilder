from __future__ import annotations

from pathlib import Path
from typing import Optional

from src.utils import get_logger as _get_logger


def get_logger(name: str, log_dir: str | Path = "logs", level: int = 20):
    """Compatibility wrapper used by pipeline modules that expect src.logger."""
    return _get_logger(name, log_dir=log_dir, level=level)


__all__ = ["get_logger"]
