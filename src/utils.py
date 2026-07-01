"""
utils.py
Shared utilities for the SolarFlareDatasetBuilder pipeline.

Provides:
    - Config: YAML-backed configuration loader with dotted-key access
    - get_logger: consistent logging setup (console + rotating file)
    - file discovery helpers (recursive search by extension, no depth limit)
    - filesystem helpers (ensure_dir, safe_read_csv, safe_to_csv)
    - reproducibility helper (set_seed)
    - dynamic column matching helper, used by readers/labelers so exact
      FITS/CSV column names never need to be hardcoded
"""

from __future__ import annotations

import logging
import logging.handlers
import random
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
import yaml


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
class Config:
    """
    Thin wrapper around a YAML config file with dotted-path access.

    Example
    -------
    >>> cfg = Config("config/config.yaml")
    >>> cfg.get("paths.raw_solexs")
    'data/raw/solexs'
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Config file not found: {self.path}")
        with open(self.path, "r") as f:
            self._data: Dict[str, Any] = yaml.safe_load(f) or {}

    def get(self, dotted_key: str, default: Any = None) -> Any:
        node: Any = self._data
        for part in dotted_key.split("."):
            if isinstance(node, dict) and part in node:
                node = node[part]
            else:
                return default
        return node

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def as_dict(self) -> Dict[str, Any]:
        return self._data

    def resolve_path(self, dotted_key: str, default: Optional[str] = None) -> Path:
        """Resolve a config path value relative to the project root."""
        raw = self.get(dotted_key, default)
        if raw is None:
            raise KeyError(f"Path key '{dotted_key}' missing from config and no default given")
        p = Path(raw)
        if p.is_absolute():
            return p
        # config.yaml lives in <project_root>/config/, so project root is
        # its parent's parent.
        project_root = self.path.parent.parent if self.path.parent.name == "config" else Path.cwd()
        return project_root / p


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
def get_logger(name: str, log_dir: str | Path = "logs", level: int = logging.INFO) -> logging.Logger:
    """
    Create (or fetch) a logger that writes to both stdout and a rotating
    file under `log_dir`. Safe to call repeatedly with the same `name`;
    handlers are only attached once.
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(level)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    logger.addHandler(console)

    try:
        log_dir_path = Path(log_dir)
        log_dir_path.mkdir(parents=True, exist_ok=True)
        file_handler = logging.handlers.RotatingFileHandler(
            log_dir_path / f"{name}.log", maxBytes=5_000_000, backupCount=5
        )
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)
    except OSError:
        logger.warning("Could not create log directory '%s'; file logging disabled.", log_dir)

    logger.propagate = False
    return logger


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
def set_seed(seed: int = 42) -> None:
    """Seed all sources of randomness used anywhere in the pipeline."""
    random.seed(seed)
    np.random.seed(seed)


# --------------------------------------------------------------------------- #
# Filesystem helpers
# --------------------------------------------------------------------------- #
def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def find_files(root: str | Path, patterns: Sequence[str]) -> List[Path]:
    """
    Recursively find files under `root` matching any of the given glob
    patterns (e.g. ["*.lc.gz", "*.gti.gz"]). No depth limit -- this is what
    lets the extractor/readers cope with the nested
    ZIP -> daily ZIP -> SDD1/SDD2 -> *.gz structure without hardcoding depth.
    """
    root = Path(root)
    if not root.exists():
        return []
    found: List[Path] = []
    for pattern in patterns:
        found.extend(root.rglob(pattern))
    seen = set()
    unique: List[Path] = []
    for f in found:
        if f not in seen:
            seen.add(f)
            unique.append(f)
    return sorted(unique)


def safe_read_csv(path: str | Path, **kwargs) -> Optional[pd.DataFrame]:
    """Read a CSV, returning None (and logging) instead of raising on failure."""
    logger = logging.getLogger("utils")
    try:
        return pd.read_csv(path, **kwargs)
    except (FileNotFoundError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        logger.error("Failed to read CSV '%s': %s", path, exc)
        return None


def safe_to_csv(df: pd.DataFrame, path: str | Path, **kwargs) -> bool:
    """Write a CSV, returning False (and logging) instead of raising on failure."""
    logger = logging.getLogger("utils")
    try:
        ensure_dir(Path(path).parent)
        index = kwargs.pop("index", False)
        df.to_csv(path, index=index, **kwargs)
        return True
    except OSError as exc:
        logger.error("Failed to write CSV '%s': %s", path, exc)
        return False


# --------------------------------------------------------------------------- #
# Dynamic column discovery
# --------------------------------------------------------------------------- #
def match_column(columns: Iterable[str], candidates: Sequence[str]) -> Optional[str]:
    """
    Find the first column in `columns` whose lowercased name contains any
    of the lowercased `candidates` substrings. Candidates are checked in
    priority order. Used so readers/labelers never hardcode exact
    FITS/CSV column names, since header naming varies between archive
    versions.

    Example
    -------
    >>> match_column(["TIME", "RATE", "CHANNEL"], ["time", "timestamp"])
    'TIME'
    """
    cols_lower = {c: c.lower() for c in columns}
    for cand in candidates:
        cand_l = cand.lower()
        for original, lowered in cols_lower.items():
            if cand_l in lowered:
                return original
    return None


def require_columns(df: pd.DataFrame, required: Sequence[str], context: str = "") -> None:
    """Raise a clear ValueError if any required column is absent."""
    missing = [c for c in required if c not in df.columns]
    if missing:
        suffix = f" in {context}" if context else ""
        raise ValueError(f"Missing required columns {missing}{suffix}. Present columns: {list(df.columns)}")