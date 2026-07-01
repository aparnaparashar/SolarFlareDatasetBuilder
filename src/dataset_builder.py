"""
dataset_builder.py
Combines synchronized, feature-engineered SoLEXS + HEL1OS data with flare
labels into the final ML-ready dataset artifacts:

    outputs/master_dataset.csv   - full table: timestamp, all engineered
                                    features, quality flags, and labels
    outputs/feature_matrix.csv   - numeric feature columns + label columns
                                    only, ready for direct model consumption

Design goals: never silently drop rows/columns without logging, validate
schema and data health before writing, and keep everything deterministic
given the same inputs (no randomness anywhere in this module).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pandas as pd

from src.utils import ensure_dir, require_columns, safe_to_csv

logger = logging.getLogger("dataset_builder")

DEFAULT_LABEL_COLUMNS: Sequence[str] = (
    "flare_class",
    "minutes_to_onset",
    "flare_in_next_5",
    "flare_in_next_10",
    "flare_in_next_20",
    "flare_in_next_30",
    "flare_in_next_60",
)


class DatasetBuilder:
    """
    Merges feature frames from multiple sources on a shared timestamp
    column and attaches labels, producing the master dataset and a
    numeric-only feature matrix.
    """

    def __init__(self, config: dict | None = None, output_dir: str | Path | None = None, timestamp_col: str = "timestamp"):
        self.config = config or {}
        paths_cfg = self.config.get("paths", {}) if isinstance(self.config, dict) else {}
        self.output_dir = ensure_dir(output_dir or paths_cfg.get("output", "outputs"))
        self.processed_dir = ensure_dir(paths_cfg.get("processed_dir", "data/processed"))
        self.timestamp_col = timestamp_col

    def execute(self, context: dict) -> dict:
        frames = {}
        if context.get("feature_engineered_dataframe") is not None:
            frames["feature_engineered"] = context["feature_engineered_dataframe"]
        if context.get("labeled_dataframe") is not None:
            labels = context["labeled_dataframe"][[self.timestamp_col, "flare_class", "minutes_to_onset", "flare_in_next_5", "flare_in_next_10", "flare_in_next_20", "flare_in_next_30", "flare_in_next_60"]]
        else:
            labels = None

        result = self.build(frames, labels=labels)
        context["master_dataset_path"] = self.output_dir / "master_dataset.csv"
        context["feature_matrix_path"] = self.output_dir / "feature_matrix.csv"
        context["master_dataset"] = result["master_dataset"]
        context["feature_matrix"] = result["feature_matrix"]
        return context

    # ------------------------------------------------------------------ #
    def merge_sources(self, frames: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Outer-merge a dict of {source_name: dataframe} on timestamp.
        Column name collisions across sources are prefixed with the
        source name to avoid one source silently overwriting another's
        feature (e.g. a "mean_counts" column produced by both SoLEXS and
        HEL1OS feature engineering).
        """
        if not frames:
            raise ValueError("No feature frames provided to merge_sources().")

        merged: Optional[pd.DataFrame] = None
        for name, df in frames.items():
            require_columns(df, [self.timestamp_col], context=f"source '{name}'")
            df = df.copy()
            df[self.timestamp_col] = pd.to_datetime(df[self.timestamp_col], utc=True)

            if merged is None:
                merged = df
                continue

            overlap = (set(df.columns) & set(merged.columns)) - {self.timestamp_col}
            if overlap:
                rename_map = {c: f"{name}_{c}" for c in overlap}
                df = df.rename(columns=rename_map)
                logger.info("Renamed overlapping columns from source '%s': %s", name, rename_map)

            before = len(merged)
            merged = pd.merge(merged, df, on=self.timestamp_col, how="outer")
            logger.info(
                "Merged source '%s': %d rows -> %d rows after outer join.",
                name, before, len(merged),
            )

        merged = merged.sort_values(self.timestamp_col).reset_index(drop=True)
        return merged

    # ------------------------------------------------------------------ #
    def attach_labels(self, features: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
        require_columns(features, [self.timestamp_col], context="features")
        require_columns(labels, [self.timestamp_col], context="labels")
        merged = pd.merge(features, labels, on=self.timestamp_col, how="left", suffixes=("", "_label"))
        if "flare_class" in merged.columns:
            missing_labels = int(merged["flare_class"].isna().sum())
            if missing_labels:
                logger.warning("%d rows have no matching label after merge.", missing_labels)
        return merged

    # ------------------------------------------------------------------ #
    def validate(self, df: pd.DataFrame) -> Dict[str, object]:
        """Compute and log basic data-health statistics; never raises."""
        stats = {
            "n_rows": len(df),
            "n_cols": len(df.columns),
            "duplicate_timestamps": int(df[self.timestamp_col].duplicated().sum()) if self.timestamp_col in df else None,
            "n_missing_by_col": df.isna().sum().to_dict(),
            "time_range": (
                str(df[self.timestamp_col].min()) if len(df) and self.timestamp_col in df else None,
                str(df[self.timestamp_col].max()) if len(df) and self.timestamp_col in df else None,
            ),
        }
        if stats["duplicate_timestamps"]:
            logger.warning("Found %d duplicate timestamps in dataset.", stats["duplicate_timestamps"])
        high_missing = {c: n for c, n in stats["n_missing_by_col"].items() if len(df) and n > 0.5 * len(df)}
        if high_missing:
            logger.warning("Columns with >50%% missing values: %s", list(high_missing.keys()))
        logger.info(
            "Validated dataset: %d rows, %d columns, span %s -> %s",
            stats["n_rows"], stats["n_cols"], stats["time_range"][0], stats["time_range"][1],
        )
        return stats

    # ------------------------------------------------------------------ #
    def build_feature_matrix(
        self,
        df: pd.DataFrame,
        drop_columns: Sequence[str] = (),
        label_columns: Sequence[str] = DEFAULT_LABEL_COLUMNS,
    ) -> pd.DataFrame:
        """
        Produce a numeric-only feature matrix: drops timestamp and any
        other non-numeric metadata columns, but always retains declared
        label columns (flare_class is kept even though it is categorical,
        since it's the primary classification target).
        """
        drop_set = set(drop_columns) | {self.timestamp_col}
        keep_cols: List[str] = []
        for col in df.columns:
            if col in drop_set:
                continue
            if col in label_columns:
                keep_cols.append(col)
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                keep_cols.append(col)
            else:
                logger.info("Dropping non-numeric, non-label column from feature matrix: '%s'", col)
        return df[keep_cols].copy()

    # ------------------------------------------------------------------ #
    def build(
        self,
        feature_frames: Dict[str, pd.DataFrame],
        labels: Optional[pd.DataFrame] = None,
        drop_from_matrix: Sequence[str] = (),
    ) -> Dict[str, pd.DataFrame]:
        """
        Full build: merge sources -> attach labels -> validate -> write
        master_dataset.csv and feature_matrix.csv. Returns both frames so
        callers (e.g. run_pipeline.py, split_dataset.py) can chain
        further processing without re-reading from disk.
        """
        master = self.merge_sources(feature_frames)
        if labels is not None:
            master = self.attach_labels(master, labels)

        self.validate(master)

        feature_matrix = self.build_feature_matrix(master, drop_columns=drop_from_matrix)

        ok_master = safe_to_csv(master, self.output_dir / "master_dataset.csv")
        ok_matrix = safe_to_csv(feature_matrix, self.output_dir / "feature_matrix.csv")
        ok_master_processed = safe_to_csv(master, self.processed_dir / "master_dataset.csv")
        ok_matrix_processed = safe_to_csv(feature_matrix, self.processed_dir / "feature_matrix.csv")
        if ok_master and ok_matrix and ok_master_processed and ok_matrix_processed:
            logger.info(
                "Wrote master_dataset.csv (%d rows x %d cols) and feature_matrix.csv "
                "(%d rows x %d cols) to '%s' and '%s'.",
                len(master), len(master.columns),
                len(feature_matrix), len(feature_matrix.columns), self.output_dir, self.processed_dir,
            )
        else:
            logger.error("Failed to write one or more dataset outputs to '%s' or '%s'.", self.output_dir, self.processed_dir)

        return {"master_dataset": master, "feature_matrix": feature_matrix}