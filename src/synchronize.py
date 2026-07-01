"""
synchronize.py
---------------
Synchronizes SoLEXS and HEL1OS observations onto a common UTC timeline and
resamples from native (~1 second) cadence down to the target modeling
cadence (default: 1 minute).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from src.logger import get_logger

log = get_logger(__name__)


class Synchronizer:
    def __init__(
        self,
        config: Optional[dict] = None,
        native_resample_rule: str = "1S",
        target_resample_rule: str = "1min",
        interpolation_limit: int = 5,
        missing_value_strategy: str = "interpolate",
        duplicate_keep: str = "first",
    ):
        self.config = config or {}
        processing_cfg = self.config.get("processing", {}) if isinstance(self.config, dict) else {}
        self.native_resample_rule = processing_cfg.get("resample", native_resample_rule)
        self.target_resample_rule = target_resample_rule
        self.interpolation_limit = interpolation_limit
        self.missing_value_strategy = missing_value_strategy
        self.duplicate_keep = duplicate_keep

    def execute(self, context: dict) -> dict:
        solexs_df = context.get("solexs_dataframe")
        hel1os_df = context.get("hel1os_dataframe")
        if solexs_df is None and hel1os_df is None:
            raise ValueError("No SoLEXS/HEL1OS dataframes available for synchronization")
        synchronized = self.synchronize(solexs_df or pd.DataFrame(), hel1os_df or pd.DataFrame())
        context["synchronized_dataframe"] = synchronized
        return context

    def synchronize(self, solexs_df: pd.DataFrame, hel1os_df: pd.DataFrame) -> pd.DataFrame:
        solexs_clean = self._prepare(solexs_df)
        hel1os_clean = self._prepare(hel1os_df)

        if solexs_clean.empty and hel1os_clean.empty:
            log.warning("Both SoLEXS and HEL1OS frames are empty; nothing to synchronize.")
            return pd.DataFrame()

        solexs_resampled = self._resample(solexs_clean, self.native_resample_rule)
        hel1os_resampled = self._resample(hel1os_clean, self.native_resample_rule)

        merged = solexs_resampled.join(hel1os_resampled, how="outer")
        merged = merged.sort_index()

        final = self._resample(merged, self.target_resample_rule)
        final = self._handle_missing(final)
        final.index.name = "timestamp"
        return final.reset_index()

    # ------------------------------------------------------------------
    def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame()
        df = df.copy()
        if "timestamp" not in df.columns:
            log.warning("Frame missing 'timestamp' column; skipping.")
            return pd.DataFrame()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        df = df.dropna(subset=["timestamp"])
        df = df.drop_duplicates(subset="timestamp", keep=self.duplicate_keep)
        df = df.set_index("timestamp").sort_index()
        return df

    def _resample(self, df: pd.DataFrame, rule: str) -> pd.DataFrame:
        if df.empty:
            return df
        numeric_df = df.select_dtypes(include=[np.number])
        return numeric_df.resample(rule).mean()

    def _handle_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        if self.missing_value_strategy == "interpolate":
            return df.interpolate(method="linear", limit=self.interpolation_limit, limit_direction="both")
        elif self.missing_value_strategy == "ffill":
            return df.ffill(limit=self.interpolation_limit)
        elif self.missing_value_strategy == "drop":
            return df.dropna()
        return df