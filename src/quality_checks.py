"""
quality_checks.py
------------------
Generates per-row quality metadata: missing_flag, quality_flag, gti_flag,
detector_flag, snr, saturation_flag.

These flags travel with the synchronized dataset so downstream feature
engineering and modeling can weight or filter unreliable samples instead of
silently trusting every row.
"""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from src.logger import get_logger

log = get_logger(__name__)


class QualityChecker:
    def __init__(
        self,
        config: dict = None,
        saturation_percentile: float = 99.5,
        snr_rolling_window: int = 60,
        min_valid_fraction_for_quality: float = 0.5,
        value_columns: List[str] = None,
    ):
        self.config = config or {}
        self.saturation_percentile = saturation_percentile
        self.snr_rolling_window = snr_rolling_window
        self.min_valid_fraction_for_quality = min_valid_fraction_for_quality
        self.value_columns = value_columns or [
            "sdd1_counts", "sdd2_counts", "mean_counts",
            "cdte1", "cdte2", "czt1", "czt2",
        ]

    def execute(self, context: dict) -> dict:
        df = context.get("synchronized_dataframe")
        if df is None:
            raise ValueError("No synchronized dataframe available for quality checks")
        context["quality_checked_dataframe"] = self.annotate(df)
        return context

    def annotate(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df

        df = df.copy()
        present_cols = [c for c in self.value_columns if c in df.columns]

        df["missing_flag"] = df[present_cols].isna().any(axis=1).astype(int) if present_cols else 0

        # GTI flag: 1 if the row survived GTI filtering upstream (i.e. any
        # SoLEXS value present); rows that are pure-NaN for SoLEXS columns
        # after synchronization are treated as outside GTI.
        solexs_cols = [c for c in ["sdd1_counts", "sdd2_counts"] if c in df.columns]
        if solexs_cols:
            df["gti_flag"] = df[solexs_cols].notna().any(axis=1).astype(int)
        else:
            df["gti_flag"] = 1

        # Detector flag: 1 if at least one detector (either instrument) reported data
        detector_cols = present_cols
        if detector_cols:
            df["detector_flag"] = df[detector_cols].notna().any(axis=1).astype(int)
        else:
            df["detector_flag"] = 0

        # SNR per numeric column of interest -> take the mean SNR across
        # available channels as a single representative signal quality metric.
        snr_components = []
        for col in present_cols:
            snr_components.append(self._rolling_snr(df[col]))
        df["snr"] = np.nanmean(np.vstack(snr_components), axis=0) if snr_components else np.nan

        # Saturation flag: value exceeds the configured percentile threshold
        # for its own column, for any channel.
        saturation_any = np.zeros(len(df), dtype=bool)
        for col in present_cols:
            series = df[col]
            if series.notna().sum() == 0:
                continue
            threshold = np.nanpercentile(series, self.saturation_percentile)
            saturation_any |= (series > threshold).fillna(False).to_numpy()
        df["saturation_flag"] = saturation_any.astype(int)

        # Overall composite quality_flag: 1 = good, 0 = suspect
        valid_fraction = df[present_cols].notna().mean(axis=1) if present_cols else pd.Series(1.0, index=df.index)
        df["quality_flag"] = (
            (valid_fraction >= self.min_valid_fraction_for_quality)
            & (df["gti_flag"] == 1)
            & (df["saturation_flag"] == 0)
        ).astype(int)

        return df

    def _rolling_snr(self, series: pd.Series) -> np.ndarray:
        rolling_mean = series.rolling(self.snr_rolling_window, min_periods=1).mean()
        rolling_std = series.rolling(self.snr_rolling_window, min_periods=1).std()
        with np.errstate(divide="ignore", invalid="ignore"):
            snr = rolling_mean / rolling_std.replace(0, np.nan)
        return snr.to_numpy()