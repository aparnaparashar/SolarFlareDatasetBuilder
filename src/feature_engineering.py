"""
feature_engineering.py
-----------------------
Generates the full physics-informed feature set described in the project
specification:

  SoLEXS:   flux, rolling stats, derivatives, CUSUM, RMS, MAD, skew, kurtosis,
            wavelet energy, spectral/sample/approximate entropy, peak
            width/prominence, rise/decay time.
  HEL1OS:   per-band values, detector sum, hardness ratio, band ratios,
            peak counts.
  Fusion:   soft/hard ratio, cross-correlation, DTW distance, lag,
            coincidence score, correlation coefficient.
  Temporal: minute, hour, day, day-of-year, solar rotation index.

All routines are implemented directly on top of numpy/scipy/pywt so the
module has no dependency on less common third-party entropy/DTW packages.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
import pywt
from scipy import stats
from scipy.signal import find_peaks, peak_prominences, peak_widths

from src.logger import get_logger

log = get_logger(__name__)


# =============================================================================
# Standalone numerical primitives
# =============================================================================
def _sample_entropy(x: np.ndarray, m: int = 2, r: float = None) -> float:
    """Sample entropy (SampEn) of a 1-D signal."""
    x = x[~np.isnan(x)]
    n = len(x)
    if n < m + 2:
        return np.nan
    if r is None:
        r = 0.2 * np.std(x)
    if r == 0:
        return np.nan

    def _phi(m_len: int) -> int:
        count = 0
        templates = np.array([x[i:i + m_len] for i in range(n - m_len + 1)])
        for i in range(len(templates)):
            dist = np.max(np.abs(templates - templates[i]), axis=1)
            count += np.sum(dist <= r) - 1  # exclude self-match
        return count

    b = _phi(m)
    a = _phi(m + 1)
    if b == 0 or a == 0:
        return np.nan
    return -np.log(a / b)


def _approximate_entropy(x: np.ndarray, m: int = 2, r: float = None) -> float:
    """Approximate entropy (ApEn) of a 1-D signal."""
    x = x[~np.isnan(x)]
    n = len(x)
    if n < m + 2:
        return np.nan
    if r is None:
        r = 0.2 * np.std(x)
    if r == 0:
        return np.nan

    def _phi(m_len: int) -> float:
        templates = np.array([x[i:i + m_len] for i in range(n - m_len + 1)])
        count = np.array([
            np.sum(np.max(np.abs(templates - t), axis=1) <= r) for t in templates
        ])
        c = count / (n - m_len + 1)
        return np.mean(np.log(c[c > 0]))

    return _phi(m) - _phi(m + 1)


def _spectral_entropy(x: np.ndarray, sf: float = 1.0) -> float:
    """Shannon entropy of the normalized power spectral density."""
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 4:
        return np.nan
    freqs = np.fft.rfftfreq(n, d=1.0 / sf)
    psd = np.abs(np.fft.rfft(x)) ** 2
    psd_norm = psd / np.sum(psd) if np.sum(psd) > 0 else psd
    psd_norm = psd_norm[psd_norm > 0]
    if len(psd_norm) == 0:
        return np.nan
    return float(-np.sum(psd_norm * np.log2(psd_norm)) / np.log2(len(freqs) if len(freqs) > 1 else 2))


def _wavelet_energy(x: np.ndarray, wavelet: str = "db4", level: int = 3) -> float:
    x = x[~np.isnan(x)]
    if len(x) < 2 ** level:
        return np.nan
    try:
        coeffs = pywt.wavedec(x, wavelet, level=level)
        return float(np.sum([np.sum(c ** 2) for c in coeffs]))
    except Exception:  # noqa: BLE001
        return np.nan


def _cusum(x: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Cumulative sum control chart statistic relative to the running mean."""
    x = np.asarray(x, dtype=float)
    mean = np.nanmean(x)
    deviations = np.nan_to_num(x - mean, nan=0.0)
    cusum_pos = np.zeros(len(x))
    running = 0.0
    for i, d in enumerate(deviations):
        running = max(0.0, running + d - threshold)
        cusum_pos[i] = running
    return cusum_pos


def _simple_dtw(a: np.ndarray, b: np.ndarray, radius: int = None) -> float:
    """Plain O(n*m) dynamic time warping distance (Euclidean local cost),
    used only over rolling windows so complexity stays bounded."""
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return np.nan
    cost = np.full((n + 1, m + 1), np.inf)
    cost[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d = abs(a[i - 1] - b[j - 1])
            cost[i, j] = d + min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])
    return float(cost[n, m])


def _best_lag_cross_correlation(a: np.ndarray, b: np.ndarray, max_lag: int) -> "tuple[float, int]":
    """Returns (max correlation, lag-at-max) between two equal-length series,
    searching lags in [-max_lag, max_lag]."""
    a = np.nan_to_num(a - np.nanmean(a))
    b = np.nan_to_num(b - np.nanmean(b))
    best_corr, best_lag = -np.inf, 0
    n = len(a)
    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            seg_a, seg_b = a[-lag:], b[: n + lag]
        elif lag > 0:
            seg_a, seg_b = a[: n - lag], b[lag:]
        else:
            seg_a, seg_b = a, b
        if len(seg_a) < 2:
            continue
        denom = (np.std(seg_a) * np.std(seg_b))
        corr = np.dot(seg_a, seg_b) / (len(seg_a) * denom) if denom > 0 else 0.0
        if corr > best_corr:
            best_corr, best_lag = corr, lag
    return best_corr, best_lag


# =============================================================================
# Feature Engineer
# =============================================================================
class FeatureEngineer:
    def __init__(
        self,
        config: Optional[dict] = None,
        rolling_windows: List[int] = None,
        cusum_threshold: float = 0.5,
        entropy_embedding_dim: int = 2,
        entropy_tolerance_fraction: float = 0.2,
        peak_prominence_min: float = 0.1,
        fusion_max_lag: int = 10,
        solar_rotation_days: float = 27.2753,
        rolling_window_for_windowed_features: int = 30,
    ):
        self.config = config or {}
        self.rolling_windows = rolling_windows or [5, 15, 30, 60]
        self.cusum_threshold = cusum_threshold
        self.entropy_m = entropy_embedding_dim
        self.entropy_r_fraction = entropy_tolerance_fraction
        self.peak_prominence_min = peak_prominence_min
        self.fusion_max_lag = fusion_max_lag
        self.solar_rotation_days = solar_rotation_days
        self.windowed_feature_size = rolling_window_for_windowed_features

    def execute(self, context: dict) -> dict:
        df = context.get("denoised_dataframe") or context.get("quality_checked_dataframe") or context.get("synchronized_dataframe")
        if df is None:
            raise ValueError("No synchronized dataframe available for feature engineering")
        context["feature_engineered_dataframe"] = self.build(df)
        return context

    # ------------------------------------------------------------------
    def build(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            log.warning("FeatureEngineer received an empty DataFrame.")
            return df

        df = df.copy()
        df = self._solexs_features(df)
        df = self._hel1os_features(df)
        df = self._fusion_features(df)
        df = self._temporal_features(df)
        return df

    # ------------------------------------------------------------------
    # SoLEXS features
    # ------------------------------------------------------------------
    def _solexs_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if "mean_counts" not in df.columns:
            return df
        flux = df["mean_counts"]
        df["flux"] = flux

        for window in self.rolling_windows:
            df[f"rolling_mean_{window}"] = flux.rolling(window, min_periods=1).mean()
            df[f"rolling_std_{window}"] = flux.rolling(window, min_periods=1).std()

        df["derivative"] = flux.diff()
        df["second_derivative"] = df["derivative"].diff()
        df["cusum"] = _cusum(flux.to_numpy(), self.cusum_threshold)

        df["rms"] = flux.rolling(self.windowed_feature_size, min_periods=1).apply(
            lambda w: np.sqrt(np.nanmean(w.to_numpy() ** 2)), raw=False
        )
        df["mad"] = flux.rolling(self.windowed_feature_size, min_periods=1).apply(
            lambda w: stats.median_abs_deviation(w.dropna()) if w.dropna().size else np.nan,
            raw=False,
        )
        df["skewness"] = flux.rolling(self.windowed_feature_size, min_periods=3).apply(
            lambda w: stats.skew(w.dropna()) if w.dropna().size >= 3 else np.nan, raw=False
        )
        df["kurtosis"] = flux.rolling(self.windowed_feature_size, min_periods=3).apply(
            lambda w: stats.kurtosis(w.dropna()) if w.dropna().size >= 3 else np.nan, raw=False
        )

        df["wavelet_energy"] = flux.rolling(self.windowed_feature_size, min_periods=8).apply(
            lambda w: _wavelet_energy(w.to_numpy()), raw=False
        )
        df["spectral_entropy"] = flux.rolling(self.windowed_feature_size, min_periods=8).apply(
            lambda w: _spectral_entropy(w.to_numpy()), raw=False
        )
        df["sample_entropy"] = flux.rolling(self.windowed_feature_size, min_periods=8).apply(
            lambda w: _sample_entropy(w.to_numpy(), m=self.entropy_m), raw=False
        )
        df["approximate_entropy"] = flux.rolling(self.windowed_feature_size, min_periods=8).apply(
            lambda w: _approximate_entropy(w.to_numpy(), m=self.entropy_m), raw=False
        )

        peak_width, peak_prominence, rise_time, decay_time = self._peak_features(flux.to_numpy())
        df["peak_width"] = peak_width
        df["peak_prominence"] = peak_prominence
        df["rise_time"] = rise_time
        df["decay_time"] = decay_time

        return df

    def _peak_features(self, signal: np.ndarray):
        n = len(signal)
        peak_width = np.full(n, np.nan)
        peak_prominence = np.full(n, np.nan)
        rise_time = np.full(n, np.nan)
        decay_time = np.full(n, np.nan)

        filled = pd.Series(signal).interpolate(limit_direction="both").to_numpy()
        if np.all(np.isnan(filled)):
            return peak_width, peak_prominence, rise_time, decay_time

        try:
            peaks, _ = find_peaks(filled, prominence=self.peak_prominence_min)
            if len(peaks) == 0:
                return peak_width, peak_prominence, rise_time, decay_time

            prominences, left_bases, right_bases = peak_prominences(filled, peaks)
            widths, width_heights, left_ips, right_ips = peak_widths(
                filled, peaks, rel_height=0.5
            )

            for idx, p in enumerate(peaks):
                peak_width[p] = widths[idx]
                peak_prominence[p] = prominences[idx]
                rise_time[p] = p - left_bases[idx]
                decay_time[p] = right_bases[idx] - p
        except Exception as exc:  # noqa: BLE001
            log.warning("Peak feature extraction failed: %s", exc)

        # Forward-fill so every row carries the most recent peak context
        peak_width = pd.Series(peak_width).ffill().to_numpy()
        peak_prominence = pd.Series(peak_prominence).ffill().to_numpy()
        rise_time = pd.Series(rise_time).ffill().to_numpy()
        decay_time = pd.Series(decay_time).ffill().to_numpy()
        return peak_width, peak_prominence, rise_time, decay_time

    # ------------------------------------------------------------------
    # HEL1OS features
    # ------------------------------------------------------------------
    def _hel1os_features(self, df: pd.DataFrame) -> pd.DataFrame:
        # Map raw HEL1OS channels onto physically meaningful band labels.
        # cdte -> soft/mid X-ray range, czt -> harder X-ray range.
        band_map = {
            "cdte_low": "cdte1",
            "cdte_mid": "cdte2",
            "czt_low": "czt1",
            "czt_high": "czt2",
        }
        for band_name, source_col in band_map.items():
            if source_col in df.columns:
                df[band_name] = df[source_col]

        hel1os_cols = [c for c in ["cdte1", "cdte2", "czt1", "czt2"] if c in df.columns]
        if not hel1os_cols:
            return df

        # "cdte_mid" as a proxy for a mid band if only two cdte channels exist
        if "cdte_mid" not in df.columns and {"cdte1", "cdte2"}.issubset(df.columns):
            df["cdte_mid"] = df[["cdte1", "cdte2"]].mean(axis=1)

        if "czt_high" in df.columns and "cdte_low" in df.columns:
            pass  # already assigned above where available

        df["detector_sum"] = df[hel1os_cols].sum(axis=1, min_count=1)

        soft = df["cdte1"] if "cdte1" in df.columns else np.nan
        hard = df["czt1"] if "czt1" in df.columns else np.nan
        if "cdte1" in df.columns and "czt1" in df.columns:
            with np.errstate(divide="ignore", invalid="ignore"):
                df["hardness_ratio"] = (df["czt1"] - df["cdte1"]) / (
                    df["czt1"] + df["cdte1"]
                ).replace(0, np.nan)

        # Band ratios between every pair of available channels
        for i, col_i in enumerate(hel1os_cols):
            for col_j in hel1os_cols[i + 1:]:
                ratio_name = f"band_ratio_{col_i}_{col_j}"
                with np.errstate(divide="ignore", invalid="ignore"):
                    df[ratio_name] = df[col_i] / df[col_j].replace(0, np.nan)

        for col in hel1os_cols:
            df[f"{col}_peak_counts"] = df[col].rolling(
                self.windowed_feature_size, min_periods=1
            ).max()

        return df

    # ------------------------------------------------------------------
    # Fusion features (SoLEXS <-> HEL1OS)
    # ------------------------------------------------------------------
    def _fusion_features(self, df: pd.DataFrame) -> pd.DataFrame:
        solexs_signal_col = "mean_counts" if "mean_counts" in df.columns else None
        hel1os_signal_col = "detector_sum" if "detector_sum" in df.columns else None

        if solexs_signal_col and "czt1" in df.columns:
            with np.errstate(divide="ignore", invalid="ignore"):
                df["soft_hard_ratio"] = df[solexs_signal_col] / df["czt1"].replace(0, np.nan)
        else:
            df["soft_hard_ratio"] = np.nan

        if solexs_signal_col is None or hel1os_signal_col is None:
            df["cross_correlation"] = np.nan
            df["lag"] = np.nan
            df["dtw_distance"] = np.nan
            df["coincidence_score"] = np.nan
            df["correlation_coefficient"] = np.nan
            return df

        a_full = df[solexs_signal_col].to_numpy()
        b_full = df[hel1os_signal_col].to_numpy()
        window = self.windowed_feature_size
        n = len(df)

        cross_corr = np.full(n, np.nan)
        lag_arr = np.full(n, np.nan)
        dtw_arr = np.full(n, np.nan)
        corr_coef_arr = np.full(n, np.nan)

        for end in range(window, n + 1):
            start = end - window
            a_win = a_full[start:end]
            b_win = b_full[start:end]
            if np.all(np.isnan(a_win)) or np.all(np.isnan(b_win)):
                continue

            corr, lag = _best_lag_cross_correlation(a_win, b_win, self.fusion_max_lag)
            cross_corr[end - 1] = corr
            lag_arr[end - 1] = lag

            valid_mask = ~np.isnan(a_win) & ~np.isnan(b_win)
            if valid_mask.sum() >= 2:
                corr_coef_arr[end - 1] = np.corrcoef(a_win[valid_mask], b_win[valid_mask])[0, 1]

            # DTW is O(n^2) so only compute on a light down-sampled window
            step = max(1, window // 15)
            dtw_arr[end - 1] = _simple_dtw(a_win[::step], b_win[::step])

        df["cross_correlation"] = cross_corr
        df["lag"] = lag_arr
        df["dtw_distance"] = dtw_arr
        df["correlation_coefficient"] = corr_coef_arr

        # Coincidence score: simultaneous above-median activity on both instruments
        a_thresh = np.nanmedian(a_full)
        b_thresh = np.nanmedian(b_full)
        coincidence = ((a_full > a_thresh) & (b_full > b_thresh)).astype(float)
        df["coincidence_score"] = pd.Series(coincidence).rolling(window, min_periods=1).mean().to_numpy()

        return df

    # ------------------------------------------------------------------
    # Temporal features
    # ------------------------------------------------------------------
    def _temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if "timestamp" not in df.columns:
            return df
        ts = pd.to_datetime(df["timestamp"], utc=True)
        df["minute"] = ts.dt.minute
        df["hour"] = ts.dt.hour
        df["day"] = ts.dt.day
        df["day_of_year"] = ts.dt.dayofyear

        epoch = ts.min()
        elapsed_days = (ts - epoch).dt.total_seconds() / 86400.0
        df["solar_rotation_index"] = np.mod(elapsed_days, self.solar_rotation_days) / self.solar_rotation_days

        return df