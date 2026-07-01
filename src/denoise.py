"""
denoise.py
----------
Optional wavelet denoising and Kalman smoothing for light-curve signals.

Both are implemented as stateless, deterministic transforms over a 1-D
numpy array so they can be applied uniformly to any counts/flux column
from either instrument.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import pywt

from src.logger import get_logger

log = get_logger(__name__)


class WaveletDenoiser:
    """Wavelet-threshold denoising (universal/soft threshold, VisuShrink-style)."""

    def __init__(self, wavelet: str = "db4", level: int = 3, mode: str = "soft"):
        self.wavelet = wavelet
        self.level = level
        self.mode = mode

    def denoise(self, signal: np.ndarray) -> np.ndarray:
        signal = np.asarray(signal, dtype=float)
        n = len(signal)
        if n < 2 ** self.level:
            log.debug("Signal too short (%d) for wavelet level %d; skipping.", n, self.level)
            return signal

        nan_mask = np.isnan(signal)
        if nan_mask.any():
            signal = self._interpolate_nans(signal)

        try:
            coeffs = pywt.wavedec(signal, self.wavelet, level=self.level)
            sigma = np.median(np.abs(coeffs[-1])) / 0.6745 if len(coeffs[-1]) else 0.0
            uthresh = sigma * np.sqrt(2 * np.log(max(n, 2)))
            denoised_coeffs = [coeffs[0]] + [
                pywt.threshold(c, value=uthresh, mode=self.mode) for c in coeffs[1:]
            ]
            reconstructed = pywt.waverec(denoised_coeffs, self.wavelet)
            reconstructed = reconstructed[:n]
        except Exception as exc:  # noqa: BLE001
            log.error("Wavelet denoising failed, returning original signal: %s", exc)
            return signal

        if nan_mask.any():
            reconstructed[nan_mask] = np.nan
        return reconstructed

    @staticmethod
    def _interpolate_nans(signal: np.ndarray) -> np.ndarray:
        idx = np.arange(len(signal))
        good = ~np.isnan(signal)
        if good.sum() < 2:
            return np.nan_to_num(signal)
        return np.interp(idx, idx[good], signal[good])


class KalmanSmoother1D:
    """A minimal scalar Kalman filter (constant-level model) used for
    smoothing count-rate time series. Implemented from scratch to avoid an
    external dependency."""

    def __init__(self, process_variance: float = 1e-5, measurement_variance: float = 1e-2):
        self.process_variance = process_variance
        self.measurement_variance = measurement_variance

    def smooth(self, signal: np.ndarray) -> np.ndarray:
        signal = np.asarray(signal, dtype=float)
        n = len(signal)
        if n == 0:
            return signal

        nan_mask = np.isnan(signal)
        filled = self._interpolate_nans(signal) if nan_mask.any() else signal.copy()

        estimates = np.zeros(n)
        error_estimate = 1.0
        estimate = filled[0]

        for i in range(n):
            # Prediction
            error_estimate += self.process_variance
            # Update
            kalman_gain = error_estimate / (error_estimate + self.measurement_variance)
            estimate = estimate + kalman_gain * (filled[i] - estimate)
            error_estimate = (1 - kalman_gain) * error_estimate
            estimates[i] = estimate

        if nan_mask.any():
            estimates[nan_mask] = np.nan
        return estimates

    @staticmethod
    def _interpolate_nans(signal: np.ndarray) -> np.ndarray:
        idx = np.arange(len(signal))
        good = ~np.isnan(signal)
        if good.sum() < 2:
            return np.nan_to_num(signal)
        return np.interp(idx, idx[good], signal[good])


class Denoiser:
    """Facade combining optional wavelet denoising + Kalman smoothing,
    driven entirely by config flags."""

    def __init__(
        self,
        config: dict = None,
        wavelet_enabled: bool = True,
        wavelet_name: str = "db4",
        wavelet_level: int = 3,
        wavelet_mode: str = "soft",
        kalman_enabled: bool = True,
        kalman_process_variance: float = 1e-5,
        kalman_measurement_variance: float = 1e-2,
    ):
        self.config = config or {}
        processing_cfg = self.config.get("processing", {}) if isinstance(self.config, dict) else {}
        denoise_cfg = processing_cfg.get("denoise", {}) if isinstance(processing_cfg, dict) else {}
        self.wavelet_enabled = denoise_cfg.get("enabled", wavelet_enabled)
        self.kalman_enabled = processing_cfg.get("kalman", kalman_enabled)
        self._wavelet = WaveletDenoiser(denoise_cfg.get("wavelet", wavelet_name), denoise_cfg.get("level", wavelet_level), wavelet_mode)
        self._kalman = KalmanSmoother1D(kalman_process_variance, kalman_measurement_variance)

    def execute(self, context: dict) -> dict:
        df = context.get("quality_checked_dataframe") or context.get("synchronized_dataframe")
        if df is None:
            raise ValueError("No dataframe available for denoising")
        out = df.copy()
        for col in [c for c in ["sdd1_counts", "sdd2_counts", "mean_counts", "cdte1", "cdte2", "czt1", "czt2"] if c in out.columns]:
            if pd.api.types.is_numeric_dtype(out[col]):
                out[col] = self.apply(out[col].to_numpy())
        context["denoised_dataframe"] = out
        return context

    def apply(self, signal: np.ndarray) -> np.ndarray:
        out = np.asarray(signal, dtype=float)
        if self.wavelet_enabled:
            out = self._wavelet.denoise(out)
        if self.kalman_enabled:
            out = self._kalman.smooth(out)
        return out