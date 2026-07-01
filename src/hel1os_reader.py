"""
hel1os_reader.py
-----------------
Reads Aditya-L1 HEL1OS Level-1 data after recursive extraction.

The archive layout is:

    YYYY/MM/DD/HLS_xxxxxx/
        aux/
        cdte/
            lightcurve_cdte1.fits
            lightcurve_cdte2.fits
        czt/
            lightcurve_czt1.fits
            lightcurve_czt2.fits
        events/
            evt.fits

Rather than hardcoding this directory layout, the reader glob-searches
(recursively, from whatever root it is given) for filenames matching
configurable patterns for each of the four light-curve channels. This means
the reader keeps working even if HLS_xxxxxx naming, the YYYY/MM/DD nesting,
or the presence of intermediate folders changes between archive versions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.time import Time

from src.logger import get_logger

log = get_logger(__name__)

_TIME_HINTS = ["time", "mjd", "utc", "tstart"]
_COUNTS_HINTS = ["rate", "count", "counts", "cts", "flux"]

_DEFAULT_PATTERNS = {
    "cdte1": "*cdte1*.fits",
    "cdte2": "*cdte2*.fits",
    "czt1": "*czt1*.fits",
    "czt2": "*czt2*.fits",
}


class Hel1osReader:
    """Discovers and parses HEL1OS light-curve channels into one merged
    per-timestamp DataFrame with columns: timestamp, cdte1, cdte2, czt1, czt2."""

    def __init__(self, config: Optional[dict] = None, file_patterns: Optional[Dict[str, str]] = None):
        self.config = config or {}
        self.file_patterns = file_patterns or _DEFAULT_PATTERNS

    def execute(self, context: dict) -> dict:
        extracted_root = context.get("hel1os_extracted_dir") or context.get("extracted_dir")
        if extracted_root is None:
            paths_cfg = self.config.get("paths", {}) if isinstance(self.config, dict) else {}
            extracted_root = Path(paths_cfg.get("extracted", "data/extracted")) / "hel1os"

        df = self.read_all(str(extracted_root))
        context["hel1os_dataframe"] = df
        return context

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def read_all(self, extracted_root: str) -> pd.DataFrame:
        root = Path(extracted_root)
        if not root.exists():
            log.warning("HEL1OS extracted root does not exist: %s", root)
            return pd.DataFrame()

        channel_frames: Dict[str, List[pd.DataFrame]] = {ch: [] for ch in self.file_patterns}

        for channel, pattern in self.file_patterns.items():
            matches = sorted(p for p in root.rglob(pattern) if p.is_file())
            if not matches:
                log.warning("No HEL1OS files found for channel '%s' (pattern=%s)", channel, pattern)
                continue
            for match in matches:
                df = self._read_fits_lightcurve(match)
                if df is not None and not df.empty:
                    channel_frames[channel].append(df)

        merged = self._merge_channels(channel_frames)
        return merged

    # ------------------------------------------------------------------
    # FITS parsing
    # ------------------------------------------------------------------
    def _read_fits_lightcurve(self, path: Path) -> Optional[pd.DataFrame]:
        try:
            with fits.open(path, ignore_missing_end=True) as hdul:
                data_hdu = self._first_table_hdu(hdul)
                if data_hdu is None:
                    log.warning("No binary table HDU found in %s", path)
                    return None

                colnames = list(data_hdu.columns.names)
                time_col = self._match_column(colnames, _TIME_HINTS)
                counts_col = self._match_column(colnames, _COUNTS_HINTS)

                if time_col is None or counts_col is None:
                    log.warning(
                        "Could not identify time/counts columns in %s (columns=%s)",
                        path, colnames,
                    )
                    return None

                timestamps = self._to_datetime(
                    np.asarray(data_hdu.data[time_col]), data_hdu.header
                )
                counts = np.asarray(data_hdu.data[counts_col], dtype=float)
                return pd.DataFrame({"timestamp": timestamps, "value": counts}).dropna(
                    subset=["timestamp"]
                )
        except Exception as exc:  # noqa: BLE001
            log.error("Failed reading HEL1OS FITS file %s: %s", path, exc)
            return None

    @staticmethod
    def _first_table_hdu(hdul: fits.HDUList):
        for hdu in hdul:
            if hasattr(hdu, "columns") and hdu.data is not None:
                return hdu
        return None

    @staticmethod
    def _match_column(colnames: List[str], hints: List[str]) -> Optional[str]:
        lowered = {c.lower(): c for c in colnames}
        for hint in hints:
            for lname, original in lowered.items():
                if hint in lname:
                    return original
        return None

    @staticmethod
    def _to_datetime(values: np.ndarray, header) -> pd.Series:
        try:
            if values.dtype.kind in ("U", "S"):
                return pd.to_datetime(pd.Series(values.astype(str)), utc=True, errors="coerce")

            mjdrefi = header.get("MJDREFI")
            mjdreff = header.get("MJDREFF", 0.0)
            if mjdrefi is not None:
                mjd_ref = float(mjdrefi) + float(mjdreff)
                mjd_values = mjd_ref + (values.astype(float) / 86400.0)
                t = Time(mjd_values, format="mjd", scale="utc")
                return pd.to_datetime(t.iso, utc=True, errors="coerce")

            median_val = np.nanmedian(values.astype(float))
            if 30000 < median_val < 80000:
                t = Time(values.astype(float), format="mjd", scale="utc")
                return pd.to_datetime(t.iso, utc=True, errors="coerce")

            return pd.to_datetime(values.astype(float), unit="s", utc=True, errors="coerce")
        except Exception as exc:  # noqa: BLE001
            log.error("HEL1OS timestamp conversion failed: %s", exc)
            return pd.to_datetime(pd.Series([pd.NaT] * len(values)), utc=True)

    # ------------------------------------------------------------------
    # Merge channels
    # ------------------------------------------------------------------
    def _merge_channels(self, channel_frames: Dict[str, List[pd.DataFrame]]) -> pd.DataFrame:
        series_list = []
        for channel, frames in channel_frames.items():
            if not frames:
                continue
            combined = pd.concat(frames, ignore_index=True)
            combined = combined.drop_duplicates(subset="timestamp").sort_values("timestamp")
            combined = combined.rename(columns={"value": channel}).set_index("timestamp")
            series_list.append(combined[[channel]])

        if not series_list:
            log.warning("No HEL1OS channels were successfully parsed.")
            return pd.DataFrame()

        merged = series_list[0]
        for other in series_list[1:]:
            merged = merged.join(other, how="outer")

        return merged.sort_index().reset_index()