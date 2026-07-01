"""
solexs_reader.py
-----------------
Reads SoLEXS Level-1 data after recursive extraction.

Design notes (per project spec):
- Never assumes FITS files are directly available; light curves arrive as
  *.lc(.gz), GTI as *.gti(.gz), pulse height as *.pi(.gz). After
  RecursiveExtractor runs, the .gz suffix is gone but the file may or may
  not carry a '.fits' extension depending on archive version -- so this
  reader tries astropy.io.fits on any candidate file regardless of its
  literal extension.
- FITS column names are NOT hardcoded. We inspect the first extension
  HDU's column names at read time and heuristically match candidates for
  time / counts / GTI start-stop, falling back to positional columns
  if names are unrecognized.
- SDD1 and SDD2 are read independently then merged on synchronized time.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.time import Time

from src.logger import get_logger

log = get_logger(__name__)

# Heuristic name fragments used to identify columns dynamically.
_TIME_HINTS = ["time", "mjd", "utc", "tstart"]
_COUNTS_HINTS = ["rate", "count", "counts", "cts", "flux"]
_GTI_START_HINTS = ["start"]
_GTI_STOP_HINTS = ["stop", "end"]


@dataclass
class SolexsDayResult:
    day_tag: str
    dataframe: pd.DataFrame


class SolexsReader:
    """Discovers and parses one SoLEXS daily archive (SDD1 + SDD2) into a
    single, GTI-filtered, merged pandas DataFrame."""

    def __init__(
        self,
        config: Optional[dict] = None,
        detector_dirs: Optional[List[str]] = None,
        lc_pattern: str = "*.lc*",
        gti_pattern: str = "*.gti*",
        pi_pattern: str = "*.pi*",
    ):
        self.config = config or {}
        self.detector_dirs = detector_dirs or ["SDD1", "SDD2"]
        self.lc_pattern = lc_pattern
        self.gti_pattern = gti_pattern
        self.pi_pattern = pi_pattern

    def execute(self, context: dict) -> dict:
        extracted_root = context.get("solexs_extracted_dir") or context.get("extracted_dir")
        if extracted_root is None:
            paths_cfg = self.config.get("paths", {}) if isinstance(self.config, dict) else {}
            extracted_root = Path(paths_cfg.get("extracted", "data/extracted")) / "solexs"

        df = self.read_all_days(str(extracted_root))
        context["solexs_dataframe"] = df
        return context

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def read_all_days(self, extracted_root: str) -> pd.DataFrame:
        """Walk the extracted SoLEXS tree, process every daily folder found,
        and concatenate into one continuous DataFrame."""
        root = Path(extracted_root)
        day_dirs = self._discover_day_directories(root)

        if not day_dirs:
            log.warning("No SoLEXS daily directories discovered under %s", root)
            return pd.DataFrame()

        frames = []
        for day_dir in sorted(day_dirs):
            try:
                result = self._process_day(day_dir)
                if result is not None and not result.dataframe.empty:
                    frames.append(result.dataframe)
            except Exception as exc:  # noqa: BLE001
                log.error("Failed processing SoLEXS day %s: %s", day_dir, exc)
                continue

        if not frames:
            return pd.DataFrame()

        combined = pd.concat(frames, ignore_index=True)
        combined = combined.drop_duplicates(subset="timestamp", keep="first")
        combined = combined.sort_values("timestamp").reset_index(drop=True)
        return combined

    # ------------------------------------------------------------------
    # Discovery
    # ------------------------------------------------------------------
    def _discover_day_directories(self, root: Path) -> List[Path]:
        """A 'day directory' is any directory that (recursively) contains
        at least one of the configured detector subdirectories."""
        found = set()
        for detector_dir in self.detector_dirs:
            for match in root.rglob(detector_dir):
                if match.is_dir():
                    found.add(match.parent)
        return list(found)

    # ------------------------------------------------------------------
    # Per-day processing
    # ------------------------------------------------------------------
    def _process_day(self, day_dir: Path) -> Optional[SolexsDayResult]:
        detector_frames: Dict[str, pd.DataFrame] = {}

        for detector_name in self.detector_dirs:
            detector_path = day_dir / detector_name
            if not detector_path.exists():
                # Some archives may nest detector dirs one level deeper
                candidates = list(day_dir.rglob(detector_name))
                if candidates:
                    detector_path = candidates[0]
                else:
                    log.warning("Detector dir %s not found under %s", detector_name, day_dir)
                    continue

            df = self._read_detector(detector_path)
            if df is not None and not df.empty:
                detector_frames[detector_name] = df

        if not detector_frames:
            return None

        merged = self._merge_detectors(detector_frames)
        return SolexsDayResult(day_tag=day_dir.name, dataframe=merged)

    def _read_detector(self, detector_path: Path) -> Optional[pd.DataFrame]:
        lc_files = self._find_candidate_files(detector_path, self.lc_pattern)
        gti_files = self._find_candidate_files(detector_path, self.gti_pattern)

        if not lc_files:
            log.warning("No light curve files found in %s", detector_path)
            return None

        lc_frames = []
        for lc_file in lc_files:
            frame = self._read_fits_generic(lc_file, kind="lightcurve")
            if frame is not None:
                lc_frames.append(frame)

        if not lc_frames:
            return None

        lc_df = pd.concat(lc_frames, ignore_index=True)
        lc_df = lc_df.dropna(subset=["timestamp"]).sort_values("timestamp")

        if gti_files:
            gti_intervals = []
            for gti_file in gti_files:
                intervals = self._read_gti(gti_file)
                gti_intervals.extend(intervals)
            if gti_intervals:
                lc_df = self._apply_gti_filter(lc_df, gti_intervals)

        return lc_df

    # ------------------------------------------------------------------
    # File discovery helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _find_candidate_files(directory: Path, pattern: str) -> List[Path]:
        return sorted(p for p in directory.rglob(pattern) if p.is_file())

    # ------------------------------------------------------------------
    # FITS parsing with dynamic column discovery
    # ------------------------------------------------------------------
    def _read_fits_generic(self, path: Path, kind: str) -> Optional[pd.DataFrame]:
        try:
            with fits.open(path, ignore_missing_end=True) as hdul:
                data_hdu = self._first_table_hdu(hdul)
                if data_hdu is None:
                    log.warning("No binary table HDU found in %s", path)
                    return None

                colnames = list(data_hdu.columns.names)
                data = data_hdu.data

                time_col = self._match_column(colnames, _TIME_HINTS)
                counts_col = self._match_column(colnames, _COUNTS_HINTS)

                if time_col is None or counts_col is None:
                    log.warning(
                        "Could not identify time/counts columns in %s (columns=%s)",
                        path, colnames,
                    )
                    return None

                timestamps = self._to_datetime(np.asarray(data[time_col]), hdul, data_hdu)
                counts = np.asarray(data[counts_col], dtype=float)

                df = pd.DataFrame({"timestamp": timestamps, "counts": counts})
                return df
        except Exception as exc:  # noqa: BLE001
            log.error("Failed reading FITS file %s (%s): %s", path, kind, exc)
            return None

    def _read_gti(self, path: Path) -> List[tuple]:
        intervals = []
        try:
            with fits.open(path, ignore_missing_end=True) as hdul:
                data_hdu = self._first_table_hdu(hdul)
                if data_hdu is None:
                    return intervals
                colnames = list(data_hdu.columns.names)
                start_col = self._match_column(colnames, _GTI_START_HINTS)
                stop_col = self._match_column(colnames, _GTI_STOP_HINTS)
                if start_col is None or stop_col is None:
                    return intervals
                starts = self._to_datetime(np.asarray(data_hdu.data[start_col]), hdul, data_hdu)
                stops = self._to_datetime(np.asarray(data_hdu.data[stop_col]), hdul, data_hdu)
                intervals = list(zip(starts, stops))
        except Exception as exc:  # noqa: BLE001
            log.error("Failed reading GTI file %s: %s", path, exc)
        return intervals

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
    def _to_datetime(values: np.ndarray, hdul: fits.HDUList, data_hdu) -> pd.Series:
        """Convert a time column to UTC datetimes. Handles MJD, seconds-since
        reference (MJDREFI/MJDREFF), or already-formatted ISO strings."""
        header = data_hdu.header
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

            # Heuristic: values already look like MJD (typical range ~40000-70000)
            median_val = np.nanmedian(values.astype(float))
            if 30000 < median_val < 80000:
                t = Time(values.astype(float), format="mjd", scale="utc")
                return pd.to_datetime(t.iso, utc=True, errors="coerce")

            # Fallback: treat as Unix seconds
            return pd.to_datetime(values.astype(float), unit="s", utc=True, errors="coerce")
        except Exception as exc:  # noqa: BLE001
            log.error("Timestamp conversion failed: %s", exc)
            return pd.to_datetime(pd.Series([pd.NaT] * len(values)), utc=True)

    @staticmethod
    def _apply_gti_filter(df: pd.DataFrame, intervals: List[tuple]) -> pd.DataFrame:
        if not intervals:
            return df
        mask = np.zeros(len(df), dtype=bool)
        ts = df["timestamp"].values
        for start, stop in intervals:
            mask |= (ts >= np.datetime64(start)) & (ts <= np.datetime64(stop))
        filtered = df.loc[mask].copy()
        return filtered if not filtered.empty else df  # never fully discard on bad GTI

    # ------------------------------------------------------------------
    # Merge SDD1 + SDD2
    # ------------------------------------------------------------------
    def _merge_detectors(self, detector_frames: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        renamed = []
        for name, df in detector_frames.items():
            col = f"{name.lower()}_counts"
            renamed.append(df.rename(columns={"counts": col}).set_index("timestamp")[[col]])

        merged = renamed[0]
        for other in renamed[1:]:
            merged = merged.join(other, how="outer")

        merged = merged.sort_index().reset_index()

        sdd_cols = [c for c in merged.columns if c.endswith("_counts")]
        merged["mean_counts"] = merged[sdd_cols].mean(axis=1, skipna=True)

        if "sdd1_counts" in merged.columns and "sdd2_counts" in merged.columns:
            merged["difference"] = merged["sdd1_counts"] - merged["sdd2_counts"]
            with np.errstate(divide="ignore", invalid="ignore"):
                merged["ratio"] = merged["sdd1_counts"] / merged["sdd2_counts"].replace(0, np.nan)
        else:
            merged["difference"] = np.nan
            merged["ratio"] = np.nan

        return merged