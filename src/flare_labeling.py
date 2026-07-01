"""
flare_labelling.py
Generates flare nowcasting/forecasting labels from a GOES X-ray flare
catalogue and attaches them to the synchronized SoLEXS+HEL1OS feature
timeline.

Labels produced (per spec):
    flare_class         : class letter (A/B/C/M/X) of the relevant flare,
                           or "none" if no flare is ongoing/upcoming
    minutes_to_onset     : minutes until the next flare start; 0 if a
                            flare is currently ongoing (nowcasting); capped
                            at `minutes_to_onset_cap` if no flare is found
    flare_in_next_5      : binary
    flare_in_next_10     : binary
    flare_in_next_20     : binary
    flare_in_next_30     : binary
    flare_in_next_60     : binary

The GOES catalogue is read generically: column names are discovered via
keyword matching (utils.match_column) rather than hardcoded, since
catalogue exports vary in header naming (e.g. "start_time" vs
"begin_time" vs "BeginTime"), and the class string ("X1.2", "M5.6",
"C 3.1") is parsed with a tolerant regex.
"""

from __future__ import annotations

import logging
import re
from typing import Sequence, Tuple

import numpy as np
import pandas as pd

from src.utils import match_column, require_columns, safe_read_csv

logger = logging.getLogger("flare_labelling")

# Used only to order/compare severities -- not for physical calculations.
_CLASS_ORDER = {"A": 0, "B": 1, "C": 2, "M": 3, "X": 4}
_CLASS_REGEX = re.compile(r"^\s*([ABCMX])\s*([0-9]*\.?[0-9]*)", re.IGNORECASE)


class GOESFlareCatalogue:
    """Loads and normalizes a GOES flare catalogue CSV into a canonical
    events table with columns: start_time, peak_time, end_time,
    class_letter, class_value (all UTC)."""

    def __init__(self, path: str):
        raw = safe_read_csv(path)
        if raw is None or raw.empty:
            logger.warning(
                "GOES catalogue at '%s' is missing or empty; all labels will "
                "default to 'none'. Downstream metrics involving flare "
                "labels should be treated as unreliable until a real "
                "catalogue is supplied.",
                path,
            )
            self.events = pd.DataFrame(
                columns=["start_time", "peak_time", "end_time", "class_letter", "class_value"]
            )
            return

        col_start = match_column(raw.columns, ["start_time", "begin_time", "start", "begin"])
        col_peak = match_column(raw.columns, ["peak_time", "peak", "max_time"])
        col_end = match_column(raw.columns, ["end_time", "end", "stop_time"])
        col_class = match_column(raw.columns, ["class", "goes_class", "flare_class", "particulars"])

        if col_start is None or col_class is None:
            raise ValueError(
                f"Could not locate start-time/class columns in GOES catalogue '{path}'. "
                f"Found columns: {list(raw.columns)}"
            )

        events = pd.DataFrame()
        events["start_time"] = pd.to_datetime(raw[col_start], utc=True, errors="coerce")
        events["peak_time"] = (
            pd.to_datetime(raw[col_peak], utc=True, errors="coerce") if col_peak else pd.NaT
        )
        events["end_time"] = (
            pd.to_datetime(raw[col_end], utc=True, errors="coerce") if col_end else pd.NaT
        )

        parsed = raw[col_class].astype(str).apply(self._parse_class)
        events["class_letter"] = [p[0] for p in parsed]
        events["class_value"] = [p[1] for p in parsed]

        events = events.dropna(subset=["start_time"]).sort_values("start_time").reset_index(drop=True)

        # If end_time is unavailable, assume a conservative default flare
        # duration of 30 minutes past peak (or start, if no peak either).
        missing_end = events["end_time"].isna()
        anchor = events["peak_time"].fillna(events["start_time"])
        events.loc[missing_end, "end_time"] = anchor[missing_end] + pd.Timedelta(minutes=30)

        self.events = events
        logger.info("Loaded %d flare events from GOES catalogue '%s'.", len(events), path)

    @staticmethod
    def _parse_class(raw_class: str) -> Tuple[str, float]:
        match = _CLASS_REGEX.match(raw_class)
        if not match:
            return ("none", np.nan)
        letter = match.group(1).upper()
        magnitude = match.group(2)
        value = float(magnitude) if magnitude else np.nan
        return (letter, value)

    def is_empty(self) -> bool:
        return self.events.empty


class FlareLabelGenerator:
    """Attaches nowcasting/forecasting labels to a timestamp-indexed
    dataframe using a GOESFlareCatalogue."""

    def __init__(
        self,
        catalogue: GOESFlareCatalogue,
        horizons_minutes: Sequence[int] = (5, 10, 20, 30, 60),
        minutes_to_onset_cap: float = 999.0,
    ):
        self.catalogue = catalogue
        self.horizons_minutes = list(horizons_minutes)
        self.cap = minutes_to_onset_cap

    def label(self, df: pd.DataFrame, timestamp_col: str = "timestamp") -> pd.DataFrame:
        require_columns(df, [timestamp_col], context="FlareLabelGenerator.label")
        out = df.copy()
        out[timestamp_col] = pd.to_datetime(out[timestamp_col], utc=True)
        out = out.sort_values(timestamp_col).reset_index(drop=True)

        events = self.catalogue.events
        if events.empty:
            logger.warning("No flare events available; emitting default 'none' labels for all rows.")
            out["flare_class"] = "none"
            out["minutes_to_onset"] = self.cap
            for h in self.horizons_minutes:
                out[f"flare_in_next_{h}"] = 0
            return out

        # --- ongoing flare check (nowcasting): most recent event whose
        # start <= t, then test whether t still falls inside its window.
        ongoing = pd.merge_asof(
            out[[timestamp_col]],
            events[["start_time", "end_time", "class_letter"]].rename(
                columns={"start_time": "_ev_start", "end_time": "_ev_end", "class_letter": "_ev_class"}
            ),
            left_on=timestamp_col,
            right_on="_ev_start",
            direction="backward",
        )
        is_ongoing = (
            ongoing[timestamp_col] >= ongoing["_ev_start"]
        ) & (ongoing[timestamp_col] <= ongoing["_ev_end"])

        # --- next flare onset (forecasting): earliest event whose
        # start >= t.
        upcoming = pd.merge_asof(
            out[[timestamp_col]],
            events[["start_time", "class_letter"]].rename(
                columns={"start_time": "_next_start", "class_letter": "_next_class"}
            ),
            left_on=timestamp_col,
            right_on="_next_start",
            direction="forward",
        )
        minutes_to_onset = (upcoming["_next_start"] - upcoming[timestamp_col]).dt.total_seconds() / 60.0
        minutes_to_onset = minutes_to_onset.fillna(self.cap).clip(lower=0, upper=self.cap).to_numpy()

        flare_class = np.where(is_ongoing.to_numpy(), ongoing["_ev_class"].to_numpy(), upcoming["_next_class"].to_numpy())
        flare_class = pd.Series(flare_class, index=out.index).fillna("none")
        minutes_to_onset = np.where(is_ongoing.to_numpy(), 0.0, minutes_to_onset)

        out["flare_class"] = flare_class
        out["minutes_to_onset"] = minutes_to_onset

        for h in self.horizons_minutes:
            out[f"flare_in_next_{h}"] = (out["minutes_to_onset"] <= h).astype(int)

        n_pos = int((out["flare_class"] != "none").sum())
        classes_present = sorted(out.loc[out["flare_class"] != "none", "flare_class"].unique().tolist())
        logger.info(
            "Labelled %d rows: %d flare-associated (%.2f%%), classes present: %s",
            len(out), n_pos, 100.0 * n_pos / max(len(out), 1), classes_present,
        )
        if n_pos < 30:
            logger.warning(
                "Only %d flare-associated rows found. Any downstream classification "
                "metrics (precision/recall/F1 per class) built on this label set "
                "should be reported with an explicit caveat about small-sample "
                "reliability rather than treated as stable estimates.",
                n_pos,
            )
        return out


class FlareLabeler:
    """Pipeline-stage adapter for flare labeling."""

    def __init__(self, config: dict | None = None):
        self.config = config or {}
        paths_cfg = self.config.get("paths", {}) if isinstance(self.config, dict) else {}
        self.goes_path = paths_cfg.get("goes_catalog", "data/goes/goes_events_20260301_20260630.csv")
        self.horizons = tuple(self.config.get("labels", {}).get("horizons", [5, 10, 20, 30, 60]))

    def execute(self, context: dict) -> dict:
        df = context.get("feature_engineered_dataframe") or context.get("denoised_dataframe") or context.get("synchronized_dataframe")
        if df is None:
            raise ValueError("No dataframe available for flare labeling")
        generator = FlareLabelGenerator(
            GOESFlareCatalogue(self.goes_path),
            horizons_minutes=self.horizons,
        )
        context["labeled_dataframe"] = generator.label(df)
        return context