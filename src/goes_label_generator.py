from __future__ import annotations

import pandas as pd
from pathlib import Path
from typing import Iterable


class GOESLabelGenerator:
    """
    Generates supervised learning labels from the GOES flare catalogue.

    Required GOES columns
    ---------------------
    start_time
    peak_time
    end_time
    flare_class

    Required feature dataframe
    --------------------------
    timestamp
    """

    def __init__(
        self,
        goes_csv: str | Path,
        horizons: Iterable[int] = (5, 10, 20, 30, 60),
    ):

        self.horizons = sorted(horizons)

        self.events = pd.read_csv(goes_csv)

        self.events["start_time"] = pd.to_datetime(
            self.events["start_time"]
        )

        self.events["peak_time"] = pd.to_datetime(
            self.events["peak_time"]
        )

        self.events["end_time"] = pd.to_datetime(
            self.events["end_time"]
        )

        self.events.sort_values(
            "start_time",
            inplace=True
        )

    def generate(self, features: pd.DataFrame):

        df = features.copy()

        df["timestamp"] = pd.to_datetime(df["timestamp"])

        df["minutes_to_flare"] = -1
        df["next_flare_class"] = "None"

        for h in self.horizons:

            df[f"flare_in_next_{h}"] = 0

        event_idx = 0

        events = self.events.reset_index(drop=True)

        for i, ts in enumerate(df["timestamp"]):

            while (
                event_idx < len(events)
                and events.loc[event_idx, "start_time"] < ts
            ):
                event_idx += 1

            if event_idx >= len(events):
                break

            flare = events.loc[event_idx]

            delta = (
                flare["start_time"] - ts
            ).total_seconds() / 60.0

            if delta < 0:
                continue

            df.at[i, "minutes_to_flare"] = delta
            df.at[i, "next_flare_class"] = flare["flare_class"]

            for h in self.horizons:

                if delta <= h:

                    df.at[i, f"flare_in_next_{h}"] = 1

        return df


if __name__ == "__main__":

    feature_df = pd.read_parquet(
        "../processed/feature_matrix.parquet"
    )

    generator = GOESLabelGenerator(
        "../data/raw/goes/goes_events_20260301_20260630.csv"
    )

    labelled = generator.generate(feature_df)

    labelled.to_parquet(
        "../processed/master_dataset.parquet",
        index=False,
    )

    labelled.to_csv(
        "../outputs/master_dataset.csv",
        index=False,
    )

    print("GOES labels generated.")