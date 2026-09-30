from __future__ import annotations

import pandas as pd


SAFE_DEMAND_LAGS = [
    24,
    48,
    72,
    168,
]


def _build_complete_hourly_demand(
    df: pd.DataFrame,
) -> pd.Series:
    """
    Build a complete hourly UTC demand series.

    Missing source hours are explicitly represented as NaN
    rather than allowing positional row shifts to skip them.
    """

    demand = (
        df[
            [
                "interval_end_utc",
                "ontario_demand_mw",
            ]
        ]
        .copy()
        .sort_values("interval_end_utc")
        .set_index("interval_end_utc")[
            "ontario_demand_mw"
        ]
    )

    if not demand.index.is_unique:
        raise ValueError(
            "Demand timestamps must be unique."
        )

    full_index = pd.date_range(
        start=demand.index.min(),
        end=demand.index.max(),
        freq="h",
    )

    demand_full = demand.reindex(
        full_index
    )

    demand_full.index.name = (
        "interval_end_utc"
    )

    return demand_full


def _align_to_original_rows(
    feature: pd.Series,
    timestamps: pd.Series,
):
    """
    Map a feature calculated on the complete hourly grid
    back to the original demand rows.
    """

    return (
        feature
        .reindex(
            pd.DatetimeIndex(timestamps)
        )
        .to_numpy()
    )


def add_demand_lag_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create demand-history features safe for a 24-hour-ahead
    forecasting setup.

    All lagged features are based on exact clock-hour
    timestamps rather than positional row offsets.

    If an expected historical timestamp is absent from the
    IESO source data, the corresponding feature remains NaN.
    """

    result = (
        df.copy()
        .sort_values("interval_end_utc")
        .reset_index(drop=True)
    )

    # --------------------------------------------------
    # Construct complete hourly grid
    # --------------------------------------------------

    demand_full = (
        _build_complete_hourly_demand(
            result
        )
    )

    # --------------------------------------------------
    # Exact timestamp-safe lag features
    #
    # Because demand_full has a complete hourly index,
    # shift(24) now means exactly 24 CLOCK HOURS.
    # --------------------------------------------------

    for lag in SAFE_DEMAND_LAGS:

        lagged = demand_full.shift(
            lag
        )

        result[
            f"demand_lag_{lag}h"
        ] = _align_to_original_rows(
            lagged,
            result["interval_end_utc"],
        )

    # --------------------------------------------------
    # Leakage-safe rolling history
    #
    # For target hour t:
    #
    # safe_history[t]
    # = demand at exactly t - 24h
    #
    # A 24-hour rolling mean therefore uses:
    # t-47h ... t-24h
    #
    # A 168-hour rolling mean uses:
    # t-191h ... t-24h
    # --------------------------------------------------

    safe_history = demand_full.shift(
        24
    )

    roll_mean_24h = (
        safe_history
        .rolling(
            window=24,
            min_periods=24,
        )
        .mean()
    )

    roll_std_24h = (
        safe_history
        .rolling(
            window=24,
            min_periods=24,
        )
        .std()
    )

    roll_mean_168h = (
        safe_history
        .rolling(
            window=168,
            min_periods=168,
        )
        .mean()
    )

    roll_max_168h = (
        safe_history
        .rolling(
            window=168,
            min_periods=168,
        )
        .max()
    )

    roll_min_168h = (
        safe_history
        .rolling(
            window=168,
            min_periods=168,
        )
        .min()
    )

    result[
        "demand_roll_mean_24h"
    ] = _align_to_original_rows(
        roll_mean_24h,
        result["interval_end_utc"],
    )

    result[
        "demand_roll_std_24h"
    ] = _align_to_original_rows(
        roll_std_24h,
        result["interval_end_utc"],
    )

    result[
        "demand_roll_mean_168h"
    ] = _align_to_original_rows(
        roll_mean_168h,
        result["interval_end_utc"],
    )

    result[
        "demand_roll_max_168h"
    ] = _align_to_original_rows(
        roll_max_168h,
        result["interval_end_utc"],
    )

    result[
        "demand_roll_min_168h"
    ] = _align_to_original_rows(
        roll_min_168h,
        result["interval_end_utc"],
    )

    return result