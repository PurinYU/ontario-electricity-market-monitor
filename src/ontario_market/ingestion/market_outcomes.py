from __future__ import annotations

from datetime import timedelta, timezone
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd


# ============================================================
# Paths
# ============================================================

MARKET_RAW_ROOT = Path(
    "data/raw/ieso/market"
)

LFDA_PATH = (
    MARKET_RAW_ROOT
    / "lfda"
    / "PUB_HourlyLFDALTD_2025.csv"
)

GENERATION_PATH = (
    MARKET_RAW_ROOT
    / "generation"
    / "PUB_GenOutputbyFuelHourly_2025.xml"
)

INTERTIE_PATH = (
    MARKET_RAW_ROOT
    / "intertie"
    / "PUB_IntertieScheduleFlowYear_2025.csv"
)


LFDA_OUTPUT = Path(
    "data/interim/lfda_hourly.parquet"
)

GENERATION_OUTPUT = Path(
    "data/interim/generation_by_fuel_hourly.parquet"
)

INTERTIE_OUTPUT = Path(
    "data/interim/intertie_hourly.parquet"
)


# IESO market clock:
# fixed Eastern Standard Time, UTC-5 year-round.
FIXED_EST = timezone(
    timedelta(hours=-5)
)


# ============================================================
# Shared timestamp utilities
# ============================================================

def add_market_timestamps(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Convert IESO market Date + Hour Ending into exact UTC
    interval timestamps.

    Hour Ending 1:
        00:00–01:00 EST
        interval_end = 01:00 EST = 06:00 UTC

    Hour Ending 24:
        23:00–24:00 EST
        interval_end = next-day 00:00 EST
    """

    result = df.copy()

    result["market_date"] = pd.to_datetime(
        result["market_date"]
    ).dt.normalize()

    result["hour_ending_est"] = pd.to_numeric(
        result["hour_ending_est"],
        errors="raise",
    ).astype(int)

    invalid_hours = ~result[
        "hour_ending_est"
    ].between(
        1,
        24,
    )

    if invalid_hours.any():
        raise ValueError(
            "Hour Ending must be between 1 and 24."
        )

    market_midnight_est = (
        result["market_date"]
        .dt.tz_localize(
            FIXED_EST
        )
    )

    interval_end_est = (
        market_midnight_est
        + pd.to_timedelta(
            result[
                "hour_ending_est"
            ],
            unit="h",
        )
    )

    result[
        "interval_end_utc"
    ] = (
        interval_end_est
        .dt.tz_convert("UTC")
    )

    result[
        "interval_start_utc"
    ] = (
        result[
            "interval_end_utc"
        ]
        - pd.Timedelta(hours=1)
    )

    return result


def validate_unique_hours(
    df: pd.DataFrame,
    dataset_name: str,
) -> None:

    duplicates = (
        df[
            "interval_end_utc"
        ]
        .duplicated()
        .sum()
    )

    if duplicates:
        raise ValueError(
            f"{dataset_name}: "
            f"{duplicates} duplicate timestamps."
        )


# ============================================================
# LFDA
# ============================================================

def parse_lfda(
    path: Path = LFDA_PATH,
) -> pd.DataFrame:

    df = pd.read_csv(
        path
    )

    expected_columns = {
        "Date",
        "Hour",
        "Status",
        "LFDA Rate ($/MWh)",
    }

    missing = (
        expected_columns
        - set(df.columns)
    )

    if missing:
        raise ValueError(
            "LFDA missing columns: "
            f"{sorted(missing)}"
        )

    result = pd.DataFrame({
        "market_date":
            pd.to_datetime(
                df["Date"]
            ),

        "hour_ending_est":
            pd.to_numeric(
                df["Hour"],
                errors="raise",
            ),

        "lfda_status":
            df["Status"],

        "lfda_cad_per_mwh":
            pd.to_numeric(
                df[
                    "LFDA Rate ($/MWh)"
                ],
                errors="coerce",
            ),
    })

    result = add_market_timestamps(
        result
    )

    validate_unique_hours(
        result,
        "LFDA",
    )

    return result[
        [
            "market_date",
            "hour_ending_est",
            "interval_start_utc",
            "interval_end_utc",
            "lfda_status",
            "lfda_cad_per_mwh",
        ]
    ]


# ============================================================
# Intertie
# ============================================================

def _find_multilevel_column(
    columns,
    level_0=None,
    level_1=None,
):

    matches = []

    for col in columns:

        first = str(
            col[0]
        ).strip()

        second = str(
            col[1]
        ).strip()

        if (
            level_0 is not None
            and first != level_0
        ):
            continue

        if (
            level_1 is not None
            and second != level_1
        ):
            continue

        matches.append(
            col
        )

    if len(matches) != 1:
        raise ValueError(
            "Could not uniquely identify column "
            f"level_0={level_0}, "
            f"level_1={level_1}. "
            f"Matches={matches}"
        )

    return matches[0]


def parse_intertie(
    path: Path = INTERTIE_PATH,
) -> pd.DataFrame:
    """
    Parse yearly IESO intertie schedules and actual flows.

    Output convention:
    scheduled_net_import_mw > 0
        Ontario scheduled net importer.

    actual_net_import_mw > 0
        actual power flow into Ontario.

    Source Flow convention is retained separately:
    positive source Flow = outward / export direction;
    negative source Flow = into Ontario.
    """

    df = pd.read_csv(
        path,
        skiprows=3,
        header=[0, 1],
    )

    date_col = _find_multilevel_column(
        df.columns,
        level_1="Date",
    )

    hour_col = _find_multilevel_column(
        df.columns,
        level_1="Hour",
    )

    total_import_col = (
        _find_multilevel_column(
            df.columns,
            level_0="Total",
            level_1="Imp",
        )
    )

    total_export_col = (
        _find_multilevel_column(
            df.columns,
            level_0="Total",
            level_1="Exp",
        )
    )

    total_flow_col = (
        _find_multilevel_column(
            df.columns,
            level_0="Total",
            level_1="Flow",
        )
    )

    result = pd.DataFrame({
        "market_date":
            pd.to_datetime(
                df[date_col]
            ),

        "hour_ending_est":
            pd.to_numeric(
                df[hour_col],
                errors="raise",
            ),

        "scheduled_import_mw":
            pd.to_numeric(
                df[
                    total_import_col
                ],
                errors="coerce",
            ),

        "scheduled_export_mw":
            pd.to_numeric(
                df[
                    total_export_col
                ],
                errors="coerce",
            ),

        "actual_flow_source_mw":
            pd.to_numeric(
                df[
                    total_flow_col
                ],
                errors="coerce",
            ),
    })

    # Positive means net import into Ontario.
    result[
        "scheduled_net_import_mw"
    ] = (
        result[
            "scheduled_import_mw"
        ]
        - result[
            "scheduled_export_mw"
        ]
    )

    # IESO source Flow sign:
    # negative = into Ontario.
    #
    # Flip it so our derived metric has the
    # intuitive convention:
    # positive = Ontario net import.
    result[
        "actual_net_import_mw"
    ] = (
        -result[
            "actual_flow_source_mw"
        ]
    )

    result = add_market_timestamps(
        result
    )

    validate_unique_hours(
        result,
        "Intertie",
    )

    return result[
        [
            "market_date",
            "hour_ending_est",
            "interval_start_utc",
            "interval_end_utc",
            "scheduled_import_mw",
            "scheduled_export_mw",
            "scheduled_net_import_mw",
            "actual_flow_source_mw",
            "actual_net_import_mw",
        ]
    ]


# ============================================================
# Generation
# ============================================================

def _local(
    tag: str,
) -> str:

    return tag.split(
        "}"
    )[-1]


def _find_text(
    element,
    tag_name: str,
):

    for elem in element.iter():

        if (
            _local(elem.tag)
            == tag_name
        ):

            if elem.text is None:
                return None

            return (
                elem.text.strip()
            )

    return None


def _parse_delivery_day(
    day_text: str,
    delivery_year: int,
) -> pd.Timestamp:
    """
    Support either full date strings or day-of-year
    representations.
    """

    text = str(
        day_text
    ).strip()

    # Full calendar date.
    if (
        "-" in text
        or "/" in text
    ):
        return pd.Timestamp(
            text
        ).normalize()

    # Otherwise interpret as day-of-year.
    day_number = int(
        text
    )

    return (
        pd.Timestamp(
            year=delivery_year,
            month=1,
            day=1,
        )
        + pd.Timedelta(
            days=day_number - 1
        )
    )


def _slugify_fuel(
    fuel: str,
) -> str:

    value = (
        str(fuel)
        .strip()
        .lower()
    )

    value = re.sub(
        r"[^a-z0-9]+",
        "_",
        value,
    )

    return value.strip(
        "_"
    )


def parse_generation(
    path: Path = GENERATION_PATH,
) -> pd.DataFrame:

    tree = ET.parse(
        path
    )

    root = tree.getroot()

    delivery_year_text = (
        _find_text(
            root,
            "DeliveryYear",
        )
    )

    if delivery_year_text is None:
        raise ValueError(
            "Generation report missing DeliveryYear."
        )

    delivery_year = int(
        delivery_year_text
    )

    rows = []

    for daily in root.iter():

        if (
            _local(daily.tag)
            != "DailyData"
        ):
            continue

        day_text = (
            _find_text(
                daily,
                "Day",
            )
        )

        if day_text is None:
            raise ValueError(
                "DailyData missing Day."
            )

        market_date = (
            _parse_delivery_day(
                day_text,
                delivery_year,
            )
        )

        for hourly in daily:

            if (
                _local(hourly.tag)
                != "HourlyData"
            ):
                continue

            hour_text = (
                _find_text(
                    hourly,
                    "Hour",
                )
            )

            if hour_text is None:
                raise ValueError(
                    "HourlyData missing Hour."
                )

            hour = int(
                hour_text
            )

            for fuel_total in hourly:

                if (
                    _local(
                        fuel_total.tag
                    )
                    != "FuelTotal"
                ):
                    continue

                fuel = (
                    _find_text(
                        fuel_total,
                        "Fuel",
                    )
                )

                output = (
                    _find_text(
                        fuel_total,
                        "Output",
                    )
                )

                quality = (
                    _find_text(
                        fuel_total,
                        "OutputQuality",
                    )
                )

                if fuel is None:
                    continue

                rows.append({
                    "market_date":
                        market_date,

                    "hour_ending_est":
                        hour,

                    "fuel":
                        fuel.strip(),

                    "output_mwh":
                        (
                            float(output)
                            if output
                            not in (
                                None,
                                "",
                            )
                            else np.nan
                        ),

                    "output_quality":
                        (
                            float(quality)
                            if quality
                            not in (
                                None,
                                "",
                            )
                            else np.nan
                        ),
                })

    long = pd.DataFrame(
        rows
    )

    if long.empty:
        raise ValueError(
            "No generation records parsed."
        )

    duplicates = (
        long.duplicated(
            subset=[
                "market_date",
                "hour_ending_est",
                "fuel",
            ]
        )
        .sum()
    )

    if duplicates:
        raise ValueError(
            "Generation parser found "
            f"{duplicates} duplicate "
            "date/hour/fuel records."
        )

    # --------------------------------------------------
    # Wide hourly output table
    # --------------------------------------------------

    output_wide = (
        long
        .pivot(
            index=[
                "market_date",
                "hour_ending_est",
            ],
            columns="fuel",
            values="output_mwh",
        )
        .reset_index()
    )

    # Rename fuel columns dynamically.
    rename_output = {}

    for col in output_wide.columns:

        if col in (
            "market_date",
            "hour_ending_est",
        ):
            continue

        rename_output[col] = (
            "generation_"
            f"{_slugify_fuel(col)}"
            "_mwh"
        )

    output_wide = (
        output_wide.rename(
            columns=rename_output
        )
    )

    # --------------------------------------------------
    # QA summary per hour
    # --------------------------------------------------

    long[
        "quality_issue"
    ] = (
        long[
            "output_quality"
        ]
        .fillna(0)
        != 0
    )

    long[
        "missing_output"
    ] = (
        long[
            "output_mwh"
        ]
        .isna()
    )

    qa = (
        long
        .groupby(
            [
                "market_date",
                "hour_ending_est",
            ],
            as_index=False,
        )
        .agg(
            generation_quality_issue_count=(
                "quality_issue",
                "sum",
            ),

            generation_missing_output_count=(
                "missing_output",
                "sum",
            ),
        )
    )

    result = output_wide.merge(
        qa,
        on=[
            "market_date",
            "hour_ending_est",
        ],
        how="left",
        validate="one_to_one",
    )

    result = add_market_timestamps(
        result
    )

    validate_unique_hours(
        result,
        "Generation",
    )

    # Put identifiers first.
    id_columns = [
        "market_date",
        "hour_ending_est",
        "interval_start_utc",
        "interval_end_utc",
    ]

    remaining = [
        col
        for col in result.columns
        if col not in id_columns
    ]

    result = result[
        id_columns
        + remaining
    ]

    return result


# ============================================================
# Main build
# ============================================================

def main():

    for path in [
        LFDA_PATH,
        GENERATION_PATH,
        INTERTIE_PATH,
    ]:

        if not path.exists():
            raise FileNotFoundError(
                path
            )

    print(
        "Parsing LFDA..."
    )

    lfda = parse_lfda()

    print(
        "Parsing intertie data..."
    )

    intertie = (
        parse_intertie()
    )

    print(
        "Parsing generation data..."
    )

    generation = (
        parse_generation()
    )

    # --------------------------------------------------
    # Save
    # --------------------------------------------------

    LFDA_OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    lfda.to_parquet(
        LFDA_OUTPUT,
        index=False,
    )

    intertie.to_parquet(
        INTERTIE_OUTPUT,
        index=False,
    )

    generation.to_parquet(
        GENERATION_OUTPUT,
        index=False,
    )

    # ==================================================
    # Diagnostics
    # ==================================================

    print()
    print(
        "Market outcome ingestion complete"
    )
    print(
        "================================="
    )

    # LFDA
    print()
    print(
        "LFDA"
    )
    print(
        "----"
    )

    print(
        f"Rows: {len(lfda):,}"
    )

    print(
        "Date range:",
        lfda["market_date"].min(),
        "→",
        lfda["market_date"].max(),
    )

    print(
        "Missing LFDA values:",
        lfda[
            "lfda_cad_per_mwh"
        ].isna().sum(),
    )

    post_launch = lfda[
        lfda["market_date"]
        >= pd.Timestamp(
            "2025-05-03"
        )
    ]

    print(
        "Missing LFDA values "
        "from 2025-05-03:",
        post_launch[
            "lfda_cad_per_mwh"
        ].isna().sum(),
    )

    # Intertie
    print()
    print(
        "INTERTIE"
    )
    print(
        "--------"
    )

    print(
        f"Rows: {len(intertie):,}"
    )

    print(
        "Missing scheduled imports:",
        intertie[
            "scheduled_import_mw"
        ].isna().sum(),
    )

    print(
        "Missing scheduled exports:",
        intertie[
            "scheduled_export_mw"
        ].isna().sum(),
    )

    print(
        "Missing actual flows:",
        intertie[
            "actual_net_import_mw"
        ].isna().sum(),
    )

    correlation = (
        intertie[
            "scheduled_net_import_mw"
        ]
        .corr(
            intertie[
                "actual_net_import_mw"
            ]
        )
    )

    print(
        "Scheduled-vs-actual "
        "net-import correlation:",
        round(
            correlation,
            3,
        ),
    )

    # Generation
    print()
    print(
        "GENERATION"
    )
    print(
        "----------"
    )

    print(
        f"Rows: {len(generation):,}"
    )

    generation_columns = [
        col
        for col in generation.columns
        if (
            col.startswith(
                "generation_"
            )
            and col.endswith(
                "_mwh"
            )
        )
    ]

    print(
        "Fuel output columns:"
    )

    for col in generation_columns:
        print(
            f"  {col}"
        )

    print()
    print(
        "Missing output counts:"
    )

    print(
        generation[
            generation_columns
        ]
        .isna()
        .sum()
        .to_string()
    )

    print()
    print(
        "Hours with ≥1 quality issue:",
        (
            generation[
                "generation_quality_issue_count"
            ]
            > 0
        ).sum(),
    )

    print(
        "Hours with ≥1 missing "
        "fuel output:",
        (
            generation[
                "generation_missing_output_count"
            ]
            > 0
        ).sum(),
    )

    print()
    print(
        "Outputs:"
    )

    print(
        LFDA_OUTPUT
    )

    print(
        GENERATION_OUTPUT
    )

    print(
        INTERTIE_OUTPUT
    )


if __name__ == "__main__":
    main()