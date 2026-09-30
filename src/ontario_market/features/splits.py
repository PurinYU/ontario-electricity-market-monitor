from __future__ import annotations

import numpy as np
import pandas as pd


def add_data_split(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Assign chronological model-development splits.
    """

    result = df.copy()

    year = result[
        "market_date"
    ].dt.year

    result["split"] = np.select(
        [
            year.between(2018, 2023),
            year == 2024,
            year == 2025,
            year == 2026,
        ],
        [
            "train",
            "validation",
            "test",
            "live",
        ],
        default="exclude",
    )

    return result