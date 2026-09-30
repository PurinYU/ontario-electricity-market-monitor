from __future__ import annotations

from pathlib import Path

import matplotlib

# ------------------------------------------------------------
# Use a non-interactive backend.
#
# This reporting script only writes image files and does not
# require a GUI. Agg also makes the script safe to run in
# headless environments such as CI, Docker, or remote servers.
# ------------------------------------------------------------
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ============================================================
# Project root
# ============================================================

# File:
# repo/src/ontario_market/reporting/portfolio_figures.py
#
# parents[0] = reporting
# parents[1] = ontario_market
# parents[2] = src
# parents[3] = repository root
PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[3]
)


# ============================================================
# Input paths
# ============================================================

NAIVE_PATH = (
    PROJECT_ROOT
    / "reports"
    / "model_results"
    / "naive_baselines.csv"
)

SARIMAX_PATH = (
    PROJECT_ROOT
    / "reports"
    / "model_results"
    / "sarimax_final_test_metrics.csv"
)

XGBOOST_PATH = (
    PROJECT_ROOT
    / "reports"
    / "model_results"
    / "xgboost_final_test_metrics.csv"
)

TEMPERATURE_DIAGNOSTICS_PATH = (
    PROJECT_ROOT
    / "reports"
    / "model_results"
    / "diagnostics"
    / "metrics_by_temperature.csv"
)

CONDITIONED_ASSOCIATIONS_PATH = (
    PROJECT_ROOT
    / "reports"
    / "market_analysis"
    / "conditioned_market_associations.csv"
)

DAILY_STRESS_PATH = (
    PROJECT_ROOT
    / "reports"
    / "market_analysis"
    / "daily_market_stress_summary.csv"
)

MARKET_STRESS_HOURLY_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "market_stress_monitor_hourly.parquet"
)


# ============================================================
# Output path
# ============================================================

OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "figures"
    / "portfolio"
)


# ============================================================
# Shared helpers
# ============================================================

def ensure_inputs_exist() -> None:
    """
    Fail early if any required input artifact is missing.
    """

    paths = [
        NAIVE_PATH,
        SARIMAX_PATH,
        XGBOOST_PATH,
        TEMPERATURE_DIAGNOSTICS_PATH,
        CONDITIONED_ASSOCIATIONS_PATH,
        DAILY_STRESS_PATH,
        MARKET_STRESS_HOURLY_PATH,
    ]

    missing = [
        path
        for path in paths
        if not path.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing portfolio figure input files:\n"
            + "\n".join(
                str(path)
                for path in missing
            )
        )


def save_figure(
    fig,
    filename: str,
) -> None:
    """
    Save a figure reproducibly to the portfolio output folder.
    """

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIR
        / filename
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(
        fig
    )

    try:
        display_path = (
            output_path
            .relative_to(
                PROJECT_ROOT
            )
        )
    except ValueError:
        display_path = output_path

    print(
        f"Saved: {display_path}"
    )


# ============================================================
# Figure 1
# Final held-out model comparison
# ============================================================

def figure_model_comparison() -> None:

    naive = pd.read_csv(
        NAIVE_PATH
    )

    sarimax = pd.read_csv(
        SARIMAX_PATH
    )

    xgboost = pd.read_csv(
        XGBOOST_PATH
    )

    naive_test = naive[
        (
            naive["model"]
            == "Naive-24h"
        )
        &
        (
            naive["split"]
            == "test"
        )
    ]

    if len(naive_test) != 1:
        raise ValueError(
            "Expected exactly one Naive-24h test row."
        )

    comparison = pd.DataFrame({
        "model": [
            "Naive-24h",
            "SARIMAX",
            "XGBoost",
        ],
        "rmse_mw": [
            naive_test[
                "rmse_mw"
            ].iloc[0],

            sarimax[
                "rmse_mw"
            ].iloc[0],

            xgboost[
                "rmse_mw"
            ].iloc[0],
        ],
    })

    fig, ax = plt.subplots(
        figsize=(7.5, 5)
    )

    bars = ax.bar(
        comparison[
            "model"
        ],
        comparison[
            "rmse_mw"
        ],
    )

    ax.set_title(
        "2025 Held-Out Demand Forecast RMSE",
        fontsize=14,
        pad=14,
    )

    ax.set_ylabel(
        "RMSE (MW)"
    )

    ax.set_xlabel(
        ""
    )

    ax.set_ylim(
        0,
        comparison[
            "rmse_mw"
        ].max()
        * 1.20,
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    for bar, value in zip(
        bars,
        comparison[
            "rmse_mw"
        ],
    ):
        ax.text(
            bar.get_x()
            + bar.get_width()
            / 2,
            bar.get_height()
            + 20,
            f"{value:,.0f} MW",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    naive_rmse = comparison.loc[
        comparison["model"]
        == "Naive-24h",
        "rmse_mw",
    ].iloc[0]

    xgb_rmse = comparison.loc[
        comparison["model"]
        == "XGBoost",
        "rmse_mw",
    ].iloc[0]

    improvement = (
        (
            naive_rmse
            - xgb_rmse
        )
        / naive_rmse
        * 100
    )

    ax.text(
        0.98,
        0.95,
        (
            "XGBoost vs Naive-24h\n"
            f"{improvement:.1f}% lower RMSE"
        ),
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=10,
    )

    fig.tight_layout()

    save_figure(
        fig,
        "01_final_model_comparison.png",
    )


# ============================================================
# Figure 2
# Forecast error by temperature regime
# ============================================================

def figure_temperature_error() -> None:

    df = pd.read_csv(
        TEMPERATURE_DIAGNOSTICS_PATH
    )

    df = df[
        df["model"]
        == "XGBoost"
    ].copy()

    temperature_order = [
        "≤0°C",
        "0–8°C",
        "8–14°C",
        "14–22°C",
        "≥22°C",
    ]

    df[
        "temperature_band"
    ] = pd.Categorical(
        df[
            "temperature_band"
        ],
        categories=temperature_order,
        ordered=True,
    )

    df = (
        df
        .sort_values(
            "temperature_band"
        )
        .reset_index(
            drop=True
        )
    )

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    bars = ax.bar(
        df[
            "temperature_band"
        ].astype(str),
        df[
            "rmse_mw"
        ],
    )

    ax.set_title(
        "Forecast Error Rises Under Hot Conditions",
        fontsize=14,
        pad=14,
    )

    ax.set_xlabel(
        (
            "Mean temperature across "
            "4 representative Ontario stations"
        )
    )

    ax.set_ylabel(
        "XGBoost RMSE (MW)"
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    ax.set_ylim(
        0,
        df[
            "rmse_mw"
        ].max()
        * 1.20,
    )

    for bar, value, n in zip(
        bars,
        df[
            "rmse_mw"
        ],
        df[
            "n"
        ],
    ):

        ax.text(
            bar.get_x()
            + bar.get_width()
            / 2,
            bar.get_height()
            + 18,
            (
                f"{value:,.0f} MW\n"
                f"n={int(n):,}"
            ),
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()

    save_figure(
        fig,
        "02_rmse_by_temperature_band.png",
    )


# ============================================================
# Figure 3
# Raw vs conditioned market associations
# ============================================================

def figure_conditioned_associations() -> None:

    df = pd.read_csv(
        CONDITIONED_ASSOCIATIONS_PATH
    )

    label_map = {
        (
            "forecast_deviation -> "
            "generation_gas_mwh"
        ):
            "Gas generation",

        (
            "forecast_deviation -> "
            "gas_share_core_pct"
        ):
            "Gas share",

        (
            "forecast_deviation -> "
            "actual_net_import_mw"
        ):
            "Actual net imports",

        (
            "forecast_deviation -> "
            "actual_minus_scheduled_net_import_mw"
        ):
            (
                "Actual vs scheduled\n"
                "net imports"
            ),

        (
            "forecast_deviation -> "
            "lfda_cad_per_mwh"
        ):
            "Signed LFDA",

        (
            "|forecast_deviation| -> |LFDA|"
        ):
            (
                "|Forecast miss|\n"
                "vs |LFDA|"
            ),
    }

    df[
        "label"
    ] = (
        df[
            "relationship"
        ]
        .map(
            label_map
        )
    )

    if (
        df[
            "label"
        ]
        .isna()
        .any()
    ):

        missing = df.loc[
            df[
                "label"
            ].isna(),
            "relationship",
        ].tolist()

        raise ValueError(
            "Unmapped relationship labels: "
            f"{missing}"
        )

    desired_order = [
        "Gas generation",
        "Gas share",
        "Actual net imports",
        (
            "Actual vs scheduled\n"
            "net imports"
        ),
        "Signed LFDA",
        (
            "|Forecast miss|\n"
            "vs |LFDA|"
        ),
    ]

    df[
        "label"
    ] = pd.Categorical(
        df[
            "label"
        ],
        categories=desired_order,
        ordered=True,
    )

    df = (
        df
        .sort_values(
            "label"
        )
        .reset_index(
            drop=True
        )
    )

    y = np.arange(
        len(df)
    )

    height = 0.34

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    raw_bars = ax.barh(
        y - height / 2,
        df[
            "raw_spearman"
        ],
        height=height,
        label="Raw",
    )

    conditioned_bars = ax.barh(
        y + height / 2,
        df[
            "conditioned_spearman"
        ],
        height=height,
        label="Conditioned",
    )

    ax.axvline(
        0,
        linewidth=1,
    )

    ax.set_yticks(
        y
    )

    ax.set_yticklabels(
        df[
            "label"
        ]
    )

    ax.invert_yaxis()

    ax.set_xlabel(
        "Spearman correlation"
    )

    ax.set_title(
        (
            "Market Co-Movement Is Mostly Explained "
            "by Operating Conditions"
        ),
        fontsize=14,
        pad=14,
    )

    ax.legend(
        frameon=False
    )

    ax.grid(
        axis="x",
        alpha=0.25,
    )

    max_abs = max(
        df[
            "raw_spearman"
        ].abs().max(),

        df[
            "conditioned_spearman"
        ].abs().max(),
    )

    limit = max(
        0.35,
        max_abs
        * 1.25,
    )

    ax.set_xlim(
        -limit,
        limit,
    )

    for bars in [
        raw_bars,
        conditioned_bars,
    ]:

        for bar in bars:

            value = (
                bar.get_width()
            )

            if value >= 0:

                x_position = (
                    value
                    + 0.012
                )

                horizontal_alignment = (
                    "left"
                )

            else:

                x_position = (
                    value
                    - 0.012
                )

                horizontal_alignment = (
                    "right"
                )

            ax.text(
                x_position,
                bar.get_y()
                + bar.get_height()
                / 2,
                f"{value:.3f}",
                va="center",
                ha=horizontal_alignment,
                fontsize=8,
            )

    fig.text(
        0.5,
        0.015,
        (
            "Conditioned on realized demand, temperature, "
            "hour-of-day, day-of-week, and month. "
            "Associations are descriptive, not causal."
        ),
        ha="center",
        fontsize=8,
    )

    fig.tight_layout(
        rect=[
            0,
            0.045,
            1,
            1,
        ]
    )

    save_figure(
        fig,
        "03_raw_vs_conditioned_market_associations.png",
    )


# ============================================================
# Figure 4
# Market Stress Monitor — highest-signal dates
# ============================================================

def figure_stress_monitor_dates() -> None:

    df = pd.read_csv(
        DAILY_STRESS_PATH,
        parse_dates=[
            "market_date"
        ],
    )

    # Rank explicitly instead of relying on CSV row order.
    ranked = (
        df
        .sort_values(
            [
                "max_signal_count",
                "mean_signal_share_pct",
            ],
            ascending=[
                False,
                False,
            ],
        )
        .reset_index(
            drop=True
        )
    )

    top = (
        ranked
        .head(10)
        .copy()
    )

    # Plot chronologically for readability.
    top = (
        top
        .sort_values(
            "market_date"
        )
        .reset_index(
            drop=True
        )
    )

    top[
        "date_label"
    ] = (
        top[
            "market_date"
        ]
        .dt.strftime(
            "%b %d"
        )
    )

    fig, ax = plt.subplots(
        figsize=(9, 5.5)
    )

    bars = ax.bar(
        top[
            "date_label"
        ],
        top[
            "mean_signal_share_pct"
        ],
    )

    ax.set_title(
        (
            "Market Stress Monitor — "
            "Highest-Signal Dates"
        ),
        fontsize=14,
        pad=28,
    )

    ax.text(
        0.5,
        1.015,
        (
            "Rule-based screening using five "
            "transparent operational signals"
        ),
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=9,
    )

    ax.set_xlabel(
        "2025 date"
    )

    ax.set_ylabel(
        (
            "Average share of monitoring "
            "signals active (%)"
        )
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    ax.set_ylim(
        0,
        max(
            70,
            top[
                "mean_signal_share_pct"
            ].max()
            * 1.18,
        ),
    )

    ax.tick_params(
        axis="x",
        rotation=45,
    )

    for bar, value in zip(
        bars,
        top[
            "mean_signal_share_pct"
        ],
    ):

        ax.text(
            bar.get_x()
            + bar.get_width()
            / 2,
            bar.get_height()
            + 1.2,
            f"{value:.0f}%",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.text(
        0.5,
        0.015,
        (
            "Signals: high demand • |forecast error| > 1,000 MW • "
            "extreme temperature • high gas share • high |LFDA|. "
            "This is a screening tool, not a calibrated stress index."
        ),
        ha="center",
        fontsize=8,
    )

    fig.tight_layout(
        rect=[
            0,
            0.055,
            1,
            1,
        ]
    )

    save_figure(
        fig,
        "04_market_stress_monitor_top_dates.png",
    )


# ============================================================
# Figure 5
# 2025-06-24 operational case study
# ============================================================

def figure_operational_case_study() -> None:

    df = pd.read_parquet(
        MARKET_STRESS_HOURLY_PATH
    ).copy()

    df[
        "market_date"
    ] = pd.to_datetime(
        df[
            "market_date"
        ]
    )

    case_date = pd.Timestamp(
        "2025-06-24"
    )

    day = df[
        df[
            "market_date"
        ]
        == case_date
    ].copy()

    if day.empty:
        raise ValueError(
            "No rows found for "
            "2025-06-24."
        )

    day = (
        day
        .sort_values(
            "hour_ending_est"
        )
        .reset_index(
            drop=True
        )
    )

    # Forecast can always be reconstructed from:
    # actual - deviation.
    if (
        "forecast_demand_mw"
        not in day.columns
    ):
        day[
            "forecast_demand_mw"
        ] = (
            day[
                "ontario_demand_mw"
            ]
            - day[
                "forecast_deviation_mw"
            ]
        )

    required_columns = [
        "hour_ending_est",
        "ontario_demand_mw",
        "forecast_demand_mw",
        "forecast_deviation_mw",
        "gas_share_core_pct",
        "actual_net_import_mw",
        "lfda_cad_per_mwh",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in day.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing required columns "
            "for case-study figure: "
            f"{missing_columns}"
        )

    x = day[
        "hour_ending_est"
    ]

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(
            10,
            11,
        ),
        sharex=True,
        gridspec_kw={
            "hspace": 0.22
        },
    )

    ax1 = axes[0]
    ax2 = axes[1]
    ax3 = axes[2]
    ax4 = axes[3]

    # --------------------------------------------------------
    # Shared high-signal afternoon window
    # --------------------------------------------------------

    # HE15–19 corresponds to hourly intervals whose Hour
    # Ending values are 15 through 19.
    for ax in axes:

        ax.axvspan(
            14.5,
            19.5,
            alpha=0.08,
            zorder=0,
        )

    # --------------------------------------------------------
    # Figure-level title
    # --------------------------------------------------------

    fig.suptitle(
        (
            "2025-06-24 "
            "Operational Case Study"
        ),
        fontsize=15,
        y=0.992,
    )

    fig.text(
        0.5,
        0.962,
        (
            "High demand, underforecasting, elevated gas reliance "
            "and LFDA clustered in the afternoon"
        ),
        ha="center",
        fontsize=10,
    )

    # ========================================================
    # Panel 1
    # Actual vs forecast demand
    # ========================================================

    ax1.plot(
        x,
        day[
            "ontario_demand_mw"
        ],
        marker="o",
        linewidth=2,
        label="Actual demand",
    )

    ax1.plot(
        x,
        day[
            "forecast_demand_mw"
        ],
        marker="o",
        linewidth=2,
        linestyle="--",
        label="Forecast demand",
    )

    ax1.set_ylabel(
        "Demand (MW)"
    )

    ax1.legend(
        loc="upper left",
        frameon=False,
    )

    ax1.grid(
        alpha=0.25,
    )

    ax1.text(
        17,
        0.86,
        "High-signal afternoon window",
        transform=ax1.get_xaxis_transform(),
        ha="center",
        va="top",
        fontsize=8,
    )

    peak_idx = (
        day[
            "ontario_demand_mw"
        ]
        .idxmax()
    )

    peak_he = int(
        day.loc[
            peak_idx,
            "hour_ending_est",
        ]
    )

    peak_demand = (
        day.loc[
            peak_idx,
            "ontario_demand_mw",
        ]
    )

    ax1.annotate(
        (
            "Peak demand\n"
            f"HE{peak_he}: "
            f"{peak_demand:,.0f} MW"
        ),
        xy=(
            peak_he,
            peak_demand,
        ),
        xytext=(
            20.3,
            peak_demand - 900,
        ),
        arrowprops={
            "arrowstyle": "->"
        },
        fontsize=9,
        ha="left",
        va="top",
    )

    # ========================================================
    # Panel 2
    # Forecast deviation
    # ========================================================

    ax2.bar(
        x,
        day[
            "forecast_deviation_mw"
        ],
    )

    ax2.axhline(
        0,
        linewidth=1,
    )

    ax2.set_ylabel(
        (
            "Forecast deviation\n"
            "(MW)"
        )
    )

    ax2.grid(
        axis="y",
        alpha=0.25,
    )

    max_dev_idx = (
        day[
            "forecast_deviation_mw"
        ]
        .idxmax()
    )

    max_dev_he = int(
        day.loc[
            max_dev_idx,
            "hour_ending_est",
        ]
    )

    max_dev = (
        day.loc[
            max_dev_idx,
            "forecast_deviation_mw",
        ]
    )

    ax2.annotate(
        (
            "Largest underforecast\n"
            f"HE{max_dev_he}: "
            f"+{max_dev:,.0f} MW"
        ),
        xy=(
            max_dev_he,
            max_dev,
        ),
        xytext=(
            13.8,
            max_dev - 500,
        ),
        arrowprops={
            "arrowstyle": "->"
        },
        fontsize=9,
        ha="left",
        va="top",
    )

    # ========================================================
    # Panel 3
    # Gas share + actual net imports
    # ========================================================

    ax3.plot(
        x,
        day[
            "gas_share_core_pct"
        ],
        marker="o",
        linewidth=2,
        label="Gas share (%)",
    )

    ax3.set_ylabel(
        "Gas share (%)"
    )

    ax3.grid(
        alpha=0.25,
    )

    ax3b = (
        ax3
        .twinx()
    )

    ax3b.bar(
        x,
        day[
            "actual_net_import_mw"
        ],
        alpha=0.25,
        label=(
            "Actual net imports (MW)"
        ),
    )

    ax3b.axhline(
        0,
        linewidth=1,
    )

    ax3b.set_ylabel(
        (
            "Net imports (MW)\n"
            "(+ import / − export)"
        )
    )

    lines1, labels1 = (
        ax3
        .get_legend_handles_labels()
    )

    lines2, labels2 = (
        ax3b
        .get_legend_handles_labels()
    )

    ax3.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="upper left",
        frameon=False,
    )

    max_gas_idx = (
        day[
            "gas_share_core_pct"
        ]
        .idxmax()
    )

    max_gas_he = int(
        day.loc[
            max_gas_idx,
            "hour_ending_est",
        ]
    )

    max_gas = (
        day.loc[
            max_gas_idx,
            "gas_share_core_pct",
        ]
    )

    ax3.annotate(
        (
            "Peak gas share\n"
            f"HE{max_gas_he}: "
            f"{max_gas:.1f}%"
        ),
        xy=(
            max_gas_he,
            max_gas,
        ),
        xytext=(
            13.5,
            max_gas - 2.0,
        ),
        arrowprops={
            "arrowstyle": "->"
        },
        fontsize=9,
        ha="left",
        va="top",
    )

    # ========================================================
    # Panel 4
    # LFDA
    # ========================================================

    ax4.plot(
        x,
        day[
            "lfda_cad_per_mwh"
        ],
        marker="o",
        linewidth=2,
    )

    ax4.axhline(
        0,
        linewidth=1,
    )

    ax4.set_ylabel(
        (
            "LFDA\n"
            "($/MWh)"
        )
    )

    ax4.set_xlabel(
        "Hour Ending (EST)"
    )

    ax4.set_xticks(
        list(
            range(
                1,
                25,
            )
        )
    )

    ax4.grid(
        alpha=0.25,
    )

    max_lfda_idx = (
        day[
            "lfda_cad_per_mwh"
        ]
        .abs()
        .idxmax()
    )

    max_lfda_he = int(
        day.loc[
            max_lfda_idx,
            "hour_ending_est",
        ]
    )

    max_lfda = (
        day.loc[
            max_lfda_idx,
            "lfda_cad_per_mwh",
        ]
    )

    ax4.annotate(
        (
            "Peak |LFDA|\n"
            f"HE{max_lfda_he}: "
            f"${max_lfda:,.2f}/MWh"
        ),
        xy=(
            max_lfda_he,
            max_lfda,
        ),
        xytext=(
            11.3,
            90,
        ),
        arrowprops={
            "arrowstyle": "->"
        },
        fontsize=9,
        ha="left",
        va="top",
    )

    # --------------------------------------------------------
    # Shared x-axis limits
    # --------------------------------------------------------

    for ax in axes:

        ax.set_xlim(
            0.5,
            24.5,
        )

    # --------------------------------------------------------
    # Methodological footnote
    # --------------------------------------------------------

    fig.text(
        0.5,
        0.015,
        (
            "Forecast deviation = Actual demand − Forecast demand; "
            "positive values indicate underforecasting.\n"
            "Co-occurrence is descriptive and does not imply that "
            "forecast error caused the observed market outcomes."
        ),
        ha="center",
        fontsize=8,
    )

    fig.tight_layout(
        rect=[
            0,
            0.055,
            1,
            0.94,
        ]
    )

    save_figure(
        fig,
        "05_operational_case_study_2025_06_24.png",
    )


# ============================================================
# Main
# ============================================================

def main() -> None:

    ensure_inputs_exist()

    print(
        "Generating portfolio figures"
    )

    print(
        "============================"
    )

    figure_model_comparison()

    figure_temperature_error()

    figure_conditioned_associations()

    figure_stress_monitor_dates()

    figure_operational_case_study()

    print()

    print(
        "Portfolio figure generation complete."
    )

    try:
        display_output_dir = (
            OUTPUT_DIR
            .relative_to(
                PROJECT_ROOT
            )
        )
    except ValueError:
        display_output_dir = (
            OUTPUT_DIR
        )

    print(
        f"Output directory: "
        f"{display_output_dir}"
    )


if __name__ == "__main__":
    main()