"""Generate publication-quality Exploratory Data Analysis (EDA) figures.

Saves all analytical visualizations into reports/figures/ for executive reporting.
"""

import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR, PROCESSED_DATA_PATH
from src.preprocessing import load_and_clean_data

# Visual Style Configuration
sns.set_theme(style="whitegrid", font="sans-serif")
plt.rcParams.update(
    {
        "figure.titlesize": 16,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "figure.autolayout": True,
        "figure.dpi": 300,
    }
)

CHURN_PALETTE = {"No": "#2b5c8f", "Yes": "#d95f02"}
CHURN_COLORS = ["#2b5c8f", "#d95f02"]  # [Retained, Churned]


def plot_churn_distribution(df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot target variable distribution (bar and donut)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    counts = df["Churn"].value_counts()
    pcts = df["Churn"].value_counts(normalize=True) * 100

    # Subplot 1: Count Bar Chart
    bars = sns.barplot(
        x=counts.index,
        y=counts.values,
        ax=axes[0],
        palette=CHURN_PALETTE,
        order=["No", "Yes"],
    )
    axes[0].set_title("Customer Churn Volume", fontweight="bold")
    axes[0].set_xlabel("Churn Status")
    axes[0].set_ylabel("Customer Count")
    axes[0].set_ylim(0, counts.max() * 1.15)
    for p, val, pct in zip(bars.patches, counts[["No", "Yes"]], pcts[["No", "Yes"]]):
        axes[0].annotate(
            f"{val:,}\n({pct:.1f}%)",
            (p.get_x() + p.get_width() / 2.0, p.get_height() + 100),
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

    # Subplot 2: Donut Chart
    axes[1].pie(
        counts[["No", "Yes"]],
        labels=["Retained (No)", "Churned (Yes)"],
        autopct="%1.1f%%",
        startangle=140,
        colors=CHURN_COLORS,
        explode=(0, 0.08),
        wedgeprops={"edgecolor": "white", "linewidth": 2, "width": 0.6},
        textprops={"fontsize": 11, "fontweight": "bold"},
    )
    axes[1].set_title("Proportional Churn Ratio", fontweight="bold")

    fig.suptitle(
        "Executive Baseline: Class Imbalance & Churn Distribution (N = 7,043)",
        fontsize=16,
        fontweight="bold",
        y=1.03,
    )
    save_path = output_dir / "01_churn_distribution.png"
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    return save_path


def plot_contract_churn(df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot churn rate by contract type."""
    contract_stats = (
        df.groupby("Contract")["churn_value"]
        .agg(["count", "mean", "sum"])
        .reset_index()
    )
    contract_stats["churn_rate_pct"] = contract_stats["mean"] * 100
    contract_stats = contract_stats.sort_values(
        by="churn_rate_pct", ascending=False
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = sns.barplot(
        data=contract_stats,
        x="Contract",
        y="churn_rate_pct",
        palette=["#d95f02", "#e6ab02", "#2b5c8f"],
        ax=ax,
    )
    ax.set_title(
        "Customer Churn Rate by Contract Commitment Type",
        fontweight="bold",
        fontsize=14,
    )
    ax.set_xlabel("Contract Type")
    ax.set_ylabel("Churn Rate (%)")
    ax.set_ylim(0, 50)
    ax.axhline(
        26.54,
        color="black",
        linestyle="--",
        alpha=0.7,
        label="Company Baseline (26.5%)",
    )

    for p, row in zip(bars.patches, contract_stats.itertuples()):
        ax.annotate(
            f"{row.churn_rate_pct:.1f}%\n({row.sum:,}/{row.count:,})",
            (p.get_x() + p.get_width() / 2.0, p.get_height() + 1.2),
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    ax.legend(loc="upper right")
    save_path = output_dir / "02_contract_churn_rate.png"
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    return save_path


def plot_tenure_distribution(df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot tenure distribution by churn status."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # KDE overlay
    sns.kdeplot(
        data=df,
        x="tenure",
        hue="Churn",
        palette=CHURN_PALETTE,
        common_norm=False,
        fill=True,
        alpha=0.35,
        linewidth=2,
        ax=axes[0],
    )
    axes[0].set_title(
        "Tenure Density by Churn Status (KDE)", fontweight="bold"
    )
    axes[0].set_xlabel("Tenure (Months)")
    axes[0].set_ylabel("Density")

    # Cohort Bar
    df["tenure_cohort"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["0-12m", "13-24m", "25-48m", "49-72m"],
    )
    cohort_stats = (
        df.groupby("tenure_cohort")["churn_value"]
        .agg(["count", "mean", "sum"])
        .reset_index()
    )
    cohort_stats["churn_pct"] = cohort_stats["mean"] * 100

    bars = sns.barplot(
        data=cohort_stats,
        x="tenure_cohort",
        y="churn_pct",
        palette="Oranges_r",
        ax=axes[1],
    )
    axes[1].set_title(
        "Churn Rate Across Lifecycle Tenure Buckets", fontweight="bold"
    )
    axes[1].set_xlabel("Tenure Bucket")
    axes[1].set_ylabel("Churn Rate (%)")
    axes[1].set_ylim(0, 55)

    for p, row in zip(bars.patches, cohort_stats.itertuples()):
        axes[1].annotate(
            f"{row.churn_pct:.1f}%\n({row.sum:,}/{row.count:,})",
            (p.get_x() + p.get_width() / 2.0, p.get_height() + 1),
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    fig.suptitle(
        "The Early-Tenure Cliff: High Vulnerability in First 12 Months",
        fontsize=15,
        fontweight="bold",
        y=1.03,
    )
    save_path = output_dir / "03_tenure_distribution_by_churn.png"
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    return save_path


def plot_monthly_charges_distribution(
    df: pd.DataFrame, output_dir: Path
) -> Path:
    """Plot monthly charges distribution comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    sns.kdeplot(
        data=df,
        x="MonthlyCharges",
        hue="Churn",
        palette=CHURN_PALETTE,
        common_norm=False,
        fill=True,
        alpha=0.35,
        linewidth=2,
        ax=axes[0],
    )
    axes[0].set_title("Monthly Charges Density (KDE)", fontweight="bold")
    axes[0].set_xlabel("Monthly Charges ($)")
    axes[0].set_ylabel("Density")

    sns.boxplot(
        data=df,
        x="Churn",
        y="MonthlyCharges",
        palette=CHURN_PALETTE,
        ax=axes[1],
        width=0.4,
    )
    axes[1].set_title(
        "Monthly Charges Quartiles (Boxplot)", fontweight="bold"
    )
    axes[1].set_xlabel("Churn Status")
    axes[1].set_ylabel("Monthly Charges ($)")

    # Print medians on boxplot
    medians = df.groupby("Churn")["MonthlyCharges"].median()
    axes[1].annotate(
        f"Median: ${medians['No']:.2f}",
        xy=(0, medians["No"]),
        xytext=(0.2, medians["No"] - 6),
        fontweight="bold",
        color="#2b5c8f",
        fontsize=10,
    )
    axes[1].annotate(
        f"Median: ${medians['Yes']:.2f}",
        xy=(1, medians["Yes"]),
        xytext=(1.2, medians["Yes"] - 6),
        fontweight="bold",
        color="#d95f02",
        fontsize=10,
    )

    fig.suptitle(
        "Monthly Charges Disparity: Churners Skew Towards Higher ARPU ($70-$100+)",
        fontsize=15,
        fontweight="bold",
        y=1.03,
    )
    save_path = output_dir / "04_monthly_charges_distribution.png"
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    return save_path


def plot_payment_methods(df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot churn rate by payment method and paperless billing."""
    fig, ax = plt.subplots(figsize=(11, 5))

    pay_stats = (
        df.groupby(["PaymentMethod", "PaperlessBilling"])["churn_value"]
        .agg(["count", "mean", "sum"])
        .reset_index()
    )
    pay_stats["churn_pct"] = pay_stats["mean"] * 100
    pay_stats = pay_stats.sort_values(by="churn_pct", ascending=False)

    bars = sns.barplot(
        data=pay_stats,
        x="PaymentMethod",
        y="churn_pct",
        hue="PaperlessBilling",
        palette=["#7570b3", "#1b9e77"],
        ax=ax,
    )
    ax.set_title(
        "Churn Rate by Payment Method & Paperless Billing Adoption",
        fontweight="bold",
        fontsize=14,
    )
    ax.set_xlabel("Payment Method")
    ax.set_ylabel("Churn Rate (%)")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=15, ha="right")
    ax.set_ylim(0, 58)
    ax.axhline(
        26.54,
        color="red",
        linestyle="--",
        alpha=0.6,
        label="Company Baseline (26.5%)",
    )
    ax.legend(title="Paperless Billing", loc="upper right")

    save_path = output_dir / "05_payment_method_churn.png"
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    return save_path


def plot_internet_tech_support(df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot churn rate by Internet Service and Tech Support add-on."""
    fig, ax = plt.subplots(figsize=(10, 5))

    its = (
        df.groupby(["InternetService", "TechSupport"])["churn_value"]
        .agg(["count", "mean", "sum"])
        .reset_index()
    )
    its["churn_pct"] = its["mean"] * 100

    bars = sns.barplot(
        data=its,
        x="InternetService",
        y="churn_pct",
        hue="TechSupport",
        palette={"No": "#d95f02", "Yes": "#2b5c8f"},
        ax=ax,
    )
    ax.set_title(
        "Infrastructure Impact: Fiber Optic vs DSL Stratified by Tech Support",
        fontweight="bold",
        fontsize=14,
    )
    ax.set_xlabel("Internet Service Architecture")
    ax.set_ylabel("Churn Rate (%)")
    ax.set_ylim(0, 58)

    for p in bars.patches:
        h = p.get_height()
        if not np.isnan(h) and h > 0:
            ax.annotate(
                f"{h:.1f}%",
                (p.get_x() + p.get_width() / 2.0, h + 1),
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )

    ax.legend(title="Has Tech Support Plan", loc="upper right")
    save_path = output_dir / "06_internet_and_tech_support_churn.png"
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    return save_path


def plot_correlation_heatmap(df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot correlation heatmap of numeric and binary encoded variables."""
    fig, ax = plt.subplots(figsize=(12, 10))

    # Select numerical & binary encoded columns
    corr_df = df[
        [
            "tenure",
            "MonthlyCharges",
            "TotalCharges",
            "churn_value",
        ]
    ].copy()

    # Add encoded binary variables
    binary_cols = [
        "SeniorCitizen",
        "Partner",
        "Dependents",
        "PhoneService",
        "MultipleLines",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "PaperlessBilling",
    ]
    for col in binary_cols:
        corr_df[col] = (df[col] == "Yes").astype(int)

    corr_matrix = corr_df.corr()

    # Sort columns by correlation with churn_value
    churn_corr = corr_matrix["churn_value"].sort_values(ascending=False)
    sorted_cols = churn_corr.index
    corr_matrix = corr_matrix.loc[sorted_cols, sorted_cols]

    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title(
        "Correlation Heatmap: Numerical & Binary Factors Ranked by Churn Correlation",
        fontweight="bold",
        fontsize=14,
        pad=15,
    )
    save_path = output_dir / "07_correlation_heatmap.png"
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    return save_path


def plot_demographics_churn(df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot churn rate across SeniorCitizen, Partner, and Dependents."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    demos = [
        ("SeniorCitizen", "Senior Citizen Status", ["No", "Yes"]),
        ("Partner", "Has Spouse / Partner", ["No", "Yes"]),
        ("Dependents", "Has Dependents", ["No", "Yes"]),
    ]

    for ax, (col, title, order) in zip(axes, demos):
        stats = (
            df.groupby(col)["churn_value"]
            .agg(["count", "mean", "sum"])
            .reindex(order)
            .reset_index()
        )
        stats["churn_pct"] = stats["mean"] * 100

        bars = sns.barplot(
            data=stats,
            x=col,
            y="churn_pct",
            palette=["#2b5c8f", "#d95f02"],
            ax=ax,
            order=order,
        )
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel(col)
        ax.set_ylabel("Churn Rate (%)")
        ax.set_ylim(0, 48)
        ax.axhline(26.54, color="gray", linestyle="--", alpha=0.5)

        for p, row in zip(bars.patches, stats.itertuples()):
            ax.annotate(
                f"{row.churn_pct:.1f}%\n({row.sum:,}/{row.count:,})",
                (p.get_x() + p.get_width() / 2.0, p.get_height() + 1),
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    fig.suptitle(
        "Demographic Churn Vulnerability: Senior Isolation vs Family Anchoring",
        fontsize=15,
        fontweight="bold",
        y=1.03,
    )
    save_path = output_dir / "08_senior_and_dependents_churn.png"
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    return save_path


def plot_tenure_vs_total_charges(df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot scatter with trendlines for Tenure vs Total Charges."""
    fig, ax = plt.subplots(figsize=(10, 6))

    sns.scatterplot(
        data=df,
        x="tenure",
        y="TotalCharges",
        hue="Churn",
        palette=CHURN_PALETTE,
        alpha=0.4,
        s=25,
        ax=ax,
    )
    ax.set_title(
        "Customer Lifetime Value Trajectory: Tenure vs Total Charges",
        fontweight="bold",
        fontsize=14,
    )
    ax.set_xlabel("Tenure (Months)")
    ax.set_ylabel("Total Cumulative Charges ($)")

    # Annotation for tenure=0 customers
    zero_tenure = df[df["tenure"] == 0]
    ax.annotate(
        f"11 New Customers (Tenure=0, TotalCharges=$0)\nAll Retained (Churn=No)",
        xy=(0, 0),
        xytext=(8, 1200),
        arrowprops=dict(facecolor="black", shrink=0.05, width=1, headwidth=6),
        fontsize=9,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="black", lw=1),
    )

    save_path = output_dir / "09_total_charges_vs_tenure.png"
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    return save_path


def generate_all_eda_figures(output_dir: Path = FIGURES_DIR) -> list:
    """Generate and save all 9 EDA figures to output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    df_clean = load_and_clean_data(save_to_processed=True)

    print(f"Generating EDA figures from cleaned dataset (N={len(df_clean):,})...")
    saved_paths = []
    saved_paths.append(plot_churn_distribution(df_clean, output_dir))
    saved_paths.append(plot_contract_churn(df_clean, output_dir))
    saved_paths.append(plot_tenure_distribution(df_clean, output_dir))
    saved_paths.append(plot_monthly_charges_distribution(df_clean, output_dir))
    saved_paths.append(plot_payment_methods(df_clean, output_dir))
    saved_paths.append(plot_internet_tech_support(df_clean, output_dir))
    saved_paths.append(plot_correlation_heatmap(df_clean, output_dir))
    saved_paths.append(plot_demographics_churn(df_clean, output_dir))
    saved_paths.append(plot_tenure_vs_total_charges(df_clean, output_dir))

    print(f"Successfully generated {len(saved_paths)} figures in: {output_dir}")
    return saved_paths


if __name__ == "__main__":
    generate_all_eda_figures()

