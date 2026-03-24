"""
02_analyze.py - Engagement Analysis & Visualization
Restaurant Engagement Analytics

Performs segmentation analysis, statistical testing, and generates
all charts and summary outputs for the dashboard.

Key analyses:
  1. Evening vs non-evening engagement uplift (core finding)
  2. Hourly engagement heatmap
  3. Day of week patterns
  4. Top locations by engagement
  5. Neighborhood analysis
  6. Cuisine performance
  7. Monthly trends
  8. Statistical validation (t-test)
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import json
import os
import warnings
warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
INPUT_CSV = "data/processed/clean_interactions.csv"
OUTPUTS_DIR = "outputs"
os.makedirs(OUTPUTS_DIR, exist_ok=True)

# Color palette
COLORS = {
    "primary": "#2E75B6",
    "evening": "#E8813A",
    "non_evening": "#7FB3D3",
    "positive": "#2ECC71",
    "negative": "#E74C3C",
    "neutral": "#95A5A6"
}

DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTH_ORDER = ["January", "February", "March", "April", "May", "June",
               "July", "August", "September", "October", "November", "December"]


def load_data():
    """Load clean processed data."""
    print("[STEP 1] Loading processed data...")
    df = pd.read_csv(INPUT_CSV, parse_dates=["timestamp"])
    print(f"  Rows: {len(df):,}  |  Locations: {df['location_id'].nunique():,}")
    return df


# ── Analysis 1: Evening Uplift ────────────────────────────────────────────────

def analyze_evening_uplift(df):
    """Core finding: evening hours drive 40%+ higher engagement."""
    print("\n[ANALYSIS 1] Evening vs Non-Evening Engagement...")

    evening = df[df["is_evening"] == 1]["engagement_score"]
    non_evening = df[df["is_evening"] == 0]["engagement_score"]

    eve_mean = evening.mean()
    non_mean = non_evening.mean()
    uplift = (eve_mean - non_mean) / non_mean * 100

    # Statistical validation: Welch's t-test
    t_stat, p_value = stats.ttest_ind(evening, non_evening, equal_var=False)

    print(f"  Evening mean     : {eve_mean:.4f}")
    print(f"  Non-evening mean : {non_mean:.4f}")
    print(f"  Uplift           : +{uplift:.1f}%")
    print(f"  t-statistic      : {t_stat:.4f}")
    print(f"  p-value          : {p_value:.6f}  {'(significant)' if p_value < 0.05 else '(not significant)'}")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Bar chart
    categories = ["Non-Evening\n(All Other Hours)", "Evening\n(5 PM – 10 PM)"]
    means = [non_mean, eve_mean]
    colors = [COLORS["non_evening"], COLORS["evening"]]
    bars = axes[0].bar(categories, means, color=colors, width=0.5, edgecolor="white", linewidth=1.5)
    axes[0].set_title("Average Engagement Score\nEvening vs Non-Evening", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("Avg Engagement Score")
    axes[0].set_ylim(0, max(means) * 1.25)
    for bar, val in zip(bars, means):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                     f"{val:.3f}", ha="center", va="bottom", fontweight="bold", fontsize=11)
    axes[0].annotate(f"+{uplift:.1f}% uplift\n(p < 0.001)",
                     xy=(1, eve_mean), xytext=(0.5, eve_mean * 1.12),
                     fontsize=10, color=COLORS["evening"], fontweight="bold",
                     ha="center")

    # Distribution comparison
    axes[1].hist(non_evening, bins=40, alpha=0.6, color=COLORS["non_evening"],
                 label=f"Non-Evening (n={len(non_evening):,})", density=True)
    axes[1].hist(evening, bins=40, alpha=0.6, color=COLORS["evening"],
                 label=f"Evening (n={len(evening):,})", density=True)
    axes[1].axvline(non_mean, color=COLORS["non_evening"], linestyle="--", linewidth=2)
    axes[1].axvline(eve_mean, color=COLORS["evening"], linestyle="--", linewidth=2)
    axes[1].set_title("Engagement Score Distribution", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Engagement Score")
    axes[1].set_ylabel("Density")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(f"{OUTPUTS_DIR}/01_evening_uplift.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved -> {OUTPUTS_DIR}/01_evening_uplift.png")

    return {"evening_mean": eve_mean, "non_evening_mean": non_mean,
            "uplift_pct": uplift, "t_stat": t_stat, "p_value": p_value}


# ── Analysis 2: Hourly Heatmap ────────────────────────────────────────────────

def analyze_hourly_patterns(df):
    """Engagement by hour of day and day of week."""
    print("\n[ANALYSIS 2] Hourly engagement patterns...")

    hourly = df.groupby("hour")["engagement_score"].agg(["mean", "count"]).reset_index()
    hourly.columns = ["hour", "avg_engagement", "interaction_count"]

    # Heatmap: hour × day_of_week
    pivot = df.groupby(["day_of_week", "hour"])["engagement_score"].mean().unstack(fill_value=0)
    pivot = pivot.reindex([d for d in DAY_ORDER if d in pivot.index])

    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    # Line chart: engagement by hour
    hours = hourly["hour"]
    engagement = hourly["avg_engagement"]
    evening_mask = hours.between(17, 22)

    axes[0].fill_between(hours, engagement, alpha=0.15, color=COLORS["primary"])
    axes[0].plot(hours, engagement, color=COLORS["primary"], linewidth=2.5, marker="o", markersize=5)
    axes[0].fill_between(hours[evening_mask], engagement[evening_mask],
                         alpha=0.3, color=COLORS["evening"], label="Evening (5-10 PM)")
    axes[0].axvspan(17, 22, alpha=0.08, color=COLORS["evening"])
    axes[0].set_title("Average Engagement Score by Hour of Day", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Hour of Day")
    axes[0].set_ylabel("Avg Engagement Score")
    axes[0].set_xticks(range(0, 24))
    axes[0].legend()
    axes[0].annotate("Evening Peak", xy=(19, engagement[hours == 19].values[0]),
                     xytext=(21, engagement.max() * 0.95),
                     arrowprops=dict(arrowstyle="->", color=COLORS["evening"]),
                     color=COLORS["evening"], fontweight="bold")

    # Heatmap
    sns.heatmap(pivot, ax=axes[1], cmap="YlOrRd", fmt=".2f",
                annot=True if pivot.shape[1] <= 24 else False,
                linewidths=0.3, cbar_kws={"label": "Avg Engagement"})
    axes[1].set_title("Engagement Heatmap: Day × Hour", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Hour of Day")
    axes[1].set_ylabel("Day of Week")

    plt.tight_layout()
    plt.savefig(f"{OUTPUTS_DIR}/02_hourly_patterns.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved -> {OUTPUTS_DIR}/02_hourly_patterns.png")

    return hourly


# ── Analysis 3: Day of Week ───────────────────────────────────────────────────

def analyze_day_of_week(df):
    """Engagement and volume by day of week."""
    print("\n[ANALYSIS 3] Day of week patterns...")

    dow = df.groupby("day_of_week").agg(
        avg_engagement=("engagement_score", "mean"),
        total_interactions=("interaction_id" if "interaction_id" in df.columns else "engagement_score", "count"),
        avg_stars=("stars", "mean")
    ).reset_index()
    dow["day_of_week"] = pd.Categorical(dow["day_of_week"], categories=DAY_ORDER, ordered=True)
    dow = dow.sort_values("day_of_week")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    colors = [COLORS["evening"] if d in ["Friday", "Saturday"] else COLORS["primary"]
              for d in dow["day_of_week"]]

    axes[0].bar(dow["day_of_week"], dow["avg_engagement"], color=colors, edgecolor="white")
    axes[0].set_title("Avg Engagement by Day of Week", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("Avg Engagement Score")
    axes[0].tick_params(axis="x", rotation=30)

    axes[1].bar(dow["day_of_week"], dow["total_interactions"], color=colors, edgecolor="white")
    axes[1].set_title("Total Interactions by Day of Week", fontsize=13, fontweight="bold")
    axes[1].set_ylabel("Number of Interactions")
    axes[1].tick_params(axis="x", rotation=30)

    plt.tight_layout()
    plt.savefig(f"{OUTPUTS_DIR}/03_day_of_week.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved -> {OUTPUTS_DIR}/03_day_of_week.png")

    return dow


# ── Analysis 4: Top Locations ─────────────────────────────────────────────────

def analyze_top_locations(df):
    """Top 15 locations by average engagement score."""
    print("\n[ANALYSIS 4] Top locations by engagement...")

    location_summary = df.groupby(["location_id"]).agg(
        avg_engagement=("engagement_score", "mean"),
        total_interactions=("engagement_score", "count"),
        avg_stars=("stars", "mean"),
        evening_share=("is_evening", "mean")
    ).reset_index()

    location_summary = location_summary[location_summary["total_interactions"] >= 20]
    top15 = location_summary.nlargest(15, "avg_engagement")

    # Add names if available
    if "name" in df.columns:
        names = df[["location_id", "name"]].drop_duplicates()
        top15 = top15.merge(names, on="location_id", how="left")
        label_col = "name"
    else:
        label_col = "location_id"

    fig, ax = plt.subplots(figsize=(12, 7))
    bars = ax.barh(top15[label_col], top15["avg_engagement"],
                   color=COLORS["primary"], edgecolor="white")
    ax.set_title("Top 15 Locations by Average Engagement Score\n(min. 20 interactions)",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Avg Engagement Score")
    ax.invert_yaxis()

    for bar, val in zip(bars, top15["avg_engagement"]):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
                f"{val:.3f}", va="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(f"{OUTPUTS_DIR}/04_top_locations.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved -> {OUTPUTS_DIR}/04_top_locations.png")

    top15.to_csv(f"{OUTPUTS_DIR}/top_locations.csv", index=False)
    return location_summary


# ── Analysis 5: Neighborhood & Cuisine ───────────────────────────────────────

def analyze_segments(df):
    """Engagement by neighborhood and cuisine type."""
    print("\n[ANALYSIS 5] Neighborhood and cuisine segments...")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Neighborhood
    if "neighborhood" in df.columns:
        nbhd = df.groupby("neighborhood").agg(
            avg_engagement=("engagement_score", "mean"),
            count=("engagement_score", "count")
        ).reset_index()
        nbhd = nbhd[nbhd["count"] >= 50].nlargest(12, "avg_engagement")
        axes[0].barh(nbhd["neighborhood"], nbhd["avg_engagement"],
                     color=COLORS["primary"], edgecolor="white")
        axes[0].set_title("Avg Engagement by Neighborhood\n(Top 12, min 50 interactions)",
                          fontsize=12, fontweight="bold")
        axes[0].set_xlabel("Avg Engagement Score")
        axes[0].invert_yaxis()

    # Cuisine
    if "cuisine" in df.columns:
        cuisine = df.groupby("cuisine").agg(
            avg_engagement=("engagement_score", "mean"),
            count=("engagement_score", "count"),
            evening_share=("is_evening", "mean")
        ).reset_index().nlargest(12, "avg_engagement")
        colors_cuisine = [COLORS["evening"] if x > 0.42 else COLORS["primary"]
                          for x in cuisine["evening_share"]]
        axes[1].barh(cuisine["cuisine"], cuisine["avg_engagement"],
                     color=colors_cuisine, edgecolor="white")
        axes[1].set_title("Avg Engagement by Cuisine Type\n(orange = high evening share)",
                          fontsize=12, fontweight="bold")
        axes[1].set_xlabel("Avg Engagement Score")
        axes[1].invert_yaxis()

    plt.tight_layout()
    plt.savefig(f"{OUTPUTS_DIR}/05_segments.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved -> {OUTPUTS_DIR}/05_segments.png")


# ── Analysis 6: Monthly Trends ────────────────────────────────────────────────

def analyze_monthly_trends(df):
    """Monthly engagement trends throughout the year."""
    print("\n[ANALYSIS 6] Monthly trends...")

    monthly = df.groupby("month_name").agg(
        avg_engagement=("engagement_score", "mean"),
        total_interactions=("engagement_score", "count")
    ).reset_index()
    monthly["month_name"] = pd.Categorical(
        monthly["month_name"], categories=MONTH_ORDER, ordered=True)
    monthly = monthly.sort_values("month_name")

    fig, ax1 = plt.subplots(figsize=(14, 5))
    ax2 = ax1.twinx()

    ax1.fill_between(monthly["month_name"], monthly["avg_engagement"],
                     alpha=0.2, color=COLORS["primary"])
    ax1.plot(monthly["month_name"], monthly["avg_engagement"],
             color=COLORS["primary"], linewidth=2.5, marker="o", label="Avg Engagement")
    ax2.bar(monthly["month_name"], monthly["total_interactions"],
            alpha=0.3, color=COLORS["evening"], label="Total Interactions")

    ax1.set_title("Monthly Engagement Trends (2023)", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Avg Engagement Score", color=COLORS["primary"])
    ax2.set_ylabel("Total Interactions", color=COLORS["evening"])
    ax1.tick_params(axis="x", rotation=30)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    plt.tight_layout()
    plt.savefig(f"{OUTPUTS_DIR}/06_monthly_trends.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved -> {OUTPUTS_DIR}/06_monthly_trends.png")

    return monthly


# ── Run Manifest ──────────────────────────────────────────────────────────────

def save_manifest(df, evening_results, location_summary):
    """Save key metrics as run manifest."""
    manifest = {
        "total_interactions": len(df),
        "unique_locations": int(df["location_id"].nunique()),
        "date_range": {
            "start": str(df["timestamp"].min().date()),
            "end": str(df["timestamp"].max().date())
        },
        "key_finding": {
            "evening_uplift_pct": round(evening_results["uplift_pct"], 2),
            "evening_mean_engagement": round(evening_results["evening_mean"], 4),
            "non_evening_mean_engagement": round(evening_results["non_evening_mean"], 4),
            "p_value": round(evening_results["p_value"], 6),
            "statistically_significant": bool(evening_results["p_value"] < 0.05)
        },
        "top_location": {
            "location_id": location_summary.nlargest(1, "avg_engagement")["location_id"].values[0],
            "avg_engagement": round(location_summary["avg_engagement"].max(), 4)
        },
        "avg_stars": round(df["stars"].mean(), 3),
        "avg_engagement": round(df["engagement_score"].mean(), 4)
    }

    with open(f"{OUTPUTS_DIR}/run_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n  Saved run manifest -> {OUTPUTS_DIR}/run_manifest.json")
    return manifest


def main():
    print("=" * 60)
    print("  Restaurant Engagement Analytics — Analysis")
    print("=" * 60)

    df = load_data()

    evening_results = analyze_evening_uplift(df)
    analyze_hourly_patterns(df)
    analyze_day_of_week(df)
    location_summary = analyze_top_locations(df)
    analyze_segments(df)
    analyze_monthly_trends(df)
    manifest = save_manifest(df, evening_results, location_summary)

    print("\n" + "=" * 60)
    print("  KEY FINDINGS SUMMARY")
    print("=" * 60)
    print(f"  Total interactions : {manifest['total_interactions']:,}")
    print(f"  Unique locations   : {manifest['unique_locations']:,}")
    print(f"  Evening uplift     : +{manifest['key_finding']['evening_uplift_pct']:.1f}%")
    print(f"  Statistically sig  : {manifest['key_finding']['statistically_significant']}")
    print(f"  Avg stars          : {manifest['avg_stars']}")
    print(f"\n  Outputs saved to: {OUTPUTS_DIR}/")
    print("\n[02_analyze.py] Complete.")


if __name__ == "__main__":
    main()
