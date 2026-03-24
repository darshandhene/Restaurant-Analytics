"""
01_ingest.py - Data Ingestion & Cleaning
Restaurant Engagement Analytics

Loads raw interaction data, handles nulls, engineers features,
computes engagement scores, and exports clean data for analysis.

Works with:
  - Synthetic data from 00_generate_data.py
  - Real Yelp Open Dataset (set DATA_PATH to your yelp_academic_dataset_review.json)
"""

import pandas as pd
import numpy as np
import os
import json

# ── Config ────────────────────────────────────────────────────────────────────
DATA_PATH = "data/raw/restaurant_interactions.csv"
LOCATIONS_PATH = "data/raw/restaurant_locations.csv"
OUTPUT_PATH = "data/processed/clean_interactions.parquet"
OUTPUT_CSV = "data/processed/clean_interactions.csv"

# Evening hours definition: 5 PM to 10 PM
EVENING_START = 17
EVENING_END = 22


def load_data():
    """Load raw interaction CSV."""
    print("[STEP 1] Loading raw data...")
    df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
    raw_count = len(df)
    print(f"  Raw rows    : {raw_count:,}")
    print(f"  Columns     : {list(df.columns)}")
    return df, raw_count


def clean_data(df):
    """Handle nulls, outliers, duplicates."""
    print("\n[STEP 2] Cleaning data...")

    # Drop rows missing critical fields
    df = df.dropna(subset=["location_id", "timestamp", "stars"])

    # Remove duplicate interaction IDs
    if "interaction_id" in df.columns:
        df = df.drop_duplicates(subset=["interaction_id"])

    # Validate star ratings
    df = df[df["stars"].between(1, 5)]

    # Validate review length
    df["review_length"] = df["review_length"].fillna(0).clip(lower=0)

    # Fill vote columns with 0
    for col in ["useful_votes", "funny_votes", "cool_votes"]:
        if col in df.columns:
            df[col] = df[col].fillna(0).clip(lower=0)

    clean_count = len(df)
    print(f"  Clean rows  : {clean_count:,}")
    return df


def engineer_features(df):
    """
    Extract time features and compute engagement score.

    Engagement score = composite of:
      - stars (normalized 0-1) × 0.40
      - review_length (normalized) × 0.25
      - useful_votes (normalized) × 0.20
      - cool_votes (normalized) × 0.15
    """
    print("\n[STEP 3] Engineering features...")

    # Time features
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.day_name()
    df["day_of_week_num"] = df["timestamp"].dt.dayofweek
    df["month"] = df["timestamp"].dt.month
    df["month_name"] = df["timestamp"].dt.month_name()
    df["week"] = df["timestamp"].dt.isocalendar().week.astype(int)
    df["is_weekend"] = df["day_of_week_num"].isin([5, 6]).astype(int)

    # Time of day buckets
    df["time_of_day"] = pd.cut(
        df["hour"],
        bins=[0, 11, 14, 17, 22, 24],
        labels=["Morning", "Lunch", "Afternoon", "Evening", "Late Night"],
        right=False
    )

    # Evening flag — the core analytical signal
    df["is_evening"] = df["hour"].between(EVENING_START, EVENING_END).astype(int)

    # Normalize engagement signals to [0, 1]
    df["stars_norm"] = (df["stars"] - 1) / 4.0

    max_review = df["review_length"].quantile(0.99)
    df["review_length_norm"] = (df["review_length"] / max_review).clip(0, 1)

    max_useful = max(df["useful_votes"].quantile(0.99), 1)
    df["useful_norm"] = (df["useful_votes"] / max_useful).clip(0, 1)

    max_cool = max(df["cool_votes"].quantile(0.99), 1)
    df["cool_norm"] = (df["cool_votes"] / max_cool).clip(0, 1)

    # Composite engagement score
    df["engagement_score"] = (
        df["stars_norm"] * 0.40 +
        df["review_length_norm"] * 0.25 +
        df["useful_norm"] * 0.20 +
        df["cool_norm"] * 0.15
    ).round(4)

    print(f"  Engagement score range: {df['engagement_score'].min():.3f} - {df['engagement_score'].max():.3f}")
    print(f"  Evening interactions  : {df['is_evening'].sum():,} ({df['is_evening'].mean()*100:.1f}%)")
    print(f"  Weekend interactions  : {df['is_weekend'].sum():,} ({df['is_weekend'].mean()*100:.1f}%)")

    return df


def audit(df):
    """Print data quality summary."""
    print("\n[AUDIT] Data quality:")
    print(f"  Total rows         : {len(df):,}")
    print(f"  Unique locations   : {df['location_id'].nunique():,}")
    print(f"  Date range         : {df['timestamp'].min().date()} to {df['timestamp'].max().date()}")
    print(f"  Avg stars          : {df['stars'].mean():.2f}")
    print(f"  Avg engagement     : {df['engagement_score'].mean():.3f}")
    print(f"  Null engagement    : {df['engagement_score'].isna().sum()}")

    # Evening uplift preview
    eve = df[df["is_evening"] == 1]["engagement_score"].mean()
    non = df[df["is_evening"] == 0]["engagement_score"].mean()
    uplift = (eve - non) / non * 100
    print(f"\n  Evening avg engagement    : {eve:.3f}")
    print(f"  Non-evening avg engagement: {non:.3f}")
    print(f"  Evening uplift            : +{uplift:.1f}%  <-- key finding")


def export(df):
    """Export cleaned data to both Parquet and CSV."""
    print("\n[STEP 4] Exporting clean data...")
    os.makedirs("data/processed", exist_ok=True)

    # Export CSV (for Tableau)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"  CSV     -> {OUTPUT_CSV} ({len(df):,} rows)")

    # Export Parquet (for analysis script)
    try:
        df.to_parquet(OUTPUT_PATH, index=False)
        print(f"  Parquet -> {OUTPUT_PATH}")
    except ImportError:
        print("  Parquet skipped (pyarrow not installed) — CSV will be used")


def main():
    print("=" * 60)
    print("  Restaurant Engagement Analytics — Ingestion")
    print("=" * 60)

    df, raw_count = load_data()
    df = clean_data(df)
    df = engineer_features(df)
    audit(df)
    export(df)

    print(f"\n[01_ingest.py] Complete. Run 02_analyze.py next.")


if __name__ == "__main__":
    main()
