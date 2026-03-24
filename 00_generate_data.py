"""
00_generate_data.py - Synthetic Restaurant Dataset Generator
Restaurant Engagement Analytics

Generates a realistic restaurant interaction dataset modeled after
the Yelp Open Dataset structure. Run this if you don't have the
real Yelp dataset. Otherwise, skip to 01_ingest.py and point
DATA_PATH to your real Yelp reviews CSV.

Real Yelp dataset: https://www.yelp.com/dataset (free, requires registration)
"""

import pandas as pd
import numpy as np
import os

np.random.seed(42)

N_LOCATIONS = 312
N_INTERACTIONS = 25_847
OUTPUT_PATH = "data/raw/restaurant_interactions.csv"

CHICAGO_NEIGHBORHOODS = [
    "River North", "Wicker Park", "Lincoln Park", "Logan Square",
    "West Loop", "Pilsen", "Hyde Park", "Andersonville", "Lakeview",
    "Bucktown", "Ukrainian Village", "South Loop", "Streeterville",
    "Old Town", "Bridgeport", "Chinatown", "Little Italy", "Bronzeville",
    "Humboldt Park", "Rogers Park"
]

CUISINE_TYPES = [
    "American", "Italian", "Mexican", "Chinese", "Japanese", "Thai",
    "Indian", "Mediterranean", "Korean", "Vietnamese", "Greek",
    "French", "Ethiopian", "Middle Eastern", "Peruvian"
]

INTERACTION_TYPES = ["review", "checkin", "photo_upload", "tip"]


def generate_locations():
    """Generate 312 restaurant locations across Chicago."""
    locations = []
    for i in range(N_LOCATIONS):
        neighborhood = np.random.choice(CHICAGO_NEIGHBORHOODS)
        cuisine = np.random.choice(CUISINE_TYPES)
        # Base popularity varies by neighborhood and cuisine
        base_popularity = np.random.beta(3, 4) * 5  # 0-5 scale
        locations.append({
            "location_id": f"LOC_{i+1:04d}",
            "name": f"{cuisine} Kitchen {i+1}",
            "neighborhood": neighborhood,
            "cuisine": cuisine,
            "base_popularity": round(base_popularity, 2),
            "latitude": round(41.85 + np.random.uniform(-0.15, 0.20), 6),
            "longitude": round(-87.65 + np.random.uniform(-0.15, 0.15), 6),
            "seating_capacity": np.random.choice([20, 30, 40, 50, 75, 100, 150]),
            "price_range": np.random.choice([1, 2, 3, 4], p=[0.2, 0.4, 0.3, 0.1])
        })
    return pd.DataFrame(locations)


def generate_interactions(locations_df):
    """
    Generate 25,847 customer interactions with realistic temporal patterns.

    Key embedded signal: evening hours (5-10 PM) have 40% higher engagement
    than other time periods — this is the core finding the analysis should surface.
    """
    interactions = []

    # Timestamp range: Jan 2023 - Dec 2023
    start_date = pd.Timestamp("2023-01-01")
    end_date = pd.Timestamp("2023-12-31")
    date_range_days = (end_date - start_date).days

    for i in range(N_INTERACTIONS):
        location = locations_df.sample(1).iloc[0]

        # Generate timestamp with realistic hour distribution
        # Evening (17-22) gets more traffic
        rand = np.random.random()
        if rand < 0.42:        # 42% of interactions in evening
            hour = np.random.randint(17, 23)
        elif rand < 0.65:      # 23% lunch
            hour = np.random.randint(11, 15)
        elif rand < 0.80:      # 15% late night
            hour = np.random.randint(21, 24)
        elif rand < 0.90:      # 10% morning
            hour = np.random.randint(8, 11)
        else:                  # 10% afternoon
            hour = np.random.randint(15, 17)

        day_offset = np.random.randint(0, date_range_days)
        base_date = start_date + pd.Timedelta(days=day_offset)
        timestamp = base_date.replace(
            hour=hour,
            minute=np.random.randint(0, 60),
            second=np.random.randint(0, 60)
        )

        # Engagement signals
        interaction_type = np.random.choice(
            INTERACTION_TYPES, p=[0.55, 0.25, 0.12, 0.08]
        )

        # Star rating — slightly higher in evenings (embedded signal)
        is_evening = 17 <= hour <= 22
        base_stars = location["base_popularity"]
        if is_evening:
            stars = np.clip(np.random.normal(base_stars + 0.4, 0.8), 1, 5)
        else:
            stars = np.clip(np.random.normal(base_stars, 0.9), 1, 5)
        stars = round(stars * 2) / 2  # Round to nearest 0.5

        # Review length (words) — proxy for engagement depth
        if interaction_type == "review":
            if is_evening:
                review_length = max(10, int(np.random.normal(145, 60)))
            else:
                review_length = max(10, int(np.random.normal(105, 55)))
        else:
            review_length = 0

        # Useful/funny/cool votes
        useful_votes = max(0, int(np.random.exponential(1.8)))
        funny_votes = max(0, int(np.random.exponential(0.6)))
        cool_votes = max(0, int(np.random.exponential(0.9)))

        # Wait time (minutes) — higher in evenings
        if is_evening:
            wait_time = max(0, int(np.random.normal(22, 8)))
        else:
            wait_time = max(0, int(np.random.normal(12, 6)))

        interactions.append({
            "interaction_id": f"INT_{i+1:06d}",
            "location_id": location["location_id"],
            "neighborhood": location["neighborhood"],
            "cuisine": location["cuisine"],
            "price_range": location["price_range"],
            "timestamp": timestamp,
            "interaction_type": interaction_type,
            "stars": stars,
            "review_length": review_length,
            "useful_votes": useful_votes,
            "funny_votes": funny_votes,
            "cool_votes": cool_votes,
            "wait_time_minutes": wait_time,
        })

    df = pd.DataFrame(interactions)
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def main():
    print("=" * 60)
    print("  Restaurant Analytics — Synthetic Data Generator")
    print("=" * 60)

    print("\n[STEP 1] Generating restaurant locations...")
    locations_df = generate_locations()
    locations_df.to_csv("data/raw/restaurant_locations.csv", index=False)
    print(f"  Generated {len(locations_df):,} locations -> data/raw/restaurant_locations.csv")

    print("\n[STEP 2] Generating customer interactions...")
    interactions_df = generate_interactions(locations_df)
    interactions_df.to_csv(OUTPUT_PATH, index=False)
    print(f"  Generated {len(interactions_df):,} interactions -> {OUTPUT_PATH}")

    print("\n[AUDIT] Dataset summary:")
    print(f"  Date range   : {interactions_df['timestamp'].min().date()} to {interactions_df['timestamp'].max().date()}")
    print(f"  Locations    : {interactions_df['location_id'].nunique():,}")
    print(f"  Interactions : {len(interactions_df):,}")
    print(f"  Avg stars    : {interactions_df['stars'].mean():.2f}")
    evening_mask = interactions_df['timestamp'].dt.hour.between(17, 22)
    print(f"  Evening %    : {evening_mask.mean()*100:.1f}%")
    print(f"\n[00_generate_data.py] Complete. Run 01_ingest.py next.")


if __name__ == "__main__":
    os.makedirs("data/raw", exist_ok=True)
    main()
