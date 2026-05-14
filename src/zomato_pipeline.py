from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parents[1]
RAW_CANDIDATES = [ROOT / "zomato.csv", ROOT / "data" / "raw" / "zomato.csv"]
PROCESSED_DIR = ROOT / "data" / "processed"

PROJECT_1 = ROOT / "project_1_data_cleaning_visualization"
PROJECT_2 = ROOT / "project_2_predictive_modeling"
PROJECT_3 = ROOT / "project_3_exploratory_data_analysis"
PROJECT_4 = ROOT / "project_4_real_world_retail_project"

SELECTED_COLUMNS = [
    "address",
    "name",
    "online_order",
    "book_table",
    "rate",
    "votes",
    "location",
    "rest_type",
    "dish_liked",
    "cuisines",
    "approx_cost(for two people)",
    "listed_in(type)",
    "listed_in(city)",
]


def ensure_dirs() -> None:
    for path in [
        PROCESSED_DIR,
        PROJECT_1 / "figures",
        PROJECT_1 / "reports",
        PROJECT_2 / "figures",
        PROJECT_2 / "reports",
        PROJECT_2 / "models",
        PROJECT_3 / "figures",
        PROJECT_3 / "reports",
        PROJECT_4 / "figures",
        PROJECT_4 / "reports",
    ]:
        path.mkdir(parents=True, exist_ok=True)


def find_raw_csv() -> Path:
    for path in RAW_CANDIDATES:
        if path.exists():
            return path
    raise FileNotFoundError("Place zomato.csv in the repo root or data/raw/ before running.")


def parse_rating(value: object) -> float:
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    if text in {"NEW", "-"}:
        return np.nan
    match = re.search(r"(\d+(?:\.\d+)?)", text)
    return float(match.group(1)) if match else np.nan


def parse_cost(value: object) -> float:
    if pd.isna(value):
        return np.nan
    text = str(value).replace(",", "").strip()
    match = re.search(r"(\d+(?:\.\d+)?)", text)
    return float(match.group(1)) if match else np.nan


def first_item(value: object) -> str:
    if pd.isna(value) or not str(value).strip():
        return "Unknown"
    return str(value).split(",")[0].strip() or "Unknown"


def top_or_other(series: pd.Series, top_n: int) -> pd.Series:
    top_values = set(series.value_counts().head(top_n).index)
    return series.where(series.isin(top_values), "Other")


def clean_dataset(raw_path: Path) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(raw_path, usecols=SELECTED_COLUMNS, encoding="latin-1", low_memory=False)
    profile_before = {
        "raw_rows": int(len(df)),
        "raw_columns": int(df.shape[1]),
        "duplicate_rows_before": int(df.duplicated().sum()),
        "missing_values_before": df.isna().sum().astype(int).to_dict(),
    }

    df = df.rename(
        columns={
            "approx_cost(for two people)": "cost_for_two",
            "listed_in(type)": "listed_type",
            "listed_in(city)": "listed_city",
        }
    )

    df["rating"] = df["rate"].apply(parse_rating)
    df["cost_for_two"] = df["cost_for_two"].apply(parse_cost)
    df["votes"] = pd.to_numeric(df["votes"], errors="coerce").fillna(0).astype(int)

    for column in [
        "address",
        "name",
        "online_order",
        "book_table",
        "location",
        "rest_type",
        "dish_liked",
        "cuisines",
        "listed_type",
        "listed_city",
    ]:
        df[column] = df[column].fillna("Unknown").astype(str).str.strip()
        df[column] = df[column].replace({"": "Unknown", "nan": "Unknown"})

    duplicate_subset = ["name", "address", "location", "cuisines", "cost_for_two"]
    duplicates_before_cleaning = int(df.duplicated(subset=duplicate_subset).sum())
    df = df.drop_duplicates(subset=duplicate_subset).reset_index(drop=True)

    global_cost_median = df["cost_for_two"].median()
    df["cost_for_two"] = df["cost_for_two"].fillna(global_cost_median)
    df["rating_filled"] = df["rating"].fillna(df["rating"].median())

    cost_cap = df["cost_for_two"].quantile(0.99)
    votes_cap = df["votes"].quantile(0.99)
    df["cost_for_two_capped"] = df["cost_for_two"].clip(upper=cost_cap)
    df["votes_capped"] = df["votes"].clip(upper=votes_cap)

    df["primary_cuisine"] = df["cuisines"].apply(first_item)
    df["primary_rest_type"] = df["rest_type"].apply(first_item)
    df["cuisine_count"] = df["cuisines"].apply(lambda x: 0 if x == "Unknown" else len(str(x).split(",")))
    df["has_online_order"] = (df["online_order"].str.lower() == "yes").astype(int)
    df["has_table_booking"] = (df["book_table"].str.lower() == "yes").astype(int)
    df["is_highly_rated"] = (df["rating"] >= 4.0).astype(int)

    bins = [0, 300, 600, 1000, 2000, np.inf]
    labels = ["Budget", "Value", "Mid-range", "Premium", "Luxury"]
    df["price_band"] = pd.cut(df["cost_for_two"], bins=bins, labels=labels, include_lowest=True)

    final_columns = [
        "name",
        "address",
        "location",
        "primary_rest_type",
        "rest_type",
        "primary_cuisine",
        "cuisines",
        "online_order",
        "book_table",
        "rating",
        "rating_filled",
        "votes",
        "votes_capped",
        "cost_for_two",
        "cost_for_two_capped",
        "price_band",
        "listed_type",
        "listed_city",
        "cuisine_count",
        "has_online_order",
        "has_table_booking",
        "is_highly_rated",
    ]
    cleaned = df[final_columns].copy()

    profile_after = {
        **profile_before,
        "rows_after_duplicate_removal": int(len(cleaned)),
        "duplicate_rows_removed": duplicates_before_cleaning,
        "rating_missing_after_parse": int(cleaned["rating"].isna().sum()),
        "cost_missing_after_imputation": int(cleaned["cost_for_two"].isna().sum()),
        "cost_99th_percentile_cap": float(cost_cap),
        "votes_99th_percentile_cap": float(votes_cap),
    }

    cleaned.to_csv(PROCESSED_DIR / "zomato_cleaned.csv", index=False)
    cleaned.sample(min(2000, len(cleaned)), random_state=42).to_csv(
        PROCESSED_DIR / "zomato_cleaned_sample.csv", index=False
    )
    (PROCESSED_DIR / "cleaning_profile.json").write_text(
        json.dumps(profile_after, indent=2), encoding="utf-8"
    )
    return cleaned, profile_after


def save_bar(series: pd.Series, title: str, xlabel: str, ylabel: str, path: Path) -> None:
    plt.figure(figsize=(10, 6))
    sns.barplot(x=series.values, y=series.index, hue=series.index, palette="viridis", legend=False)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def project_1_cleaning_visualization(df: pd.DataFrame, profile: dict) -> None:
    fig_dir = PROJECT_1 / "figures"

    plt.figure(figsize=(9, 5))
    sns.histplot(df["rating"].dropna(), bins=20, kde=True, color="#2f7f73")
    plt.title("Distribution of Cleaned Restaurant Ratings")
    plt.xlabel("Rating")
    plt.ylabel("Restaurant Count")
    plt.tight_layout()
    plt.savefig(fig_dir / "rating_distribution.png", dpi=160)
    plt.close()

    save_bar(
        df["location"].value_counts().head(12),
        "Top Restaurant Locations After Cleaning",
        "Restaurant Count",
        "Location",
        fig_dir / "top_locations.png",
    )

    plt.figure(figsize=(10, 6))
    top_types = df["primary_rest_type"].value_counts().head(8).index
    sns.boxplot(
        data=df[df["primary_rest_type"].isin(top_types)],
        x="cost_for_two_capped",
        y="primary_rest_type",
        hue="primary_rest_type",
        palette="mako",
        legend=False,
    )
    plt.title("Cost for Two by Restaurant Type")
    plt.xlabel("Cost for Two, Capped at 99th Percentile")
    plt.ylabel("Restaurant Type")
    plt.tight_layout()
    plt.savefig(fig_dir / "cost_by_restaurant_type.png", dpi=160)
    plt.close()

    service_counts = pd.DataFrame(
        {
            "Service": ["Online Order", "Table Booking"],
            "Available Share": [df["has_online_order"].mean(), df["has_table_booking"].mean()],
        }
    )
    plt.figure(figsize=(7, 5))
    sns.barplot(data=service_counts, x="Service", y="Available Share", hue="Service", palette="crest", legend=False)
    plt.ylim(0, 1)
    plt.title("Service Availability Share")
    plt.ylabel("Share of Restaurants")
    plt.xlabel("")
    plt.tight_layout()
    plt.savefig(fig_dir / "service_availability.png", dpi=160)
    plt.close()

    missing_before = pd.Series(profile["missing_values_before"]).sort_values(ascending=False)
    plt.figure(figsize=(10, 6))
    sns.barplot(x=missing_before.values, y=missing_before.index, hue=missing_before.index, palette="flare", legend=False)
    plt.title("Missing Values in Raw Dataset")
    plt.xlabel("Missing Values")
    plt.ylabel("Column")
    plt.tight_layout()
    plt.savefig(fig_dir / "raw_missing_values.png", dpi=160)
    plt.close()

    report = f"""# Data Cleaning & Visualization Report

## Cleaning Summary

- Raw rows loaded: {profile['raw_rows']:,}
- Rows after duplicate removal: {profile['rows_after_duplicate_removal']:,}
- Duplicate restaurant rows removed: {profile['duplicate_rows_removed']:,}
- Rating values unavailable after parsing: {profile['rating_missing_after_parse']:,}
- Cost values missing after imputation: {profile['cost_missing_after_imputation']:,}
- Cost outlier cap, 99th percentile: {profile['cost_99th_percentile_cap']:.0f}
- Votes outlier cap, 99th percentile: {profile['votes_99th_percentile_cap']:.0f}

## Visual Files

- `figures/rating_distribution.png`
- `figures/top_locations.png`
- `figures/cost_by_restaurant_type.png`
- `figures/service_availability.png`
- `figures/raw_missing_values.png`

## Story

The cleaned dataset keeps restaurant-level business variables while removing noisy
duplicates and converting text-heavy fields into model-ready numeric and categorical
features. Rating and cost were the most important fields to standardize because they
drive the visualization and machine learning projects.
"""
    (PROJECT_1 / "reports" / "cleaning_visualization_report.md").write_text(report, encoding="utf-8")


def project_2_predictive_modeling(df: pd.DataFrame) -> None:
    model_df = df.dropna(subset=["rating"]).copy()
    model_df = model_df[model_df["votes"] > 0].copy()

    model_df["location_model"] = top_or_other(model_df["location"], 25)
    model_df["rest_type_model"] = top_or_other(model_df["primary_rest_type"], 20)
    model_df["cuisine_model"] = top_or_other(model_df["primary_cuisine"], 25)

    features = [
        "cost_for_two_capped",
        "votes_capped",
        "cuisine_count",
        "has_online_order",
        "has_table_booking",
        "location_model",
        "rest_type_model",
        "cuisine_model",
        "listed_type",
        "price_band",
    ]
    target = "is_highly_rated"
    X = model_df[features]
    y = model_df[target]

    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

    numeric_features = [
        "cost_for_two_capped",
        "votes_capped",
        "cuisine_count",
        "has_online_order",
        "has_table_booking",
    ]
    categorical_features = ["location_model", "rest_type_model", "cuisine_model", "listed_type", "price_band"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), numeric_features),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", encoder)]), categorical_features),
        ]
    )

    model = RandomForestClassifier(
        n_estimators=180,
        max_depth=12,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    pipeline = Pipeline([("preprocess", preprocessor), ("model", model)])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "rows_used": int(len(model_df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "positive_rate": float(y.mean()),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions)),
        "recall": float(recall_score(y_test, predictions)),
        "f1": float(f1_score(y_test, predictions)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
    }

    fig_dir = PROJECT_2 / "figures"
    ConfusionMatrixDisplay.from_predictions(y_test, predictions, display_labels=["< 4.0", ">= 4.0"], cmap="Blues")
    plt.title("Confusion Matrix: Highly Rated Prediction")
    plt.tight_layout()
    plt.savefig(fig_dir / "confusion_matrix.png", dpi=160)
    plt.close()

    RocCurveDisplay.from_predictions(y_test, probabilities)
    plt.title("ROC Curve: Highly Rated Prediction")
    plt.tight_layout()
    plt.savefig(fig_dir / "roc_curve.png", dpi=160)
    plt.close()

    feature_names = pipeline.named_steps["preprocess"].get_feature_names_out()
    importances = pipeline.named_steps["model"].feature_importances_
    importance_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(15)
    )
    plt.figure(figsize=(10, 6))
    sns.barplot(data=importance_df, x="importance", y="feature", hue="feature", palette="viridis", legend=False)
    plt.title("Top Feature Importances")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(fig_dir / "feature_importance.png", dpi=160)
    plt.close()

    joblib.dump(pipeline, PROJECT_2 / "models" / "high_rating_random_forest.joblib")
    (PROJECT_2 / "reports" / "model_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    report = f"""# Predictive Modeling Report

## Goal

Predict whether a restaurant is highly rated, defined as rating >= 4.0.

## Algorithm

Random Forest Classifier with numeric features, service flags, and one-hot encoded
categorical restaurant attributes.

## Evaluation

- Rows used: {metrics['rows_used']:,}
- Test rows: {metrics['test_rows']:,}
- Accuracy: {metrics['accuracy']:.3f}
- Precision: {metrics['precision']:.3f}
- Recall: {metrics['recall']:.3f}
- F1 score: {metrics['f1']:.3f}
- ROC AUC: {metrics['roc_auc']:.3f}

## Classification Report

```text
{classification_report(y_test, predictions, target_names=['Rating below 4.0', 'Rating 4.0 or higher'])}
```

## Visual Files

- `figures/confusion_matrix.png`
- `figures/roc_curve.png`
- `figures/feature_importance.png`
"""
    (PROJECT_2 / "reports" / "predictive_modeling_report.md").write_text(report, encoding="utf-8")


def project_3_eda(df: pd.DataFrame) -> None:
    fig_dir = PROJECT_3 / "figures"
    rating_df = df.dropna(subset=["rating"]).copy()

    corr_cols = ["rating", "cost_for_two_capped", "votes_capped", "cuisine_count", "has_online_order", "has_table_booking"]
    corr = rating_df[corr_cols].corr()
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, annot=True, cmap="vlag", center=0, fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(fig_dir / "correlation_heatmap.png", dpi=160)
    plt.close()

    plt.figure(figsize=(9, 6))
    sns.scatterplot(
        data=rating_df.sample(min(5000, len(rating_df)), random_state=42),
        x="cost_for_two_capped",
        y="rating",
        size="votes_capped",
        hue="has_table_booking",
        alpha=0.35,
        palette="Set2",
    )
    plt.title("Rating vs Cost for Two")
    plt.xlabel("Cost for Two, Capped")
    plt.ylabel("Rating")
    plt.tight_layout()
    plt.savefig(fig_dir / "rating_vs_cost.png", dpi=160)
    plt.close()

    cuisine_summary = (
        rating_df.groupby("primary_cuisine")
        .agg(restaurants=("name", "count"), avg_rating=("rating", "mean"))
        .query("restaurants >= 50")
        .sort_values("avg_rating", ascending=False)
        .head(12)
    )
    plt.figure(figsize=(10, 6))
    sns.barplot(data=cuisine_summary.reset_index(), x="avg_rating", y="primary_cuisine", hue="primary_cuisine", palette="crest", legend=False)
    plt.title("Highest Rated Common Primary Cuisines")
    plt.xlabel("Average Rating")
    plt.ylabel("Primary Cuisine")
    plt.xlim(3.0, 4.5)
    plt.tight_layout()
    plt.savefig(fig_dir / "top_cuisines_by_rating.png", dpi=160)
    plt.close()

    service_rating = rating_df.groupby(["online_order", "book_table"])["rating"].mean().reset_index()
    plt.figure(figsize=(8, 5))
    sns.barplot(data=service_rating, x="online_order", y="rating", hue="book_table", palette="mako")
    plt.title("Average Rating by Service Combination")
    plt.xlabel("Online Order")
    plt.ylabel("Average Rating")
    plt.ylim(3.0, 4.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "rating_by_service_combination.png", dpi=160)
    plt.close()

    top_locations = (
        rating_df.groupby("location")
        .agg(restaurants=("name", "count"), avg_rating=("rating", "mean"), avg_cost=("cost_for_two", "mean"))
        .sort_values("restaurants", ascending=False)
        .head(15)
    )
    top_locations.to_csv(PROJECT_3 / "reports" / "top_location_summary.csv")
    cuisine_summary.to_csv(PROJECT_3 / "reports" / "top_cuisine_summary.csv")

    report = f"""# Exploratory Data Analysis Report

## Dataset Overview

- Cleaned restaurant rows: {len(df):,}
- Rows with usable ratings: {len(rating_df):,}
- Average rating: {rating_df['rating'].mean():.2f}
- Median cost for two: {rating_df['cost_for_two'].median():.0f}
- Online ordering availability: {df['has_online_order'].mean():.1%}
- Table booking availability: {df['has_table_booking'].mean():.1%}

## Key Patterns

- Ratings are concentrated around the mid-to-high 3 range, with fewer restaurants
  crossing the 4.0 highly-rated threshold.
- Votes are more strongly associated with higher ratings than price alone, which
  suggests popularity and customer engagement matter.
- Table booking is less common than online ordering but is associated with a more
  premium restaurant segment.
- The most competitive areas have many restaurants, so opportunity depends on both
  demand and differentiation.

## Visual Files

- `figures/correlation_heatmap.png`
- `figures/rating_vs_cost.png`
- `figures/top_cuisines_by_rating.png`
- `figures/rating_by_service_combination.png`
"""
    (PROJECT_3 / "reports" / "eda_report.md").write_text(report, encoding="utf-8")


def project_4_retail_project(df: pd.DataFrame) -> None:
    fig_dir = PROJECT_4 / "figures"
    rating_df = df.dropna(subset=["rating"]).copy()

    location_market = (
        rating_df.groupby("location")
        .agg(
            restaurants=("name", "count"),
            avg_rating=("rating", "mean"),
            avg_cost=("cost_for_two", "mean"),
            online_share=("has_online_order", "mean"),
            booking_share=("has_table_booking", "mean"),
            avg_votes=("votes", "mean"),
        )
        .query("restaurants >= 50")
    )
    location_market["opportunity_score"] = (
        location_market["avg_rating"].rank(pct=True) * 0.35
        + location_market["avg_votes"].rank(pct=True) * 0.25
        + location_market["online_share"].rank(pct=True) * 0.15
        + (1 - location_market["restaurants"].rank(pct=True)) * 0.15
        + location_market["booking_share"].rank(pct=True) * 0.10
    )
    location_market = location_market.sort_values("opportunity_score", ascending=False)
    location_market.to_csv(PROJECT_4 / "reports" / "location_opportunity_ranking.csv")

    top_opportunities = location_market.head(12).reset_index()
    plt.figure(figsize=(10, 6))
    sns.barplot(
        data=top_opportunities,
        x="opportunity_score",
        y="location",
        hue="location",
        palette="crest",
        legend=False,
    )
    plt.title("Top Location Opportunity Scores")
    plt.xlabel("Opportunity Score")
    plt.ylabel("Location")
    plt.tight_layout()
    plt.savefig(fig_dir / "location_opportunity_scores.png", dpi=160)
    plt.close()

    price_summary = (
        rating_df.groupby("price_band", observed=False)
        .agg(restaurants=("name", "count"), avg_rating=("rating", "mean"), avg_votes=("votes", "mean"))
        .reset_index()
    )
    plt.figure(figsize=(8, 5))
    sns.barplot(data=price_summary, x="price_band", y="avg_rating", hue="price_band", palette="mako", legend=False)
    plt.title("Average Rating by Price Band")
    plt.xlabel("Price Band")
    plt.ylabel("Average Rating")
    plt.ylim(3.0, 4.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "rating_by_price_band.png", dpi=160)
    plt.close()

    cuisine_market = (
        rating_df.groupby("primary_cuisine")
        .agg(restaurants=("name", "count"), avg_rating=("rating", "mean"), avg_votes=("votes", "mean"))
        .query("restaurants >= 75")
        .reset_index()
    )
    plt.figure(figsize=(9, 6))
    sns.scatterplot(
        data=cuisine_market,
        x="restaurants",
        y="avg_rating",
        size="avg_votes",
        hue="primary_cuisine",
        legend=False,
        alpha=0.75,
    )
    plt.title("Cuisine Market Positioning")
    plt.xlabel("Restaurant Count")
    plt.ylabel("Average Rating")
    plt.tight_layout()
    plt.savefig(fig_dir / "cuisine_market_positioning.png", dpi=160)
    plt.close()

    top_location = location_market.head(1).index[0]
    top_price_band = price_summary.sort_values("avg_rating", ascending=False).iloc[0]["price_band"]
    top_cuisine = cuisine_market.sort_values("avg_rating", ascending=False).iloc[0]["primary_cuisine"]

    report = f"""# Real-world Retail Project Report

## Business Question

Where and what kind of restaurant could perform well in Bangalore?

## Method

The opportunity score combines rating quality, vote demand, online-order adoption,
table-booking availability, and lower saturation. Locations needed at least 50 rated
restaurants to avoid unstable rankings.

## Main Recommendation

- Recommended location to investigate first: **{top_location}**
- Strong-performing price band: **{top_price_band}**
- Strong common cuisine signal: **{top_cuisine}**

## Business Insights

- Areas with both strong ratings and strong vote volume show demand, but the final
  choice should also consider rent, foot traffic, and delivery radius.
- Online ordering is important for scale because it is common across the dataset.
- Table booking is a premium signal, useful for dine-in concepts and higher-cost
  restaurant types.
- Cuisine strategy should balance demand size with rating quality; the best market
  is not always the largest category.

## Visual Files

- `figures/location_opportunity_scores.png`
- `figures/rating_by_price_band.png`
- `figures/cuisine_market_positioning.png`

## Data Output

- `reports/location_opportunity_ranking.csv`
"""
    (PROJECT_4 / "reports" / "retail_business_report.md").write_text(report, encoding="utf-8")


def main() -> None:
    sns.set_theme(style="whitegrid")
    ensure_dirs()
    raw_path = find_raw_csv()
    cleaned, profile = clean_dataset(raw_path)
    project_1_cleaning_visualization(cleaned, profile)
    project_2_predictive_modeling(cleaned)
    project_3_eda(cleaned)
    project_4_retail_project(cleaned)
    print("Generated all four Zomato data science projects.")
    print(f"Cleaned rows: {len(cleaned):,}")


if __name__ == "__main__":
    main()
