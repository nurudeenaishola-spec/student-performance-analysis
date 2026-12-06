"""Reusable analytics, demographic breakdown, visualisation, and ML prediction helpers."""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

SUBJECT_COLUMNS = ["math score", "reading score", "writing score"]
DEMOGRAPHIC_COLUMNS = [
    "gender",
    "race/ethnicity",
    "parental level of education",
    "lunch",
    "test preparation course",
]


def load_dataset(csv_path="StudentsPerformance.csv"):
    """Load the exam dataset and enrich it with average scores and performance tiers."""
    df = pd.read_csv(csv_path)
    return categorize_performance(df)


def categorize_performance(df):
    """Compute per-student Average Score and Performance Category columns."""
    out = df.copy()
    out["Average Score"] = out[SUBJECT_COLUMNS].mean(axis=1)

    conditions = [
        out["Average Score"] >= 80,
        (out["Average Score"] >= 70) & (out["Average Score"] < 80),
        (out["Average Score"] >= 50) & (out["Average Score"] < 70),
        out["Average Score"] < 50,
    ]
    categories = ["Excellent", "Good", "Average", "Needs Improvement"]
    out["Performance Category"] = np.select(conditions, categories, default="Unclassified")
    return out


def compute_subject_summary(df):
    """Return summary DataFrame (Average, Highest, Lowest, Std Dev) for each subject."""
    rows = []
    for label, col in [("Mathematics", "math score"), ("Reading", "reading score"), ("Writing", "writing score")]:
        vals = df[col].to_numpy()
        rows.append(
            {
                "Subject": label,
                "Average": round(float(np.mean(vals)), 2),
                "Highest": int(np.max(vals)),
                "Lowest": int(np.min(vals)),
                "Standard Deviation": round(float(np.std(vals)), 2),
            }
        )
    return pd.DataFrame(rows)


def demographic_breakdown(df):
    """Compute mean subject and overall scores grouped across all 5 demographic dimensions."""
    work = df if "Average Score" in df.columns else categorize_performance(df)
    results = {}
    for col in DEMOGRAPHIC_COLUMNS:
        grouped = (
            work.groupby(col)[SUBJECT_COLUMNS + ["Average Score"]]
            .mean()
            .round(2)
            .sort_values("Average Score", ascending=False)
        )
        results[col] = grouped
    return results


def train_math_score_model(df, random_state=42):
    """Train and compare Linear Regression and Random Forest models predicting math score."""
    feature_cols = DEMOGRAPHIC_COLUMNS + ["reading score", "writing score"]
    X = df[feature_cols]
    y = df["math score"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), DEMOGRAPHIC_COLUMNS),
            ("num", "passthrough", ["reading score", "writing score"]),
        ]
    )

    lr_pipeline = Pipeline([
        ("prep", preprocessor),
        ("model", LinearRegression()),
    ])
    rf_pipeline = Pipeline([
        ("prep", preprocessor),
        ("model", RandomForestRegressor(n_estimators=200, random_state=random_state)),
    ])

    lr_pipeline.fit(X_train, y_train)
    rf_pipeline.fit(X_train, y_train)

    lr_preds = lr_pipeline.predict(X_test)
    rf_preds = rf_pipeline.predict(X_test)

    metrics = {
        "linear_regression": {
            "r2": round(float(r2_score(y_test, lr_preds)), 4),
            "mae": round(float(mean_absolute_error(y_test, lr_preds)), 2),
        },
        "random_forest": {
            "r2": round(float(r2_score(y_test, rf_preds)), 4),
            "mae": round(float(mean_absolute_error(y_test, rf_preds)), 2),
        },
    }

    best_model = (
        lr_pipeline
        if metrics["linear_regression"]["r2"] >= metrics["random_forest"]["r2"]
        else rf_pipeline
    )
    return {
        "best_model": best_model,
        "linear_regression_model": lr_pipeline,
        "random_forest_model": rf_pipeline,
        "metrics": metrics,
    }


def generate_charts(df, output_dir="images"):
    """Generate and save all 5 analytical PNG charts to output_dir."""
    os.makedirs(output_dir, exist_ok=True)
    work = df if "Average Score" in df.columns else categorize_performance(df)

    # 1. Subject Averages Bar Chart
    subjects = ["Mathematics", "Reading", "Writing"]
    averages = [work[col].mean() for col in SUBJECT_COLUMNS]
    fig, ax = plt.subplots(figsize=(8, 5), dpi=140)
    bars = ax.bar(subjects, averages, color=["#38BDF8", "#A855F7", "#10B981"], width=0.55)
    ax.set_title("Average Scores by Subject", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("Average Score")
    ax.set_ylim(0, 85)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, val in zip(bars, averages):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.2f}", ha="center", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "subject_averages.png"))
    plt.close(fig)

    # 2. Performance Category Distribution Pie Chart
    counts = work["Performance Category"].value_counts()
    fig, ax = plt.subplots(figsize=(7, 7), dpi=140)
    colors = ["#38BDF8", "#10B981", "#A855F7", "#F59E0B"]
    ax.pie(counts, labels=counts.index, autopct="%1.1f%%", startangle=90, colors=colors[: len(counts)])
    ax.set_title("Student Performance Category Distribution", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "performance_distribution.png"))
    plt.close(fig)

    # 3. Overall Average Score Histogram
    fig, ax = plt.subplots(figsize=(8, 5), dpi=140)
    ax.hist(work["Average Score"], bins=12, color="#6366F1", edgecolor="#0F172A", alpha=0.9)
    ax.axvline(work["Average Score"].mean(), color="#F59E0B", linestyle="--", linewidth=2, label=f"Mean ({work['Average Score'].mean():.2f})")
    ax.set_title("Distribution of Students' Average Scores", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Average Score")
    ax.set_ylabel("Number of Students")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "score_histogram.png"))
    plt.close(fig)

    # 4. Demographic Impact: Test Preparation & Lunch Comparison
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), dpi=140)
    prep_means = work.groupby("test preparation course")[SUBJECT_COLUMNS].mean()
    prep_means.plot(kind="bar", ax=axes[0], color=["#38BDF8", "#A855F7", "#10B981"], rot=0)
    axes[0].set_title("Score Impact: Test Preparation Course", fontweight="bold")
    axes[0].set_ylabel("Mean Score")
    axes[0].set_ylim(0, 90)
    axes[0].legend(["Math", "Reading", "Writing"], fontsize=8)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    edu_order = work.groupby("parental level of education")["Average Score"].mean().sort_values()
    edu_order.plot(kind="barh", ax=axes[1], color="#38BDF8")
    axes[1].set_title("Mean Average Score by Parental Education", fontweight="bold")
    axes[1].set_xlabel("Mean Average Score")
    axes[1].set_xlim(0, 85)
    axes[1].grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "test_prep_impact.png"))
    plt.close(fig)

    # 5. Subject Score Correlation Heatmap
    corr = work[SUBJECT_COLUMNS].corr()
    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=140)
    im = ax.imshow(corr.values, cmap="YlGnBu", vmin=0.5, vmax=1.0)
    labels = ["Math", "Reading", "Writing"]
    ax.set_xticks(range(3), labels=labels)
    ax.set_yticks(range(3), labels=labels)
    ax.set_title("Exam Subject Correlation Matrix", fontsize=13, fontweight="bold", pad=12)
    for i in range(3):
        for j in range(3):
            val = corr.values[i, j]
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", color="white" if val > 0.78 else "black", fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "correlation_heatmap.png"))
    plt.close(fig)


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_file = os.path.join(base_dir, "StudentsPerformance.csv")
    img_dir = os.path.join(base_dir, "images")
    dataframe = load_dataset(csv_file)
    generate_charts(dataframe, img_dir)
    model_res = train_math_score_model(dataframe)
    print("Subject Summary:\n", compute_subject_summary(dataframe).to_string(index=False))
    print("\nTest Prep Breakdown:\n", demographic_breakdown(dataframe)["test preparation course"])
    print("\nModel Metrics:", model_res["metrics"])
