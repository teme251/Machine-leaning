"""Reproducible, fictional assessment modeling demonstration."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingRegressor, IsolationForest, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ("baseline_score", "practice_hours", "completion_rate", "review_sessions")
LIMITATIONS = (
    "Generated fictional samples only; results do not establish real-world validity. "
    "Clusters and anomaly flags are exploratory and must not be used for individual educational decisions."
)


def synthetic_assessments(rows: int = 600, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Generate anonymous fictional observations and a noisy synthetic outcome."""
    if not 100 <= rows <= 10_000:
        raise ValueError("rows must be between 100 and 10000")
    rng = np.random.default_rng(seed)
    baseline = rng.uniform(35, 85, rows)
    practice = rng.uniform(0, 12, rows)
    completion = rng.uniform(0.25, 1, rows)
    reviews = rng.integers(0, 9, rows)
    features = np.column_stack((baseline, practice, completion, reviews))
    score = (
        0.64 * baseline + 1.8 * np.sqrt(practice) + 18 * completion
        + 1.1 * reviews + 7 * completion * (practice > 6)
        + rng.normal(0, 4, rows)
    )
    return features, np.clip(score, 0, 100)


def run_experiment(rows: int = 600, seed: int = 42) -> dict:
    x, y = synthetic_assessments(rows, seed)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=seed
    )
    # Model selection uses training folds only. Test data stays held out until selection.
    candidates = {
        "linear_regression": make_pipeline(StandardScaler(), LinearRegression()),
        "random_forest": RandomForestRegressor(n_estimators=100, min_samples_leaf=4, random_state=seed, n_jobs=1),
        "gradient_boosting": GradientBoostingRegressor(random_state=seed, max_depth=2),
    }
    folds = KFold(n_splits=5, shuffle=True, random_state=seed)
    cv_rmse = {
        name: float(-cross_val_score(model, x_train, y_train,
            scoring="neg_root_mean_squared_error", cv=folds).mean())
        for name, model in candidates.items()
    }
    selected = min(cv_rmse, key=cv_rmse.get)
    model = candidates[selected].fit(x_train, y_train)
    predictions = model.predict(x_test)

    # Fit feature scaling and exploratory detectors on training data only.
    scaler = StandardScaler().fit(x_train)
    train_scaled, test_scaled = scaler.transform(x_train), scaler.transform(x_test)
    clusters = KMeans(n_clusters=3, n_init=10, random_state=seed).fit(train_scaled)
    labels = clusters.predict(test_scaled)
    isolation = IsolationForest(n_estimators=100, contamination=0.05, random_state=seed).fit(train_scaled)
    anomaly_flags = isolation.predict(test_scaled)
    unique = np.unique(labels)
    silhouette = (float(silhouette_score(test_scaled, labels))
                  if 1 < len(unique) < len(labels) else None)

    return {
        "data": {"kind": "synthetic", "rows": rows, "seed": seed, "features": list(FEATURES)},
        "split": {"train": len(x_train), "held_out": len(x_test), "cv_folds": 5},
        "regression": {
            "cv_mean_rmse_by_model": cv_rmse, "selected_model": selected,
            "held_out": {"rmse": float(root_mean_squared_error(y_test, predictions)),
                         "mae": float(mean_absolute_error(y_test, predictions)),
                         "r2": float(r2_score(y_test, predictions))}
        },
        "exploration": {
            "cluster_counts": {str(i): int((labels == i).sum()) for i in range(3)},
            "held_out_silhouette": silhouette,
            "anomaly_count": int((anomaly_flags == -1).sum()),
            "anomaly_fraction": float((anomaly_flags == -1).mean()),
        },
        "limitations": LIMITATIONS,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, help="Optional output JSON file")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be an unsigned 32-bit integer")
    try:
        report = run_experiment(args.rows, args.seed)
    except ValueError as exc:
        parser.error(str(exc))
    rendered = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
