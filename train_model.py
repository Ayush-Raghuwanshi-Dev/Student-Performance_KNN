"""Train and save the student GPA prediction model."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "Student_performance_data.csv"
MODEL_PATH = ROOT / "student_gpa_model.pkl"
FEATURE_COLUMNS = [
    "Age",
    "Gender",
    "Ethnicity",
    "ParentalEducation",
    "StudyTimeWeekly",
    "Absences",
    "Tutoring",
    "ParentalSupport",
    "Extracurricular",
    "Sports",
    "Music",
    "Volunteering",
]
TARGET_COLUMN = "GPA"


def load_training_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load the project dataset and return the documented predictor columns."""
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH)
    required_columns = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    missing_columns = sorted(required_columns.difference(data.columns))
    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: " + ", ".join(missing_columns)
        )
    if data[FEATURE_COLUMNS + [TARGET_COLUMN]].isna().any().any():
        raise ValueError("Training data contains missing predictor or GPA values.")

    return data[FEATURE_COLUMNS], data[TARGET_COLUMN]


def train_and_save_model() -> dict[str, object]:
    """Select the neighbor count, evaluate on a held-out split, and save the model."""
    features, target = load_training_data()
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.33, random_state=42
    )

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("knn", KNeighborsRegressor()),
        ]
    )
    search = GridSearchCV(
        pipeline,
        param_grid={"knn__n_neighbors": list(range(1, 16))},
        cv=KFold(n_splits=5, shuffle=True, random_state=42),
        scoring="r2",
        n_jobs=-1,
    )
    search.fit(x_train, y_train)

    validation_predictions = search.best_estimator_.predict(x_test)
    validation_metrics = {
        "r2": float(r2_score(y_test, validation_predictions)),
        "mae": float(mean_absolute_error(y_test, validation_predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, validation_predictions))),
    }

    cv_scores = [
        {
            "neighbors": int(neighbors),
            "mean_r2": float(score),
            "std_r2": float(spread),
        }
        for neighbors, score, spread in zip(
            search.cv_results_["param_knn__n_neighbors"],
            search.cv_results_["mean_test_score"],
            search.cv_results_["std_test_score"],
        )
    ]

    final_model = search.best_estimator_
    final_model.fit(features, target)
    artifact: dict[str, object] = {
        "pipeline": final_model,
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
        "best_k": int(search.best_params_["knn__n_neighbors"]),
        "cv_scores": cv_scores,
        "validation_metrics": validation_metrics,
        "training_rows": int(len(features)),
    }

    with MODEL_PATH.open("wb") as model_file:
        pickle.dump(artifact, model_file, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"Saved trained model to {MODEL_PATH}")
    print(f"Best neighbor count: {artifact['best_k']}")
    print(
        "Held-out metrics: "
        f"R²={validation_metrics['r2']:.3f}, "
        f"MAE={validation_metrics['mae']:.3f}, "
        f"RMSE={validation_metrics['rmse']:.3f}"
    )
    return artifact


if __name__ == "__main__":
    train_and_save_model()
