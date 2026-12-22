from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data" / "raw" / "train.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "loan_approval_pipeline.joblib"
METADATA_PATH = MODEL_DIR / "loan_approval_metadata.json"
TARGET = "loan_status"
SEED = 42

NUMERIC_FEATURES = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
]
CATEGORICAL_FEATURES = [
    "person_home_ownership",
    "loan_intent",
    "loan_grade",
    "cb_person_default_on_file",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_training_data() -> pd.DataFrame:
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(f"Training data was not found at {TRAIN_PATH}.")
    data = pd.read_csv(TRAIN_PATH)
    required = set(FEATURE_COLUMNS + [TARGET])
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Training data is missing required columns: {', '.join(sorted(missing))}")
    return data


def credit_history_default_rates(data: pd.DataFrame | None = None) -> pd.Series:
    data = load_training_data() if data is None else data
    bands = pd.cut(
        data["cb_person_cred_hist_length"],
        bins=[-float("inf"), 4, 9, 14, 19, float("inf")],
        labels=["0 to 4 years", "5 to 9 years", "10 to 14 years", "15 to 19 years", "20 years or more"],
    )
    return data.assign(credit_history_band=bands).groupby(
        "credit_history_band", observed=False
    )[TARGET].mean().dropna()


def _make_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ])


def _make_models() -> dict[str, Pipeline]:
    return {
        "Logistic Regression": Pipeline([
            ("preprocessing", _make_preprocessor()),
            ("classifier", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=SEED)),
        ]),
        "Random Forest": Pipeline([
            ("preprocessing", _make_preprocessor()),
            ("classifier", RandomForestClassifier(
                n_estimators=120,
                max_depth=14,
                min_samples_leaf=4,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=SEED,
            )),
        ]),
        "Gradient Boosting": Pipeline([
            ("preprocessing", _make_preprocessor()),
            ("classifier", GradientBoostingClassifier(
                n_estimators=140,
                learning_rate=0.06,
                max_depth=2,
                subsample=0.85,
                random_state=SEED,
            )),
        ]),
    }


def _score(y_true: pd.Series, prediction, probability) -> dict[str, float]:
    return {
        "Accuracy": float(accuracy_score(y_true, prediction)),
        "Precision": float(precision_score(y_true, prediction, zero_division=0)),
        "Recall": float(recall_score(y_true, prediction, zero_division=0)),
        "F1": float(f1_score(y_true, prediction, zero_division=0)),
        "ROC AUC": float(roc_auc_score(y_true, probability)),
    }


def _train_and_save() -> tuple[object, dict]:
    data = load_training_data()
    X = data[FEATURE_COLUMNS].copy()
    y = data[TARGET].astype(int)
    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )

    scores = {}
    models = _make_models()
    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        prediction = pipeline.predict(X_valid)
        probability = pipeline.predict_proba(X_valid)[:, list(pipeline.classes_).index(1)]
        scores[name] = _score(y_valid, prediction, probability)

    selected = max(scores, key=lambda name: (scores[name]["F1"], scores[name]["ROC AUC"]))
    final_pipeline = models[selected].fit(X, y)
    metadata = {
        "selected_model": selected,
        "selection_rule": "Best single stratified holdout F1, with ROC AUC as tie breaker. Re-run the notebook for the five-run evaluation.",
        "target": TARGET,
        "positive_class": 1,
        "feature_columns": FEATURE_COLUMNS,
        "validation_metrics": {
            key: {"mean": value, "std": 0.0}
            for key, value in scores[selected].items()
        },
        "all_model_metrics": scores,
        "validation_rows": int(len(X_valid)),
        "training_rows": int(len(data)),
        "dataset_positive_rate": float(y.mean()),
        "random_seed": SEED,
        "dataset": "Kaggle Playground Series S4E10 synthetic loan default-risk data",
        "target_interpretation": "Class 1 is default-like by related source documentation and observed patterns; synthetic semantics are not independently verified.",
        "trained_by": "Streamlit first run",
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, MODEL_PATH)
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return final_pipeline, metadata


def load_or_train_model() -> tuple[object, dict]:
    if MODEL_PATH.exists() and METADATA_PATH.exists():
        try:
            pipeline = joblib.load(MODEL_PATH)
            metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
            return pipeline, metadata
        except Exception:
            pass
    return _train_and_save()


def estimate_application(application: dict, pipeline=None) -> tuple[int, float]:
    if pipeline is None:
        pipeline, _ = load_or_train_model()
    row = pd.DataFrame([{key: application[key] for key in FEATURE_COLUMNS}])
    predicted_class = int(pipeline.predict(row)[0])
    classes = list(pipeline.classes_)
    class_one_probability = float(pipeline.predict_proba(row)[0, classes.index(1)])
    return predicted_class, class_one_probability
