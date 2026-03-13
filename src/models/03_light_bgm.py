from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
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


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURE_DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "feature_dataset.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_OUTPUT_PATH = REPORTS_DIR / "lightgbm_metrics.csv"
FEATURE_IMPORTANCE_OUTPUT_PATH = REPORTS_DIR / "lightgbm_feature_importance.csv"


def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["review_score"] = pd.to_numeric(df["review_score"], errors="coerce")
    df["satisfaction_flag"] = (df["review_score"] >= 4).astype(int)
    return df


def build_feature_sets(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    candidate_features = [
        "delivery_time",
        "delivery_delay",
        "log_order_value",
        "number_of_items",
        "dominant_payment_type",
        "category_group",
        "delivery_speed_category",
        "customer_segment",
        "payment_category",
        "customer_total_orders",
        "customer_total_spend",
        "customer_avg_order_value",
        "multi_item_flag",
        "item_density",
        "total_freight_cost",
        "purchase_month",
        "purchase_day",
        "is_weekend_purchase",
        "region",
        "order_status",
    ]
    available_features = [column for column in candidate_features if column in df.columns]
    categorical_features = [
        column
        for column in [
            "dominant_payment_type",
            "category_group",
            "delivery_speed_category",
            "customer_segment",
            "payment_category",
            "region",
            "order_status",
        ]
        if column in available_features
    ]
    numeric_features = [column for column in available_features if column not in categorical_features]

    X = df[available_features].copy()
    y = df["satisfaction_flag"].copy()
    return X, y, numeric_features, categorical_features


def build_model(numeric_features: list[str], categorical_features: list[str]) -> Pipeline:
    numeric_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LGBMClassifier(
                    n_estimators=300,
                    learning_rate=0.05,
                    max_depth=-1,
                    num_leaves=31,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=42,
                ),
            ),
        ]
    )


def save_feature_importance(feature_importance_df: pd.DataFrame) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    feature_importance_df.to_csv(FEATURE_IMPORTANCE_OUTPUT_PATH, index=False)

    top_features = feature_importance_df.head(15).sort_values("importance", ascending=True)
    plt.figure(figsize=(10, 7))
    plt.barh(top_features["feature"], top_features["importance"])
    plt.title("Top 15 LightGBM Feature Importances")
    plt.xlabel("importance")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "lightgbm_top_features.png", bbox_inches="tight")
    plt.close()


def main() -> None:
    df = load_dataset(FEATURE_DATASET_PATH)
    X, y, numeric_features, categorical_features = build_feature_sets(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = build_model(numeric_features, categorical_features)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_pred_proba),
    }
    metrics_df = pd.DataFrame([metrics])

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(METRICS_OUTPUT_PATH, index=False)

    print("Metrics")
    print(metrics_df.to_string(index=False))
    print("\nConfusion Matrix")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report")
    print(classification_report(y_test, y_pred, zero_division=0))

    feature_names = model.named_steps["preprocessor"].get_feature_names_out()
    importances = model.named_steps["classifier"].feature_importances_
    feature_importance_df = pd.DataFrame(
        {"feature": feature_names, "importance": importances}
    ).sort_values("importance", ascending=False)
    save_feature_importance(feature_importance_df)

    print(f"Saved metrics to {METRICS_OUTPUT_PATH}")
    print(f"Saved feature importance to {FEATURE_IMPORTANCE_OUTPUT_PATH}")
    print(f"Saved feature importance plot to {FIGURES_DIR / 'lightgbm_top_features.png'}")


if __name__ == "__main__":
    main()
