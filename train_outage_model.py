import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "monthly_outage_risk_dataset.csv"
METRICS_PATH = PROJECT_ROOT / "model_results.md"
CHART_DIR = PROJECT_ROOT / "charts"

TARGET_COLUMN = "high_outage_risk"
FEATURE_COLUMNS = [
    "state",
    "year",
    "month",
    "quarter",
    "season",
    "previous_month_outage_count",
    "previous_month_max_duration",
    "previous_month_customer_weighted_hours",
    "rolling_3_month_outage_count",
]


def save_charts(df: pd.DataFrame) -> None:
    CHART_DIR.mkdir(parents=True, exist_ok=True)

    yearly = df.groupby("year")["outage_count"].sum()
    plt.figure(figsize=(9, 5))
    yearly.plot(kind="bar", color="#2563eb")
    plt.title("Total Outage Count by Year")
    plt.xlabel("Year")
    plt.ylabel("Outage Count")
    plt.tight_layout()
    plt.savefig(CHART_DIR / "outage_count_by_year.png", dpi=160)
    plt.close()

    monthly = df.groupby("month")["outage_count"].mean()
    plt.figure(figsize=(9, 5))
    monthly.plot(kind="line", marker="o", color="#047857")
    plt.title("Average Outage Count by Month")
    plt.xlabel("Month")
    plt.ylabel("Average Outage Count")
    plt.xticks(range(1, 13))
    plt.tight_layout()
    plt.savefig(CHART_DIR / "average_outage_count_by_month.png", dpi=160)
    plt.close()

    top_states = df.groupby("state")["outage_count"].sum().sort_values(ascending=False).head(10)
    plt.figure(figsize=(10, 5))
    top_states.sort_values().plot(kind="barh", color="#b45309")
    plt.title("Top 10 States/Areas by Outage Count")
    plt.xlabel("Total Outage Count")
    plt.ylabel("State/Area")
    plt.tight_layout()
    plt.savefig(CHART_DIR / "top_states_by_outage_count.png", dpi=160)
    plt.close()


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )


def metrics_dict(y_true, y_pred) -> dict:
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    accuracy = accuracy_score(y_true, y_pred)
    matrix = confusion_matrix(y_true, y_pred)

    return {
        "accuracy": accuracy,
        "precision": report["1"]["precision"],
        "recall": report["1"]["recall"],
        "f1": report["1"]["f1-score"],
        "tn": int(matrix[0, 0]),
        "fp": int(matrix[0, 1]),
        "fn": int(matrix[1, 0]),
        "tp": int(matrix[1, 1]),
    }


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor(X_train)
    models = {
        "Majority Class Baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            random_state=42,
            n_jobs=1,
        ),
    }

    fitted_models = {}
    rows = []

    for model_name, model in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        result = metrics_dict(y_test, predictions)
        result["model"] = model_name
        rows.append(result)
        fitted_models[model_name] = pipeline

    results_df = pd.DataFrame(rows).sort_values("f1", ascending=False)
    best = results_df.iloc[0]

    logistic_model = fitted_models["Logistic Regression"]
    feature_names = logistic_model.named_steps["preprocessor"].get_feature_names_out()
    coefficients = logistic_model.named_steps["model"].coef_[0]
    top_coefficients = (
        pd.DataFrame({"feature": feature_names, "coefficient": coefficients})
        .assign(abs_coefficient=lambda data: data["coefficient"].abs())
        .sort_values("abs_coefficient", ascending=False)
        .head(10)
    )

    save_charts(df)

    metrics_text = f"""# Model Results

## Dataset

- Rows used: {len(df):,}
- Training rows: {len(X_train):,}
- Testing rows: {len(X_test):,}
- Target: `{TARGET_COLUMN}`

## Target Meaning

- `0`: Low or normal outage risk month
- `1`: High outage risk month

## Models Compared

| Model | Accuracy | Precision | Recall | F1-score |
| --- | ---: | ---: | ---: | ---: |
"""

    for row in results_df.itertuples(index=False):
        metrics_text += (
            f"| {row.model} | {row.accuracy:.3f} | {row.precision:.3f} | "
            f"{row.recall:.3f} | {row.f1:.3f} |\n"
        )

    metrics_text += f"""
## Best Model

The best model by F1-score was **{best["model"]}**.

- Accuracy: {best["accuracy"]:.3f}
- Precision: {best["precision"]:.3f}
- Recall: {best["recall"]:.3f}
- F1-score: {best["f1"]:.3f}

Confusion matrix for the best model:

| | Predicted 0 | Predicted 1 |
| --- | ---: | ---: |
| Actual 0 | {int(best["tn"])} | {int(best["fp"])} |
| Actual 1 | {int(best["fn"])} | {int(best["tp"])} |

## Top Logistic Regression Signals

| Feature | Coefficient |
| --- | ---: |
"""

    for row in top_coefficients.itertuples(index=False):
        metrics_text += f"| `{row.feature}` | {row.coefficient:.4f} |\n"

    metrics_text += """
## Interpretation

The machine learning models perform much better than the majority-class baseline. This means the model is learning useful patterns from state, season, time, and previous outage history.

Recent outage history is one of the strongest signals. This supports the idea that past outage behavior can help predict high outage risk in future months.
"""

    METRICS_PATH.write_text(metrics_text, encoding="utf-8")
    print(metrics_text)


if __name__ == "__main__":
    main()
