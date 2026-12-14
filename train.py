
# AI-assisted (ChatGPT), reviewed and tested by me.
# Task 2: Customer Churn Prediction

import os
import sys
import json

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from prep import load_raw, clean_customers


# Six numerical features
NUMERIC = [
    "tenure_months",
    "monthly_fee",
    "avg_speed_mbps",
    "outages_last_3m",
    "support_calls_last_3m",
    "late_payments_last_6m"
]

# Two categorical features
CATEGORICAL = [
    "plan",
    "payment_mode"
]

# Combined features
FEATURES = NUMERIC + CATEGORICAL

# Prediction target
TARGET = "churned"


# AI-assisted (ChatGPT), reviewed and tested by me.
def split_data(df, features=FEATURES):
    """
    Split the customer dataset into training and testing data.
    Maintain the same churn proportion in both datasets.
    """

    X = df[features]
    y = df[TARGET]

    return train_test_split(
        X,
        y,
        test_size=0.25,
        stratify=y,
        random_state=42
    )



# AI-assisted (ChatGPT), reviewed and tested by me.
def build_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):
    """
    Create a preprocessing pipeline followed by a model.
    All preprocessing is fitted only on training data.
    """

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    preprocessor = ColumnTransformer([
        ("numbers", numeric_pipeline, numeric),
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])



# AI-assisted (ChatGPT), reviewed and tested by me.
def evaluate(pipe, X_test, y_test):
    """Calculate classification metrics and confusion matrix."""

    pred = pipe.predict(X_test)

    return {
        "accuracy": round(accuracy_score(y_test, pred), 3),
        "precision": round(
            precision_score(y_test, pred, zero_division=0), 3
        ),
        "recall": round(
            recall_score(y_test, pred, zero_division=0), 3
        ),
        "f1": round(
            f1_score(y_test, pred, zero_division=0), 3
        ),
        "confusion": confusion_matrix(
            y_test, pred, labels=[0, 1]
        ).tolist()
    }



# AI-assisted (ChatGPT), reviewed and tested by me.
def group_report(y_true, y_pred, groups):
    """Compare prediction results across customer groups."""

    data = pd.DataFrame({
        "actual": list(y_true),
        "predicted": list(y_pred),
        "group": list(groups)
    })

    rows = []

    for group in sorted(data["group"].dropna().unique()):
        subset = data[data["group"] == group]

        rows.append({
            "group": group,
            "customers": len(subset),
            "actual_churn_pct": round(
                subset["actual"].mean() * 100, 1
            ),
            "predicted_churn_pct": round(
                subset["predicted"].mean() * 100, 1
            ),
            "recall": round(
                recall_score(
                    subset["actual"],
                    subset["predicted"],
                    zero_division=0
                ), 3
            )
        })

    return pd.DataFrame(rows).set_index("group")



# AI-assisted (ChatGPT), reviewed and tested by me.
def main(argv=None):
    """Train, evaluate and compare customer churn models."""

    # Load and clean the original customer dataset.
    raw = load_raw("data/customers.csv")
    df = clean_customers(raw)

    # Split the data into training and testing sets.
    X_train, X_test, y_train, y_test = split_data(df)

    print(f"Training rows: {len(X_train)}")
    print(f"Testing rows: {len(X_test)}")
    
    # Four models required by the assessment.
    models = {
        "baseline": DummyClassifier(strategy="most_frequent"),

        "logistic": LogisticRegression(max_iter=1000),

        "logistic_balanced": LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ),

        "tree": DecisionTreeClassifier(
            max_depth=4,
            random_state=42
        )
    }

    # Store results of all five experiments.
    results = {}
    fitted_pipelines = {}

    print("\nMODEL RESULTS")

    # Train and evaluate the four models.
    for name, model in models.items():

        pipe = build_pipeline(model)

        pipe.fit(X_train, y_train)

        metrics = evaluate(pipe, X_test, y_test)

        results[name] = metrics
        fitted_pipelines[name] = pipe

        print(
            f"{name}: "
            f"accuracy={metrics['accuracy']:.3f}, "
            f"precision={metrics['precision']:.3f}, "
            f"recall={metrics['recall']:.3f}, "
            f"f1={metrics['f1']:.3f}, "
            f"confusion={metrics['confusion']}"
        )

    # --------------------------------------------------
    # 5-FOLD CROSS-VALIDATION
    # --------------------------------------------------

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    cv_pipe = build_pipeline(
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        )
    )

    scores = cross_val_score(
        cv_pipe,
        X_train,
        y_train,
        cv=cv,
        scoring="f1"
    )

    print(
        f"\n5-fold CV F1: "
        f"{scores.mean():.3f} ± {scores.std():.3f}"
    )

    # --------------------------------------------------
    # LEAKAGE EXPERIMENT
    # --------------------------------------------------

    # Add final_bill_raised only for this experiment.
    X_train_leak = X_train.copy()
    X_test_leak = X_test.copy()

    X_train_leak["final_bill_raised"] = (
        df.loc[X_train.index, "final_bill_raised"]
    )

    X_test_leak["final_bill_raised"] = (
        df.loc[X_test.index, "final_bill_raised"]
    )

    leak_pipe = build_pipeline(
        LogisticRegression(max_iter=1000),
        numeric=NUMERIC,
        categorical=CATEGORICAL + ["final_bill_raised"]
    )

    leak_pipe.fit(X_train_leak, y_train)

    leak_metrics = evaluate(
        leak_pipe,
        X_test_leak,
        y_test
    )

    results["leakage"] = leak_metrics

    print(
        f"\nleakage: "
        f"accuracy={leak_metrics['accuracy']:.3f}, "
        f"precision={leak_metrics['precision']:.3f}, "
        f"recall={leak_metrics['recall']:.3f}, "
        f"f1={leak_metrics['f1']:.3f}, "
        f"confusion={leak_metrics['confusion']}"
    )

    # --------------------------------------------------
    # FAIRNESS REPORT
    # --------------------------------------------------

    balanced_pipe = fitted_pipelines["logistic_balanced"]

    balanced_predictions = balanced_pipe.predict(X_test)

    groups = df.loc[X_test.index, "area_type"]

    fairness = group_report(
        y_test,
        balanced_predictions,
        groups
    )

    print("\nFAIRNESS REPORT")
    print(fairness)

    # --------------------------------------------------
    # SAVE ALL FIVE MODEL RESULTS
    # --------------------------------------------------

    os.makedirs("out", exist_ok=True)

    with open("out/metrics.json", "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\nMetrics saved to out/metrics.json")

    return 0


if __name__ == "__main__":
    sys.exit(main())
