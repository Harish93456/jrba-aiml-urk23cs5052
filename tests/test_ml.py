import pandas as pd
import pytest

import ml_utils
import prep
import tickets
import train


@pytest.fixture(scope="module")
def customers():
    return prep.clean_customers(prep.load_raw("data/customers.csv"))


def test_clean_customers_row_count(customers):
    assert len(customers) == 600


def test_threshold_equal_counts_as_churn():
    assert ml_utils.apply_threshold([0.5]) == [1]


def test_clean_text():
    assert tickets.clean_text("Net NOT working!!") == "net not working"


def test_baseline_model(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    model = train.DummyClassifier(strategy="most_frequent")
    pipe = train.build_pipeline(model).fit(X_train, y_train)
    assert train.evaluate(pipe, X_test, y_test)["accuracy"] == 0.733


# ---- my own tests below ----

def test_encode_labels_normalizes_case_and_spaces():
    assert ml_utils.encode_labels(
        ["Yes", " no ", "YES", "No"]
    ) == [1, 0, 1, 0]


def test_encode_labels_rejects_unknown_value():
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["maybe"])


# AI-assisted (ChatGPT), checked by me.
def test_split_and_scale_fits_scaler_on_training_rows_only():
    X = [[float(i), float(i * i)] for i in range(40)]
    y = [0] * 28 + [1] * 12

    a, b, c, d, scaler = ml_utils.split_and_scale(X, y)

    assert len(a) == 30
    assert len(b) == 10
    assert sum(d) == 3

    # Training data should have mean approximately zero.
    assert a.mean(axis=0).tolist() == pytest.approx(
        [0.0, 0.0], abs=1e-6
    )

# AI-assisted (ChatGPT), checked by me.
def test_apply_threshold_custom_equal_value():
    assert ml_utils.apply_threshold([0.3, 0.29], 0.3) == [1, 0]


# AI-assisted (ChatGPT), checked by me.
def test_confusion_counts_correctly_identifies_fp_and_fn():
    y_true = [1, 0, 1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0, 0, 0]

    assert ml_utils.confusion_counts(y_true, y_pred) == (3, 1, 2, 2)


# AI-assisted (ChatGPT), checked by me.
def test_precision_recall_zero_denominators():
    assert ml_utils.precision_recall(
        [1, 1, 0],
        [0, 0, 0]
    ) == (0.0, 0.0)


# AI-assisted (ChatGPT), checked by me.
def test_f1_uses_harmonic_mean():
    assert ml_utils.f1(1.0, 0.5) == 0.667
    assert ml_utils.f1(0.667, 0.5) == 0.572
    assert ml_utils.f1(0.0, 0.0) == 0.0


# AI-assisted (ChatGPT), reviewed and tested by me.
# Additional tests for prep.py, train.py and tickets.py

def test_load_raw_preserves_empty_values(tmp_path):
    csv_file = tmp_path / "sample.csv"
    csv_file.write_text(
        "customer_id,churned\nMFN1001,\n",
        encoding="utf-8"
    )

    raw = prep.load_raw(csv_file)

    assert raw.loc[0, "customer_id"] == "MFN1001"
    assert raw.loc[0, "churned"] == ""


def test_churn_rate_by_returns_sorted_percentages():
    df = pd.DataFrame({
        "area": ["B", "A", "A", "B"],
        "churned": [1, 0, 1, 0]
    })

    result = prep.churn_rate_by(df, "area")

    assert list(result.index) == ["A", "B"]
    assert list(result.values) == [50.0, 50.0]


def test_split_data_returns_expected_sizes(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)

    assert len(X_train) == 450
    assert len(X_test) == 150
    assert int(y_test.sum()) == 40


def test_predict_ticket_sends_uncertain_text_to_human():
    df = pd.read_csv("data/tickets.csv")

    model = tickets.build_text_model()
    model.fit(df["text"], df["category"])

    category, probability = tickets.predict_ticket(
        model,
        "hello",
        min_confidence=1.0
    )

    assert category == "needs_human"
    assert isinstance(probability, float)
    assert 0.0 <= probability <= 1.0

