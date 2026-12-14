
# AI-assisted (ChatGPT), reviewed and tested by me.
# Task 1: Data Cleaning and Exploration
# Malligai Fibernet Customer Churn Dataset

import os
import sys

import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. LOAD RAW CUSTOMER DATA
# --------------------------------------------------

def load_raw(path):
    """Read every CSV value as text without converting empty cells to NaN."""

    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False
    )


# --------------------------------------------------
# 2. CLEAN CUSTOMER DATA (RULES R1 TO R8)
# --------------------------------------------------

def clean_customers(raw):
    """
    Clean customer data using all 8 assessment rules.
    The original DataFrame must remain unchanged.
    """

    # R1: Remove spaces from the beginning and end of every value.
    clean = raw.copy(deep=True)

    for column in clean.columns:
        clean[column] = clean[column].astype(str).str.strip()

    # R2: Convert plan and area_type into Title Case.
    clean["plan"] = clean["plan"].str.title()
    clean["area_type"] = clean["area_type"].str.title()

    # R3: Remove Rs and commas from monthly_fee.
    clean["monthly_fee"] = (
        clean["monthly_fee"]
        .str.replace("Rs", "", case=False, regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(int)
    )

    # R4: Convert churned Yes/No into 1/0.
    clean["churned"] = (
        clean["churned"]
        .str.lower()
        .map({"yes": 1, "no": 0})
    )

    # Remove rows with unknown churn values.
    clean = clean.loc[clean["churned"].notna()].copy()
    clean["churned"] = clean["churned"].astype(int)

    # R5: Remove duplicate customer IDs, keeping the first.
    clean = clean.drop_duplicates(
        subset="customer_id",
        keep="first"
    )

    # R6: Keep only valid whole-number tenure values >= 1.
    clean["tenure_months"] = pd.to_numeric(
        clean["tenure_months"],
        errors="coerce"
    )

    valid_tenure = (
        clean["tenure_months"].notna()
        & (clean["tenure_months"] >= 1)
        & (clean["tenure_months"] % 1 == 0)
    )

    clean = clean.loc[valid_tenure].copy()

    clean["tenure_months"] = clean["tenure_months"].astype(int)

    # R7: Convert average speed to numeric.
    # Missing values remain NaN.
    clean["avg_speed_mbps"] = pd.to_numeric(
        clean["avg_speed_mbps"],
        errors="coerce"
    )

    # R8: Convert the three count columns into integers.
    integer_columns = [
        "outages_last_3m",
        "support_calls_last_3m",
        "late_payments_last_6m"
    ]

    for column in integer_columns:
        clean[column] = pd.to_numeric(
            clean[column],
            errors="raise"
        ).astype(int)

    # Return original column order with a fresh index.
    return clean[raw.columns].reset_index(drop=True)


# --------------------------------------------------
# 3. CALCULATE CHURN RATE BY CATEGORY
# --------------------------------------------------

def churn_rate_by(df, column):
    """
    Calculate churn percentage for each category.
    Results are sorted alphabetically or numerically.
    """

    return (
        df.groupby(column, sort=True)["churned"]
        .mean()
        .mul(100)
        .round(1)
    )


# --------------------------------------------------
# 4. MAIN FUNCTION
# --------------------------------------------------

def main(argv=None):

    if argv is None:
        argv = sys.argv[1:]

    # Use the default CSV path if no argument is given.
    path = argv[0] if argv else "data/customers.csv"

    # Load and clean customer data.
    raw = load_raw(path)
    clean = clean_customers(raw)

    # Create the output folder.
    os.makedirs("out", exist_ok=True)

    # Save cleaned customer data.
    clean.to_csv(
        "out/customers_clean.csv",
        index=False
    )

    # Create two bar charts side by side.
    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 5)
    )

    # Chart 1: Churn rate by payment mode.
    payment_rates = churn_rate_by(
        clean,
        "payment_mode"
    )

    axes[0].bar(
        payment_rates.index.astype(str),
        payment_rates.values
    )

    axes[0].set_title("Churn Rate by Payment Mode")
    axes[0].set_xlabel("Payment Mode")
    axes[0].set_ylabel("Churn Rate (%)")
    axes[0].set_ylim(0, 100)

    # Chart 2: Churn rate by support calls.
    support_rates = churn_rate_by(
        clean,
        "support_calls_last_3m"
    )

    axes[1].bar(
        support_rates.index.astype(str),
        support_rates.values
    )

    axes[1].set_title("Churn Rate by Support Calls")
    axes[1].set_xlabel("Support Calls (Last 3 Months)")
    axes[1].set_ylabel("Churn Rate (%)")
    axes[1].set_ylim(0, 100)

    fig.tight_layout()

    # Save the charts.
    fig.savefig("out/eda.png", dpi=150)
    plt.close(fig)

    # Print exactly four required output lines.
    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(clean)}")

    churn_percentage = clean["churned"].mean() * 100

    print(f"Churn rate: {churn_percentage:.1f}%")

    missing_speed = clean["avg_speed_mbps"].isna().sum()

    print(f"Missing avg_speed_mbps: {missing_speed}")

    return 0


# Run the program.
if __name__ == "__main__":
    sys.exit(main())
