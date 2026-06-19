import numpy as np
import pandas as pd


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived financial-ratio features to a raw credit dataframe."""
    df = df.copy()

    df["income_per_credit_line"] = df["annual_income"] / (df["num_credit_lines"] + 1)

    df["total_delinquencies"] = (
        df["num_late_payments_2yr"] + df["missed_payments_2yr"] + df["num_derogatory_marks"]
    )
    df["delinquency_rate"] = df["total_delinquencies"] / (df["num_open_accounts"] + 1)

    df["available_credit"]       = (df["credit_limit"] - df["existing_debt"]).clip(lower=0)
    df["available_credit_ratio"] = df["available_credit"] / (df["credit_limit"] + 1)

    df["debt_burden_score"] = (
        0.5 * df["debt_to_income"].clip(0, 3) + 0.5 * df["credit_utilization"].clip(0, 3)
    )

    df["is_high_utilization"] = (df["credit_utilization"] > 0.7).astype(int)
    df["is_thin_file"]        = (df["credit_history_years"].fillna(0) < 2).astype(int)

    monthly_income      = df["annual_income"] / 12
    monthly_payment_est = df["loan_amount"] / df["loan_term_months"]
    df["loan_affordability"] = monthly_payment_est / (monthly_income + 1)

    df["income_to_age_ratio"] = df["annual_income"] / (df["age"] + 1)

    return df
