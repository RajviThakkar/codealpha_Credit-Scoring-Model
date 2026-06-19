"""
Generates a synthetic credit/loan applicant dataset for model training.
Target: default = 1 (defaulted), 0 (good credit).
"""

import numpy as np
import pandas as pd
from pathlib import Path

RANDOM_SEED = 42


def generate_credit_dataset(n_samples: int = 8000, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = rng.integers(21, 70, n_samples)
    employment_years = np.clip(rng.normal(loc=(age - 21) * 0.35, scale=3), 0, 40)
    employment_status = rng.choice(
        ["employed", "self_employed", "unemployed", "retired"],
        size=n_samples, p=[0.62, 0.18, 0.08, 0.12]
    )

    base_income = rng.lognormal(mean=10.5, sigma=0.55, size=n_samples)
    income_adj = np.where(employment_status == "unemployed", 0.25,
                 np.where(employment_status == "retired",    0.6,
                 np.where(employment_status == "self_employed", 1.1, 1.0)))
    annual_income = np.clip(base_income * income_adj, 8000, 500000)

    num_credit_lines  = rng.integers(0, 15, n_samples)
    num_open_accounts = np.clip(
        (num_credit_lines * rng.uniform(0.3, 0.9, n_samples)).astype(int), 0, num_credit_lines
    )
    credit_history_years = np.clip(rng.normal(loc=(age - 18) * 0.5, scale=4), 0, 50)

    existing_debt = np.clip(
        rng.lognormal(mean=8.7, sigma=1.0, size=n_samples) * (0.4 + 0.6 * (num_credit_lines / 15)),
        0, 300000
    )
    credit_limit      = np.clip(annual_income * rng.uniform(0.15, 0.6, n_samples), 1000, 200000)
    credit_utilization = np.clip(existing_debt / (credit_limit + 1), 0, 3.0)
    debt_to_income    = existing_debt / (annual_income + 1)

    late_payment_rate = np.clip(
        0.05
        + 0.25 * np.clip(credit_utilization, 0, 1.5)
        + 0.15 * np.clip(debt_to_income, 0, 2)
        - 0.10 * (employment_status == "employed")
        + rng.normal(0, 0.05, n_samples),
        0, 1
    )
    num_late_payments_2yr = np.clip(rng.poisson(late_payment_rate * 6,   n_samples), 0, 24)
    missed_payments_2yr   = np.clip(rng.poisson(late_payment_rate * 1.5, n_samples), 0, 12)
    num_derogatory_marks  = rng.poisson(np.clip(late_payment_rate - 0.2, 0, 1) * 2, n_samples)
    num_inquiries_6mo     = rng.poisson(0.4 + 0.6 * np.clip(debt_to_income, 0, 2), n_samples)

    loan_amount      = np.clip(rng.lognormal(mean=9.2, sigma=0.7, size=n_samples), 500, 100000)
    loan_term_months = rng.choice([12, 24, 36, 48, 60, 84], size=n_samples,
                                   p=[0.1, 0.2, 0.3, 0.2, 0.15, 0.05])
    loan_to_income   = loan_amount / (annual_income + 1)
    home_ownership   = rng.choice(["own", "mortgage", "rent"], size=n_samples, p=[0.25, 0.35, 0.40])

    risk_score = (
        2.6
        - 0.000012 * annual_income
        + 1.8  * debt_to_income
        + 1.4  * np.clip(credit_utilization, 0, 2)
        + 0.30 * num_late_payments_2yr
        + 0.55 * missed_payments_2yr
        + 0.70 * num_derogatory_marks
        + 0.20 * num_inquiries_6mo
        + 1.1  * loan_to_income
        - 0.04 * credit_history_years
        - 0.02 * employment_years
        + 0.5  * (employment_status == "unemployed")
        - 0.2  * (employment_status == "retired")
        + 0.35 * (home_ownership == "rent")
        - 0.15 * (home_ownership == "own")
        + rng.normal(0, 0.6, n_samples)
    )

    target_default_rate = 0.16
    threshold    = np.sort(risk_score)[int((1 - target_default_rate) * n_samples)]
    prob_default = 1 / (1 + np.exp(-(risk_score - threshold) * 1.6))
    default      = rng.binomial(1, np.clip(prob_default, 0.01, 0.95))

    df = pd.DataFrame({
        "age":                   age.astype(int),
        "annual_income":         annual_income.round(2),
        "employment_status":     employment_status,
        "employment_years":      employment_years.round(1),
        "home_ownership":        home_ownership,
        "credit_history_years":  credit_history_years.round(1),
        "num_credit_lines":      num_credit_lines,
        "num_open_accounts":     num_open_accounts,
        "credit_limit":          credit_limit.round(2),
        "existing_debt":         existing_debt.round(2),
        "debt_to_income":        debt_to_income.round(4),
        "credit_utilization":    credit_utilization.round(4),
        "num_late_payments_2yr": num_late_payments_2yr,
        "missed_payments_2yr":   missed_payments_2yr,
        "num_derogatory_marks":  num_derogatory_marks,
        "num_inquiries_6mo":     num_inquiries_6mo,
        "loan_amount":           loan_amount.round(2),
        "loan_term_months":      loan_term_months,
        "loan_to_income":        loan_to_income.round(4),
        "default":               default.astype(int),
    })

    # Introduce small realistic missingness
    for col, frac in [("employment_years", 0.02), ("credit_history_years", 0.015), ("annual_income", 0.01)]:
        mask = rng.random(n_samples) < frac
        df.loc[mask, col] = np.nan

    return df


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent.parent / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = generate_credit_dataset()
    out_path = out_dir / "credit_data.csv"
    df.to_csv(out_path, index=False)

    print(f"Dataset saved to {out_path}")
    print(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"Default rate: {df['default'].mean():.2%}")
