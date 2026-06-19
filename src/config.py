from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH    = PROJECT_ROOT / "data"    / "credit_data.csv"
MODELS_DIR   = PROJECT_ROOT / "models"
OUTPUTS_DIR  = PROJECT_ROOT / "outputs"

TARGET = "default"

NUMERIC_FEATURES = [
    "age",
    "annual_income",
    "employment_years",
    "credit_history_years",
    "num_credit_lines",
    "num_open_accounts",
    "credit_limit",
    "existing_debt",
    "debt_to_income",
    "credit_utilization",
    "num_late_payments_2yr",
    "missed_payments_2yr",
    "num_derogatory_marks",
    "num_inquiries_6mo",
    "loan_amount",
    "loan_term_months",
    "loan_to_income",
]

CATEGORICAL_FEATURES = [
    "employment_status",
    "home_ownership",
]

ENGINEERED_FEATURES = [
    "income_per_credit_line",
    "total_delinquencies",
    "delinquency_rate",
    "available_credit",
    "available_credit_ratio",
    "debt_burden_score",
    "is_high_utilization",
    "is_thin_file",
    "loan_affordability",
    "income_to_age_ratio",
]

RANDOM_STATE = 42
TEST_SIZE    = 0.2
