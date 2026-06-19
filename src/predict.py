import sys
from pathlib import Path

import joblib
import pandas as pd

import config
from feature_engineering import engineer_features

MODEL_PATH = config.MODELS_DIR / "best_credit_model.joblib"

EMPLOYMENT_STATUS_OPTIONS = ["employed", "self_employed", "unemployed", "retired"]
HOME_OWNERSHIP_OPTIONS    = ["own", "mortgage", "rent"]
LOAN_TERM_OPTIONS         = [12, 24, 36, 48, 60, 84]

FIELD_PROMPTS = [
    {"key": "age",                  "prompt": "Age (years)",                                       "type": "int",        "min": 18,  "max": 100},
    {"key": "annual_income",        "prompt": "Annual income ($)",                                 "type": "float",      "min": 0,   "max": 10_000_000},
    {"key": "employment_status",    "prompt": "Employment status",                                 "type": "choice",     "choices": EMPLOYMENT_STATUS_OPTIONS},
    {"key": "employment_years",     "prompt": "Years at current employment",                       "type": "float",      "min": 0,   "max": 80},
    {"key": "home_ownership",       "prompt": "Home ownership",                                    "type": "choice",     "choices": HOME_OWNERSHIP_OPTIONS},
    {"key": "credit_history_years", "prompt": "Credit history length (years)",                    "type": "float",      "min": 0,   "max": 80},
    {"key": "num_credit_lines",     "prompt": "Total credit lines ever opened",                   "type": "int",        "min": 0,   "max": 100},
    {"key": "num_open_accounts",    "prompt": "Currently open accounts",                          "type": "int",        "min": 0,   "max": 100},
    {"key": "credit_limit",         "prompt": "Total credit limit across all accounts ($)",       "type": "float",      "min": 0,   "max": 10_000_000},
    {"key": "existing_debt",        "prompt": "Total existing debt / balances owed ($)",          "type": "float",      "min": 0,   "max": 10_000_000},
    {"key": "num_late_payments_2yr","prompt": "Late payments in last 2 years",                    "type": "int",        "min": 0,   "max": 100},
    {"key": "missed_payments_2yr",  "prompt": "Fully missed payments in last 2 years",            "type": "int",        "min": 0,   "max": 100},
    {"key": "num_derogatory_marks", "prompt": "Derogatory marks (collections, charge-offs, etc.)","type": "int",        "min": 0,   "max": 50},
    {"key": "num_inquiries_6mo",    "prompt": "Credit inquiries in last 6 months",                "type": "int",        "min": 0,   "max": 50},
    {"key": "loan_amount",          "prompt": "Requested loan amount ($)",                        "type": "float",      "min": 1,   "max": 10_000_000},
    {"key": "loan_term_months",     "prompt": "Loan term (months)",                               "type": "choice_int", "choices": LOAN_TERM_OPTIONS},
]


def _ask(field: dict):
    """Prompt for a single field until a valid answer is entered."""
    label = field["prompt"]

    if field["type"] == "choice":
        choices_str = "/".join(field["choices"])
        while True:
            raw = input(f"{label} [{choices_str}]: ").strip().lower()
            if raw in field["choices"]:
                return raw
            print(f"  Enter one of: {choices_str}")

    if field["type"] == "choice_int":
        choices_str = "/".join(str(c) for c in field["choices"])
        while True:
            raw = input(f"{label} [{choices_str}]: ").strip()
            try:
                val = int(raw)
                if val in field["choices"]:
                    return val
            except ValueError:
                pass
            print(f"  Enter one of: {choices_str}")

    cast = int if field["type"] == "int" else float
    lo, hi = field.get("min"), field.get("max")
    range_hint = f" ({lo:g}–{hi:g})" if lo is not None and hi is not None else ""
    while True:
        raw = input(f"{label}{range_hint}: ").strip()
        try:
            val = cast(raw)
        except ValueError:
            print(f"  Enter a valid {'whole number' if cast is int else 'number'}.")
            continue
        if lo is not None and val < lo:
            print(f"  Minimum value is {lo:g}.")
            continue
        if hi is not None and val > hi:
            print(f"  Maximum value is {hi:g}.")
            continue
        return val


def collect_applicant_from_user() -> pd.DataFrame:
    print("=" * 60)
    print("CREDIT SCORING — APPLICANT INPUT")
    print("=" * 60)
    answers = {}
    for field in FIELD_PROMPTS:
        answers[field["key"]] = _ask(field)
    return build_applicant_from_inputs(answers)


def build_applicant_from_inputs(answers: dict) -> pd.DataFrame:
    """Derive ratio fields from raw inputs and return a 1-row DataFrame."""
    row = dict(answers)
    row["debt_to_income"]    = answers["existing_debt"] / (answers["annual_income"] + 1)
    row["credit_utilization"] = answers["existing_debt"] / (answers["credit_limit"] + 1)
    row["loan_to_income"]    = answers["loan_amount"]   / (answers["annual_income"] + 1)
    return pd.DataFrame([row])


def score_applicants(df_raw: pd.DataFrame) -> pd.DataFrame:
    model = joblib.load(MODEL_PATH)
    df    = engineer_features(df_raw)

    feature_cols = config.NUMERIC_FEATURES + config.ENGINEERED_FEATURES + config.CATEGORICAL_FEATURES
    X = df[feature_cols]

    proba      = model.predict_proba(X)[:, 1]
    prediction = model.predict(X)

    result = df_raw.copy()
    result["predicted_default_probability"] = proba.round(4)
    result["predicted_class"] = prediction
    result["risk_label"] = pd.cut(
        proba,
        bins=[-0.01, 0.2, 0.5, 0.8, 1.0],
        labels=["Low Risk", "Moderate Risk", "High Risk", "Very High Risk"],
    )
    return result


def example_applicant() -> pd.DataFrame:
    return pd.DataFrame([{
        "age":                   34,
        "annual_income":         62000,
        "employment_status":     "employed",
        "employment_years":      6.5,
        "home_ownership":        "mortgage",
        "credit_history_years":  9.0,
        "num_credit_lines":      5,
        "num_open_accounts":     4,
        "credit_limit":          18000,
        "existing_debt":         7200,
        "debt_to_income":        7200 / 62000,
        "credit_utilization":    7200 / 18000,
        "num_late_payments_2yr": 1,
        "missed_payments_2yr":   0,
        "num_derogatory_marks":  0,
        "num_inquiries_6mo":     1,
        "loan_amount":           15000,
        "loan_term_months":      36,
        "loan_to_income":        15000 / 62000,
    }])


def print_result(scored: pd.DataFrame):
    row = scored.iloc[0]
    label = "DEFAULT (high risk)" if row["predicted_class"] == 1 else "GOOD CREDIT (low risk)"
    print("\n" + "=" * 60)
    print("PREDICTION RESULT")
    print("=" * 60)
    print(f"  Probability of default : {row['predicted_default_probability']:.2%}")
    print(f"  Predicted class        : {label}")
    print(f"  Risk label             : {row['risk_label']}")
    print("=" * 60)


if __name__ == "__main__":
    if not MODEL_PATH.exists():
        print("No trained model found. Run train_evaluate.py first.")
        sys.exit(1)

    args = sys.argv[1:]

    if args and args[0] == "--example":
        df_raw = example_applicant()
        print("Scoring built-in example applicant...")
    elif args:
        input_path = Path(args[0])
        df_raw = pd.read_csv(input_path)
        print(f"Scoring {len(df_raw)} applicant(s) from {input_path}...")
    else:
        df_raw = collect_applicant_from_user()

    scored = score_applicants(df_raw)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 160)

    if len(scored) == 1:
        print_result(scored)
    else:
        print("\nRESULTS:")
        print(scored[["predicted_default_probability", "predicted_class", "risk_label"]])

    out_path = config.OUTPUTS_DIR / "scored_applicants.csv"
    scored.to_csv(out_path, index=False)
    print(f"\nResults saved to: {out_path}")
