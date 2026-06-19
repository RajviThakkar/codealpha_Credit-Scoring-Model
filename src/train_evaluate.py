import json
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

import config
from feature_engineering import engineer_features

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")


def load_and_prepare_data():
    df = pd.read_csv(config.DATA_PATH)
    df = engineer_features(df)
    feature_cols = config.NUMERIC_FEATURES + config.ENGINEERED_FEATURES + config.CATEGORICAL_FEATURES
    X = df[feature_cols]
    y = df[config.TARGET]
    return X, y


def build_preprocessor():
    numeric_cols     = config.NUMERIC_FEATURES + config.ENGINEERED_FEATURES
    categorical_cols = config.CATEGORICAL_FEATURES

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot",  OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer(transformers=[
        ("num", numeric_pipeline,     numeric_cols),
        ("cat", categorical_pipeline, categorical_cols),
    ])


def get_models_and_grids():
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, random_state=config.RANDOM_STATE, class_weight="balanced"),
            {"clf__C": [0.01, 0.1, 1, 10]},
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=config.RANDOM_STATE, class_weight="balanced"),
            {"clf__max_depth": [4, 6, 8, 10], "clf__min_samples_leaf": [10, 20, 50]},
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=config.RANDOM_STATE, class_weight="balanced", n_jobs=-1),
            {"clf__n_estimators": [200], "clf__max_depth": [8, 12, None], "clf__min_samples_leaf": [1, 5]},
        ),
    }


def evaluate_model(name, pipeline, X_test, y_test):
    y_pred  = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "model":     name,
        "accuracy":  accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall":    recall_score(y_test, y_pred),
        "f1_score":  f1_score(y_test, y_pred),
        "roc_auc":   roc_auc_score(y_test, y_proba),
    }
    report = classification_report(y_test, y_pred, target_names=["Good Credit (0)", "Default (1)"])
    cm     = confusion_matrix(y_test, y_pred)

    return metrics, report, cm, y_proba


def plot_confusion_matrices(cms: dict, out_path: Path):
    fig, axes = plt.subplots(1, len(cms), figsize=(5 * len(cms), 4.2))
    if len(cms) == 1:
        axes = [axes]
    for ax, (name, cm) in zip(axes, cms.items()):
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Pred: Good", "Pred: Default"],
                    yticklabels=["True: Good", "True: Default"])
        ax.set_title(name)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_roc_curves(results: dict, y_test, out_path: Path):
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for name, res in results.items():
        fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
        auc = res["metrics"]["roc_auc"]
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})", linewidth=2)
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Random guess")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Credit Default Models")
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_metrics_comparison(metrics_list, out_path: Path):
    df_m = pd.DataFrame(metrics_list).set_index("model")
    df_m = df_m[["accuracy", "precision", "recall", "f1_score", "roc_auc"]]
    ax = df_m.plot(kind="bar", figsize=(9, 5.5), rot=0)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison")
    ax.legend(loc="lower right", ncol=2)
    plt.tight_layout()
    ax.figure.savefig(out_path, dpi=150)
    plt.close(ax.figure)


def plot_feature_importance(pipeline, preprocessor, out_path: Path, top_n=15):
    clf = pipeline.named_steps["clf"]
    if not hasattr(clf, "feature_importances_"):
        return None

    num_cols    = config.NUMERIC_FEATURES + config.ENGINEERED_FEATURES
    cat_encoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    cat_cols    = list(cat_encoder.get_feature_names_out(config.CATEGORICAL_FEATURES))
    all_features = num_cols + cat_cols

    imp_df = (
        pd.DataFrame({"feature": all_features, "importance": clf.feature_importances_})
        .sort_values("importance", ascending=False)
        .head(top_n)
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(data=imp_df, x="importance", y="feature", ax=ax, color="#4C72B0")
    ax.set_title(f"Top {top_n} Feature Importances (Random Forest)")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return imp_df


def main():
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("CREDIT SCORING — TRAINING & EVALUATION")
    print("=" * 60)

    print("\n[1/5] Loading data and engineering features...")
    X, y = load_and_prepare_data()
    print(f"  {X.shape[0]} rows × {X.shape[1]} features")
    print(f"  Class balance — Good: {(y==0).mean():.1%} | Default: {(y==1).mean():.1%}")

    print("\n[2/5] Train/test split (80/20, stratified)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y
    )
    print(f"  Train: {len(X_train)} | Test: {len(X_test)}")

    preprocessor       = build_preprocessor()
    models_and_grids   = get_models_and_grids()
    results            = {}
    all_metrics        = []
    confusion_matrices = {}
    fitted_pipelines   = {}

    print("\n[3/5] Training with GridSearchCV (5-fold CV, ROC-AUC)...")
    for name, (estimator, param_grid) in models_and_grids.items():
        print(f"\n  → {name}")
        pipeline = Pipeline(steps=[("preprocess", preprocessor), ("clf", estimator)])
        grid     = GridSearchCV(pipeline, param_grid, cv=5, scoring="roc_auc", n_jobs=-1)
        grid.fit(X_train, y_train)

        best = grid.best_estimator_
        fitted_pipelines[name] = best
        print(f"    Best params:   {grid.best_params_}")
        print(f"    CV ROC-AUC:    {grid.best_score_:.4f}")

        metrics, report, cm, y_proba = evaluate_model(name, best, X_test, y_test)
        results[name]          = {"metrics": metrics, "report": report, "y_proba": y_proba}
        all_metrics.append(metrics)
        confusion_matrices[name] = cm

        print(f"    Accuracy:  {metrics['accuracy']:.4f}")
        print(f"    Precision: {metrics['precision']:.4f}")
        print(f"    Recall:    {metrics['recall']:.4f}")
        print(f"    F1:        {metrics['f1_score']:.4f}")
        print(f"    ROC-AUC:   {metrics['roc_auc']:.4f}")

    print("\n[4/5] Generating plots...")
    plot_confusion_matrices(confusion_matrices, config.OUTPUTS_DIR / "confusion_matrices.png")
    plot_roc_curves(results, y_test,            config.OUTPUTS_DIR / "roc_curves.png")
    plot_metrics_comparison(all_metrics,        config.OUTPUTS_DIR / "metrics_comparison.png")

    rf_pipeline       = fitted_pipelines["Random Forest"]
    fitted_preprocess = rf_pipeline.named_steps["preprocess"]
    imp_df = plot_feature_importance(rf_pipeline, fitted_preprocess, config.OUTPUTS_DIR / "feature_importance.png")

    print("\n[5/5] Saving models and report...")
    best_name = max(all_metrics, key=lambda m: m["roc_auc"])["model"]
    joblib.dump(fitted_pipelines[best_name], config.MODELS_DIR / "best_credit_model.joblib")
    for name, pipe in fitted_pipelines.items():
        joblib.dump(pipe, config.MODELS_DIR / f"{name.lower().replace(' ', '_')}.joblib")

    metrics_df = pd.DataFrame(all_metrics).set_index("model").round(4)
    metrics_df.to_csv(config.OUTPUTS_DIR / "metrics_summary.csv")

    lines = [
        "CREDIT SCORING MODEL — EVALUATION REPORT",
        "=" * 60,
        f"Dataset: {X.shape[0]} samples, {X.shape[1]} features",
        f"Train/Test split: {len(X_train)}/{len(X_test)} (stratified)",
        f"Default rate: {y.mean():.2%}\n",
        "METRICS SUMMARY",
        "-" * 60,
        metrics_df.to_string(),
        f"\nBEST MODEL (ROC-AUC): {best_name}\n",
    ]
    for name in results:
        lines += [
            "=" * 60,
            f"CLASSIFICATION REPORT — {name}",
            "=" * 60,
            results[name]["report"],
            f"Confusion Matrix:\n{confusion_matrices[name]}\n",
        ]
    if imp_df is not None:
        lines += [
            "=" * 60,
            "TOP 15 FEATURE IMPORTANCES (Random Forest)",
            "=" * 60,
            imp_df.to_string(index=False),
        ]

    (config.OUTPUTS_DIR / "evaluation_report.txt").write_text("\n".join(lines))
    with open(config.OUTPUTS_DIR / "metrics_summary.json", "w") as f:
        json.dump(all_metrics, f, indent=2)

    print(f"  Best model: {best_name} → models/best_credit_model.joblib")
    print("  Plots and report saved to outputs/")
    print("\n" + "=" * 60)
    print("Done.")
    print("=" * 60)


if __name__ == "__main__":
    main()
