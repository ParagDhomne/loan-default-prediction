import json

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

from loan_default_prediction.config import (
    FIGURES_DIR,
    PROCESSED_DATA_PATH,
    XGBOOST_THRESHOLD,
)
from loan_default_prediction.train import (
    evaluate_models,
    evaluate_thresholds,
    load_data,
    prepare_data,
    preprocess_data,
    split_data,
    train_models,
    tune_xgboost,
)


def save_json(data: dict) -> None:
    """Save evaluation metrics as JSON."""
    metrics_path = FIGURES_DIR.parent / "metrics.json"

    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)

    print(f"Metrics saved to: {metrics_path}")


def plot_model_comparison(results) -> None:
    """Create model comparison chart."""
    metrics = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]

    ax = results.set_index("model")[metrics].plot(
        kind="bar",
        figsize=(12, 6),
    )

    ax.set_title("Model Performance Comparison")
    ax.set_ylabel("Score")
    ax.set_xlabel("Model")
    ax.set_ylim(0, 1)
    ax.legend(title="Metric")
    plt.xticks(rotation=0)
    plt.tight_layout()

    path = FIGURES_DIR / "model_comparison.png"
    plt.savefig(path, dpi=300)
    plt.close()

    print(f"Saved: {path}")


def plot_confusion_matrix(
    model,
    X_test_processed,
    y_test,
) -> None:
    """Create confusion matrix for the final model."""
    probabilities = model.predict_proba(X_test_processed)[:, 1]

    predictions = (
        probabilities >= XGBOOST_THRESHOLD
    ).astype(int)

    display = ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        display_labels=["No Default", "Default"],
    )

    display.ax_.set_title(
        f"XGBoost Confusion Matrix "
        f"(Threshold = {XGBOOST_THRESHOLD})"
    )

    plt.tight_layout()

    path = FIGURES_DIR / "confusion_matrix.png"
    plt.savefig(path, dpi=300)
    plt.close()

    print(f"Saved: {path}")


def plot_roc_curve(
    model,
    X_test_processed,
    y_test,
) -> None:
    """Create ROC curve for the final model."""
    RocCurveDisplay.from_estimator(
        model,
        X_test_processed,
        y_test,
    )

    plt.title("XGBoost ROC Curve")
    plt.tight_layout()

    path = FIGURES_DIR / "roc_curve.png"
    plt.savefig(path, dpi=300)
    plt.close()

    print(f"Saved: {path}")


def plot_precision_recall_curve(
    model,
    X_test_processed,
    y_test,
) -> None:
    """Create precision-recall curve."""
    PrecisionRecallDisplay.from_estimator(
        model,
        X_test_processed,
        y_test,
    )

    plt.title("XGBoost Precision-Recall Curve")
    plt.tight_layout()

    path = FIGURES_DIR / "precision_recall_curve.png"
    plt.savefig(path, dpi=300)
    plt.close()

    print(f"Saved: {path}")


def plot_threshold_optimization(
    threshold_results,
) -> None:
    """Create threshold optimization plot."""
    plt.figure(figsize=(10, 6))

    plt.plot(
        threshold_results["threshold"],
        threshold_results["precision"],
        marker="o",
        label="Precision",
    )

    plt.plot(
        threshold_results["threshold"],
        threshold_results["recall"],
        marker="o",
        label="Recall",
    )

    plt.plot(
        threshold_results["threshold"],
        threshold_results["f1_score"],
        marker="o",
        label="F1 Score",
    )

    plt.axvline(
        XGBOOST_THRESHOLD,
        linestyle="--",
        label=f"Selected Threshold = {XGBOOST_THRESHOLD}",
    )

    plt.title("XGBoost Threshold Optimization")
    plt.xlabel("Classification Threshold")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    path = FIGURES_DIR / "threshold_optimization.png"
    plt.savefig(path, dpi=300)
    plt.close()

    print(f"Saved: {path}")

def plot_feature_importance(
    model,
    preprocessor,
) -> None:
    """Create top XGBoost feature importance plot."""

    feature_names = preprocessor.get_feature_names_out()
    importance = model.feature_importances_

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": importance,
        }
    ).sort_values(
        "importance",
        ascending=False,
    ).head(20)

    importance_df = importance_df.sort_values(
        "importance",
        ascending=True,
    )

    plt.figure(figsize=(10, 8))

    plt.barh(
        importance_df["feature"],
        importance_df["importance"],
    )

    plt.title("Top 20 XGBoost Feature Importances")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()

    path = FIGURES_DIR / "feature_importance.png"
    plt.savefig(path, dpi=300)
    plt.close()

    print(f"Saved: {path}")

def main() -> None:
    """Generate all model evaluation reports and visualizations."""

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Loading processed dataset...")

    df = load_data(PROCESSED_DATA_PATH)

    print("Preparing data...")

    X, y = prepare_data(df)

    print("Creating train/test split...")

    X_train, X_test, y_train, y_test = split_data(
        X,
        y,
    )

    print("Applying preprocessing...")

    (
        X_train_processed,
        X_test_processed,
        preprocessor,
    ) = preprocess_data(
        X_train,
        X_test,
    )

    print("Training baseline models...")

    models = train_models(
        X_train_processed,
        y_train,
    )

    print("Training tuned XGBoost...")

    tuned_xgb = tune_xgboost(
        X_train_processed,
        y_train,
    )

    print("Evaluating baseline models...")

    baseline_results = evaluate_models(
        models,
        X_test_processed,
        y_test,
    )

    print("Evaluating tuned XGBoost...")

    tuned_results = evaluate_models(
        {"Tuned XGBoost": tuned_xgb},
        X_test_processed,
        y_test,
    )

    print("Evaluating thresholds...")

    threshold_results = evaluate_thresholds(
        tuned_xgb,
        X_test_processed,
        y_test,
    )

    final_probabilities = tuned_xgb.predict_proba(
        X_test_processed
    )[:, 1]

    final_predictions = (
        final_probabilities >= XGBOOST_THRESHOLD
    ).astype(int)

    final_metrics = {
        "accuracy": accuracy_score(
            y_test,
            final_predictions,
        ),
        "precision": precision_score(
            y_test,
            final_predictions,
            zero_division=0,
        ),
        "recall": recall_score(
            y_test,
            final_predictions,
            zero_division=0,
        ),
        "f1_score": f1_score(
            y_test,
            final_predictions,
            zero_division=0,
        ),
    }

    metrics = {
        "baseline_models": baseline_results.to_dict(
            orient="records"
        ),
        "tuned_xgboost": tuned_results.to_dict(
            orient="records"
        ),
        "selected_threshold": XGBOOST_THRESHOLD,
        "threshold_results": threshold_results.to_dict(
            orient="records"
        ),
        "final_model_metrics": final_metrics,
    }

    print("Saving metrics...")

    save_json(metrics)

    print("Generating visualizations...")

    plot_model_comparison(
        baseline_results,
    )

    plot_confusion_matrix(
        tuned_xgb,
        X_test_processed,
        y_test,
    )

    plot_roc_curve(
        tuned_xgb,
        X_test_processed,
        y_test,
    )

    plot_precision_recall_curve(
        tuned_xgb,
        X_test_processed,
        y_test,
    )

    plot_threshold_optimization(
        threshold_results,
    )

    plot_feature_importance(
        tuned_xgb,
        preprocessor,
    )

    print("\nReporting completed successfully.")


if __name__ == "__main__":
    main()