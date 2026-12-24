"""Güncel Yapay Zeka Uygulamaları — 3 veri kümesinde 9 model çalıştırma betiği.

Kullanım:
    python -m src.train
    python -m src.train --save-models
"""

import argparse
import json
from pathlib import Path

import joblib
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.data_loader import PROJECT_ROOT, load_dataset
from src.evaluate import evaluate_classification, evaluate_regression
from src.visualize import plot_classification_results, plot_regression_results


def build_models() -> dict:
    return {
        "iris": {
            "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
            "KNN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
            "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42),
        },
        "wine": {
            "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
            "SVM (RBF)": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, random_state=42)),
            "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42),
        },
        "diabetes": {
            "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
            "RandomForestRegressor": RandomForestRegressor(n_estimators=300, random_state=42),
            "GradientBoostingRegressor": GradientBoostingRegressor(random_state=42),
        },
    }


def run_all(save_models: bool = False) -> dict:
    reports_dir = PROJECT_ROOT / "reports"
    figures_dir = reports_dir / "figures"
    models_dir = PROJECT_ROOT / "models"
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    if save_models:
        models_dir.mkdir(parents=True, exist_ok=True)

    model_suites = build_models()
    figure_names = {
        "iris": "iris_model_comparison.png",
        "wine": "wine_model_comparison.png",
        "diabetes": "diabetes_regression.png",
    }

    summary = {"project": "Güncel Yapay Zeka Uygulamaları", "datasets": {}}

    for key in ("iris", "wine", "diabetes"):
        X, y, meta = load_dataset(key)
        models = model_suites[key]
        print(f"\n=== {meta['title']} ({meta['filename']}) ===")
        print(f"Boyut: {tuple(meta['shape'])} | Eksik değer: {meta['missing_values']}")

        if meta["task"] == "classification":
            results_df, artifacts = evaluate_classification(models, X, y)
            plot_classification_results(
                title=meta["title"],
                results_df=results_df,
                cm=artifacts["confusion_matrix"],
                labels=artifacts["labels"],
                best_model=artifacts["best_model"],
                output_path=figures_dir / figure_names[key],
            )
        else:
            results_df, artifacts = evaluate_regression(models, X, y)
            plot_regression_results(
                title=meta["title"],
                results_df=results_df,
                y_test=artifacts["y_test"],
                y_pred=artifacts["y_pred_best"],
                best_model=artifacts["best_model"],
                output_path=figures_dir / figure_names[key],
            )

        print(results_df.to_string(index=False))
        print(f"En iyi test modeli: {artifacts['best_model']}")

        if save_models:
            best_estimator = artifacts["fitted_models"][artifacts["best_model"]]
            joblib.dump(best_estimator, models_dir / f"{key}_best_model.joblib")

        summary["datasets"][key] = {
            "meta": meta,
            "best_model": artifacts["best_model"],
            "results": results_df.to_dict(orient="records"),
            "figure": f"reports/figures/{figure_names[key]}",
        }

    metrics_path = reports_dir / "metrics_summary.json"
    metrics_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSonuç özeti kaydedildi: {metrics_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Güncel Yapay Zeka Uygulamaları model eğitim hattı")
    parser.add_argument("--save-models", action="store_true", help="En iyi modelleri models/ altına kaydeder.")
    args = parser.parse_args()
    run_all(save_models=args.save_models)


if __name__ == "__main__":
    main()
