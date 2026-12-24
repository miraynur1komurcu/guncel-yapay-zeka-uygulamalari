"""Veri kümesi yükleme ve doğrulama yardımcıları."""

from pathlib import Path
from typing import Tuple

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

DATASET_SPECS = {
    "iris": {
        "filename": "G01_Iris_Cicekleri.csv",
        "target": "species",
        "task": "classification",
        "title": "Iris Çiçek Türleri",
    },
    "wine": {
        "filename": "G02_Kimyasal_Olcumler.csv",
        "target": "wine_class",
        "task": "classification",
        "title": "Şarap Kimyasal Ölçümleri",
    },
    "diabetes": {
        "filename": "G03_Diyabet_Ilerleme_Verisi.csv",
        "target": "progression_score",
        "task": "regression",
        "title": "Diyabet İlerleme Skoru",
    },
}


def load_dataset(name: str, data_dir: Path | None = None) -> Tuple[pd.DataFrame, pd.Series, dict]:
    """Belirtilen veri kümesini yükler, şemasını doğrular ve (X, y, meta) döndürür."""
    if name not in DATASET_SPECS:
        valid = ", ".join(DATASET_SPECS.keys())
        raise ValueError(f"Bilinmeyen veri kümesi: {name!r}. Geçerli seçenekler: {valid}")

    spec = DATASET_SPECS[name]
    path = (data_dir or DATA_DIR) / spec["filename"]
    if not path.exists():
        raise FileNotFoundError(f"Veri dosyası bulunamadı: {path}")

    df = pd.read_csv(path, encoding="utf-8-sig")
    target_col = spec["target"]
    if target_col not in df.columns:
        raise KeyError(f"Hedef sütun bulunamadı: {target_col!r} ({path.name})")

    missing_count = int(df.isna().sum().sum())
    X = df.drop(columns=[target_col])
    y = df[target_col]

    meta = {
        "name": name,
        "title": spec["title"],
        "filename": spec["filename"],
        "target": target_col,
        "task": spec["task"],
        "shape": list(df.shape),
        "missing_values": missing_count,
    }
    if spec["task"] == "classification":
        meta["class_distribution"] = {int(k): int(v) for k, v in y.value_counts().sort_index().items()}
    else:
        meta["target_summary"] = {
            "min": round(float(y.min()), 2),
            "max": round(float(y.max()), 2),
            "mean": round(float(y.mean()), 2),
        }

    return X, y, meta
