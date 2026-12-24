# Güncel Yapay Zeka Uygulamaları — Makine Öğrenmesi Model Karşılaştırması

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20Pipeline-orange)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

Sakarya Uygulamalı Bilimler Üniversitesi — **Bilişim Teknolojileri Meslek Yüksekokulu**  
**Program:** Yapay Zeka Operatörlüğü  
**Öğrenci:** Miraynur Kömürcü (25370701006)  
**Danışman:** Gökhan Dilek  
**Dönem:** 2026 - 2027 | Güz

---

## Proje Hakkında

Bu proje, üç farklı veri kümesi üzerinde **2 sınıflandırma** ve **1 regresyon** problemi için toplam **9 makine öğrenmesi modelini** uçtan uca eğiten, değerlendiren, **5-katlı çapraz doğrulama (5-Fold CV)** ile karşılaştıran ve görselleştiren modüler bir Python uygulamasıdır.

- **Tekrarlanabilir eğitim hattı:** `%80 / %20` eğitim-test ayrımı (`random_state=42`), sınıflandırmada `stratify=y`
- **Veri sızıntısız ölçekleme:** `Pipeline` içinde `StandardScaler`
- **Ek doğrulama:** Tüm modellerde `5-Fold CV` ortalama ± standart sapma skorları
- **Otomatik çıktılar:** `reports/metrics_summary.json` ve `reports/figures/*.png`
- **Birim testleri:** `unittest` ile veri bütünlüğü ve skor eşik kontrolleri

---

## Proje Yapısı

```text
guncel-yapay-zeka-uygulamalari/
├── data/
│   ├── G01_Iris_Cicekleri.csv
│   ├── G02_Kimyasal_Olcumler.csv
│   └── G03_Diyabet_Ilerleme_Verisi.csv
├── notebooks/
│   └── guncel_yapay_zeka_analizi.ipynb
├── reports/
│   ├── Güncel_Yapay_Zeka Uygulamaları.pdf
│   ├── metrics_summary.json
│   └── figures/
│       ├── iris_model_comparison.png
│       ├── wine_model_comparison.png
│       └── diabetes_regression.png
├── src/
│   ├── __init__.py
│   ├── data_loader.py     # Veri yükleme ve şema doğrulama
│   ├── evaluate.py        # Hold-out ve 5-Fold CV değerlendirme
│   ├── train.py           # CLI eğitim hattı
│   └── visualize.py       # Karşılaştırma ve hata grafikleri
├── tests/
│   └── test_pipeline.py   # Birim testleri
├── .gitignore
├── LICENSE
├── requirements.txt
└── README.md
```

---

## Kurulum ve Çalıştırma

```bash
git clone https://github.com/miraynur1komurcu/guncel-yapay-zeka-uygulamalari.git
cd guncel-yapay-zeka-uygulamalari

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Tüm Modelleri Eğit, Grafikleri ve Raporu Üret

```bash
python -m src.train
```

En iyi modelleri `models/` klasörüne `.joblib` olarak kaydetmek için:

```bash
python -m src.train --save-models
```

### Testleri Çalıştır

```bash
python -m unittest discover -s tests -v
```

---

## Sonuçlar

### 1. Iris Çiçek Türleri (`G01_Iris_Cicekleri.csv` — Sınıflandırma)
`150 × 5`, eksik değer: `0`, sınıf dağılımı: `{0: 50, 1: 50, 2: 50}`

| Model | Accuracy | Macro F1 | 5-Fold CV Macro F1 |
| --- | ---: | ---: | ---: |
| **LogisticRegression** | **0.9333** | **0.9333** | 0.9532 ± 0.0453 |
| KNN (k=5) | 0.9333 | 0.9327 | **0.9733 ± 0.0250** |
| RandomForest | 0.9000 | 0.8997 | 0.9598 ± 0.0390 |

![Iris Model Karşılaştırması](reports/figures/iris_model_comparison.png)

### 2. Şarap Kimyasal Ölçümleri (`G02_Kimyasal_Olcumler.csv` — Sınıflandırma)
`178 × 14`, eksik değer: `0`, sınıf dağılımı: `{0: 59, 1: 71, 2: 48}`

| Model | Accuracy | Macro F1 | 5-Fold CV Macro F1 |
| --- | ---: | ---: | ---: |
| **RandomForest** | **1.0000** | **1.0000** | 0.9784 ± 0.0196 |
| SVM (RBF) | 0.9722 | 0.9710 | **0.9834 ± 0.0219** |
| LogisticRegression | 0.9722 | 0.9710 | 0.9829 ± 0.0140 |

![Şarap Model Karşılaştırması](reports/figures/wine_model_comparison.png)

### 3. Diyabet İlerleme Skoru (`G03_Diyabet_Ilerleme_Verisi.csv` — Regresyon)
`442 × 11`, eksik değer: `0`, hedef özet: `min 25, max 346, ort 152.13`

| Model | MAE | RMSE | R² | 5-Fold CV R² |
| --- | ---: | ---: | ---: | ---: |
| **Ridge** | **42.81** | 53.78 | 0.4541 | **0.4791 ± 0.0834** |
| GradientBoostingRegressor | 44.53 | **53.73** | **0.4550** | 0.4179 ± 0.0878 |
| RandomForestRegressor | 44.58 | 54.76 | 0.4341 | 0.4272 ± 0.0946 |

> *Not:* `Ridge`, 5-katlı çapraz doğrulamada en yüksek ve en dengeli genelleme skorunu (`0.4791 ± 0.0834`) vermektedir. `scikit-learn 1.10.0` sürümünde tekil test bölmesinde `GradientBoostingRegressor` (`R² = 0.4550`, `RMSE = 53.73`) ile `Ridge` (`R² = 0.4541`, `RMSE = 53.78`) başa baş sonuç üretmiştir.

![Diyabet Regresyon Sonuçları](reports/figures/diabetes_regression.png)

---

## Rapor ve Defter

- PDF Proje Raporu: [`reports/Güncel_Yapay_Zeka Uygulamaları.pdf`](reports/G%C3%BCncel_Yapay_Zeka%20Uygulamalar%C4%B1.pdf)
- Jupyter/Colab Defteri: [`notebooks/guncel_yapay_zeka_analizi.ipynb`](notebooks/guncel_yapay_zeka_analizi.ipynb)
- Makine Okunabilir Metrikler: [`reports/metrics_summary.json`](reports/metrics_summary.json)

## Lisans

Bu proje [MIT Lisansı](LICENSE) altında lisanslanmıştır.
