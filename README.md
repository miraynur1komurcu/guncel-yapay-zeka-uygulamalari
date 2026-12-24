# Güncel Yapay Zeka Uygulamaları Ödevi

Sakarya Uygulamalı Bilimler Üniversitesi — Bilişim Teknolojileri Meslek Yüksekokulu  
**Program:** Yapay Zeka Operatörlüğü  
**Öğrenci:** Miraynur Kömürcü (25370701006)  
**Danışman:** Gökhan Dilek  
**Dönem:** 2026 - 2027 | Güz

## İçerik

- `Güncel_Yapay_Zeka Uygulamaları.pdf` — Proje raporu (metodoloji, model karşılaştırmaları ve sonuç yorumları)
- `Untitled2.ipynb` — Google Colab / Jupyter Notebook Python kodları ve çıktıları

## Kullanılan Veri Kümeleri ve Modeller

Üç farklı veri kümesi üzerinde (%80 eğitim / %20 test, `random_state=42`) toplam 9 makine öğrenmesi modeli eğitilmiş ve değerlendirilmiştir:

1. **Iris Çiçek Türleri (`G01_Iris_Cicekleri.csv` — Sınıflandırma):** Logistic Regression, KNN (k=5), Random Forest
2. **Şarap Kimyasal Ölçümleri (`G02_Kimyasal_Olcumler.csv` — Sınıflandırma):** Logistic Regression, SVM (RBF), Random Forest
3. **Diyabet İlerleme Skoru (`G03_Diyabet_Ilerleme_Verisi.csv` — Regresyon):** Ridge Regression, Random Forest Regressor, Gradient Boosting Regressor
