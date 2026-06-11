# 🚗 TUBES DKA — Fuzzy Logic: Estimasi Harga Mobil Bekas

**Mata Kuliah:** Desain & Kecerdasan Artifisial (DKA)

---

## 📁 Struktur File

```
TES TUBES/
├── fuzzy_logic_car_price.ipynb  ← Notebook utama (analisis lengkap)
├── fuzzy_core.py                ← Modul inti fuzzy (dipakai semua file)
├── app_streamlit.py             ← BONUS 1: Web App Streamlit (max +5)
├── fuzzy_ml.py                  ← BONUS 2: Fuzzy + Machine Learning (max +10)
├── fuzzy_dl.py                  ← BONUS 3: Fuzzy + Deep Learning (max +20)
├── Car details v3.csv           ← Dataset mobil bekas India
└── README_BONUS.md              ← Panduan ini
```

---

## 🔧 Instalasi Dependensi

```bash
pip install numpy pandas matplotlib scikit-learn streamlit tensorflow
```

---

## 🎯 Desain Variabel Linguistik (5 Input + 1 Output)

Konsisten di seluruh file (notebook + semua bonus):

| No | Variabel | Tipe | Himpunan Fuzzy | Range |
|----|----------|------|----------------|-------|
| 1 | **Year** (Tahun Produksi) | Input | Lama, Menengah, Baru | 1990–2020 |
| 2 | **Km Driven** (Jarak Tempuh) | Input | Rendah, Sedang, Tinggi | 0–200.000 km |
| 3 | **Mileage** (Efisiensi BBM) | Input | Boros, Normal, Irit | 0–40 km/L |
| 4 | **Engine** (Kapasitas Mesin) | Input | Kecil, Menengah, Besar | 600–3600 CC |
| 5 | **Max Power** (Tenaga Maks.) | Input | Lemah, Sedang, Kuat | 40–250 bhp |
| 6 | **Selling Price** (Harga Jual) | Output | Sangat_Murah, Murah, Menengah, Mahal, Sangat_Mahal | 50k–2.5M Rupee |

**Fungsi Keanggotaan:** trimf (segitiga) dan trapmf (trapesium) — implementasi FROM SCRATCH

**Rule Base:** 25 aturan IF-THEN (memenuhi syarat minimal 15)

---

## 📓 Notebook Utama (`fuzzy_logic_car_price.ipynb`)

Berisi analisis lengkap:
1. Import & Load Data
2. Preprocessing Data
3. Desain Variabel Linguistik & Fungsi Keanggotaan (from scratch)
4. Visualisasi Fungsi Keanggotaan (5 input + 1 output)
5. Rule Base (25 rules + tabel)
6. Proses Fuzzifikasi
7. Implementasi Fuzzy Mamdani (Inferensi + Defuzzifikasi Centroid)
8. Implementasi Fuzzy Sugeno (Inferensi + Defuzzifikasi Weighted Average)
9. Visualisasi Proses Inferensi (Mamdani area + Sugeno bar chart)
10. Evaluasi pada Dataset (MAE, MSE, RMSE)
11. Perbandingan Mamdani vs Sugeno (chart + tabel metrik)
12. Analisis & Interpretasi (kelebihan/kekurangan)

---

## 🏃 Cara Menjalankan

### BONUS 1 — Streamlit Web App (+5)
```bash
cd "c:\bred\DKA\TES TUBES"
streamlit run app_streamlit.py
```
Buka browser → `http://localhost:8501`

**Fitur Aplikasi:**
- 🎛️ Slider interaktif untuk 5 variabel input
- 💰 Metric cards hasil Mamdani, Sugeno, dan rata-rata
- 📊 Tab 1: Visualisasi semua fungsi keanggotaan input + output
- 🔥 Tab 2: Proses inferensi Mamdani + firing strength Sugeno
- 📋 Tab 3: Tabel lengkap derajat keanggotaan (fuzzifikasi)

---

### BONUS 2 — Fuzzy + Machine Learning (+10)
```bash
cd "c:\bred\DKA\TES TUBES"
python fuzzy_ml.py
```

**Strategi Integrasi (Fuzzy ≠ digantikan ML):**
```
INPUT (5 variabel) → FUZZY ENGINE (Mamdani+Sugeno)
         ↓
22 Fitur Gabungan:
  • 5 raw features
  • 15 membership degrees (dari fuzzifikasi)
  • 2 fuzzy output (Mamdani + Sugeno)
         ↓
MACHINE LEARNING (Random Forest / Gradient Boosting)
         ↓
Harga prediksi akhir (ML sebagai KOREKTOR, bukan pengganti fuzzy)
```

**Output:** `fuzzy_ml_result.png` — grafik 4-panel + ringkasan metrik

---

### BONUS 3 — Fuzzy + Deep Learning (+20)
```bash
cd "c:\bred\DKA\TES TUBES"
python fuzzy_dl.py
```

**Strategi Integrasi (Fuzzy ≠ digantikan DL):**
```
INPUT (5 variabel) → FUZZY ENGINE (Mamdani+Sugeno)
         ↓
22 Fitur Gabungan → Dual-Branch MLP (Keras)
  ├─ Branch A: raw features  → Dense(32)
  ├─ Branch B: fuzzy features → Dense(64→32)
  └─ Merge → Dense(128) → Residual Block (Skip Connection)
         ↓
ENSEMBLE: 30% Fuzzy_Mamdani + 70% DL_Output
```

**Output:** `fuzzy_dl_result.png` — grafik 6-panel + model tersimpan

---

## 📐 Alasan Fuzzy Tidak Digantikan oleh ML/DL

| Aspek | Fuzzy Logic | ML / DL |
|-------|-------------|---------|
| **Peran** | Inferensi linguistik + hasilkan fitur semantik | Pelajari pola koreksi dari data |
| **Input** | Nilai crisp dari mobil | Fitur fuzzy + raw |
| **Output** | Prediksi Mamdani/Sugeno | Koreksi/penyempurnaan |
| **Interpretabilitas** | ✅ Tinggi (rule base terbaca manusia) | ❌ Black box |
| **Pengetahuan pakar** | ✅ Tersimpan di 25 rule | ❌ Tidak ada |

> **ML/DL berperan sebagai PENYEMPURNA di atas sistem fuzzy, bukan pengganti.**

---

## 📊 Metrik Evaluasi

Semua file mengukur:
- **MAE** — Mean Absolute Error
- **MSE** — Mean Squared Error
- **RMSE** — Root Mean Squared Error
- **MAPE** — Mean Absolute Percentage Error (pada bonus ML/DL)

---

## 🔄 Alur Data Lengkap

```
Car details v3.csv
        ↓
Preprocessing (extract numerik, drop NaN, remove outliers)
        ↓
fuzzy_core.py → predict_mamdani() + predict_sugeno() + get_fuzzy_features()
        ↓
┌─────────────────────────────────────────────────────┐
│ fuzzy_logic_car_price.ipynb → Analisis utama         │
│ app_streamlit.py            → Bonus 1: Web interaktif│
│ fuzzy_ml.py                 → Bonus 2: Fuzzy + ML    │
│ fuzzy_dl.py                 → Bonus 3: Fuzzy + DL    │
└─────────────────────────────────────────────────────┘
```
