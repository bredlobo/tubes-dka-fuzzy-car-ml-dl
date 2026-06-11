"""
fuzzy_ml.py  ─  BONUS 2: Integrasi Fuzzy Logic + Machine Learning
===================================================================
Strategi integrasi (Fuzzy TIDAK digantikan ML):
  ┌─────────────────────────────────────────────────────────────┐
  │  INPUT (5 fitur asli)                                       │
  │       ↓                                                     │
  │  FUZZY ENGINE (Mamdani/Sugeno)                              │
  │       ↓                                                     │
  │  15 fitur keanggotaan + 2 prediksi fuzzy + 5 input asli    │
  │       ↓                                                     │
  │  MACHINE LEARNING (Random Forest / Gradient Boosting)       │
  │       ↓                                                     │
  │  Harga prediksi akhir (koreksi berbasis data)               │
  └─────────────────────────────────────────────────────────────┘

Jalankan:
    python fuzzy_ml.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings, sys, os
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fuzzy_core import (
    predict_mamdani, predict_sugeno, get_fuzzy_features
)

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline

# ─────────────────────────────────────────────────────────────
#  1. LOAD & PREPROCESSING DATA
# ─────────────────────────────────────────────────────────────
print("=" * 65)
print("  BONUS 2: Integrasi Fuzzy Logic + Machine Learning")
print("=" * 65)

try:
    df_raw = pd.read_csv('Car_details_v3.csv')
except FileNotFoundError:
    # Jika file tidak ada, buat data sintetis untuk demo
    print("[INFO] File CSV tidak ditemukan. Menggunakan data sintetis untuk demo.")
    np.random.seed(42)
    n = 600
    df_raw = pd.DataFrame({
        'year':          np.random.randint(1998, 2020, n),
        'km_driven':     np.random.randint(5000, 195000, n),
        'mileage':       np.random.uniform(8, 35, n),
        'engine':        np.random.uniform(650, 3500, n),
        'max_power':     np.random.uniform(45, 240, n),
        'selling_price': np.random.uniform(15200000, 456000000, n),
    })

df = df_raw.copy()
# Ekstrak numerik jika masih string
for col in ['mileage', 'engine', 'max_power']:
    df[col] = pd.to_numeric(df[col].astype(str).str.extract(r'([\d.]+)')[0], errors='coerce')

df = df[['year', 'km_driven', 'mileage', 'engine', 'max_power', 'selling_price']].dropna()
df['selling_price'] = df['selling_price'] * 190
for col in ['km_driven', 'selling_price', 'max_power']:
    q99 = df[col].quantile(0.99)
    df  = df[df[col] <= q99]
df = df.reset_index(drop=True)
print(f"\nData siap: {df.shape[0]} baris")

# ─────────────────────────────────────────────────────────────
#  2. BUAT FITUR GABUNGAN (Fuzzy + Raw)
# ─────────────────────────────────────────────────────────────
print("\n[STEP 1] Menghitung fuzzy features (dapat memakan beberapa menit)...")

# Gunakan sampel 500 agar cepat (bisa dinaikkan ke len(df))
SAMPLE_SIZE = min(500, len(df))
df_s = df.sample(SAMPLE_SIZE, random_state=42).reset_index(drop=True)

rows_features = []
y_true        = []
y_mamdani     = []
y_sugeno      = []

for i in range(len(df_s)):
    row = df_s.iloc[i]
    yr, km, ml, en, pw = row['year'], row['km_driven'], row['mileage'], row['engine'], row['max_power']

    # Fuzzy predictions
    pm, _, _, _ = predict_mamdani(yr, km, ml, en, pw)
    ps, _, _    = predict_sugeno (yr, km, ml, en, pw)

    # 15 derajat keanggotaan (dari fuzzy_core)
    fz_feats = get_fuzzy_features(yr, km, ml, en, pw)  # shape (15,)

    # Gabungkan: 5 raw + 15 fuzzy membership + 2 fuzzy output = 22 fitur
    combined = np.concatenate([[yr, km, ml, en, pw], fz_feats, [pm, ps]])
    rows_features.append(combined)
    y_true.append(row['selling_price'])
    y_mamdani.append(pm)
    y_sugeno.append(ps)
    if (i + 1) % 100 == 0:
        print(f"   {i+1}/{len(df_s)} selesai")

X = np.array(rows_features)
y = np.array(y_true)

# Nama kolom untuk interpretasi
col_names = (
    ['year_raw','km_raw','mileage_raw','engine_raw','power_raw']
    + ['mu_year_Lama','mu_year_Menengah','mu_year_Baru',
       'mu_km_Rendah','mu_km_Sedang','mu_km_Tinggi',
       'mu_mileage_Boros','mu_mileage_Normal','mu_mileage_Irit',
       'mu_engine_Kecil','mu_engine_Menengah','mu_engine_Besar',
       'mu_power_Lemah','mu_power_Sedang','mu_power_Kuat']
    + ['fuzzy_mamdani_output', 'fuzzy_sugeno_output']
)
print(f"\nDimensi fitur: {X.shape}  (sampel × 22 fitur gabungan)")

# ─────────────────────────────────────────────────────────────
#  3. SPLIT TRAIN/TEST
# ─────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# ─────────────────────────────────────────────────────────────
#  4. TRAINING MODEL ML
# ─────────────────────────────────────────────────────────────
print("\n[STEP 2] Training Machine Learning models...")

models = {
    'Random Forest'       : RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    'Gradient Boosting'   : GradientBoostingRegressor(n_estimators=200, learning_rate=0.05,
                                                       max_depth=4, random_state=42),
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mape = np.mean(np.abs((y_test - y_pred) / np.clip(y_test, 1, None))) * 100
    results[name] = {'model': model, 'y_pred': y_pred, 'MAE': mae, 'RMSE': rmse, 'MAPE': mape}
    print(f"   [{name}]  MAE=Rp{mae:,.0f}  RMSE=Rp{rmse:,.0f}  MAPE={mape:.2f}%")

# Baseline: hanya fuzzy mamdani
y_mand_test = X_test[:, -2]  # kolom fuzzy_mamdani_output
mae_mand_only  = mean_absolute_error(y_test, y_mand_test)
mape_mand_only = np.mean(np.abs((y_test - y_mand_test) / np.clip(y_test, 1, None))) * 100

# ─────────────────────────────────────────────────────────────
#  5. FEATURE IMPORTANCE
# ─────────────────────────────────────────────────────────────
rf_model = results['Random Forest']['model']
importances = rf_model.feature_importances_
fi_df = pd.DataFrame({'Fitur': col_names, 'Importance': importances})
fi_df = fi_df.sort_values('Importance', ascending=False).reset_index(drop=True)

# ─────────────────────────────────────────────────────────────
#  6. VISUALISASI
# ─────────────────────────────────────────────────────────────
print("\n[STEP 3] Membuat visualisasi...")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Bonus 2: Integrasi Fuzzy Logic + Machine Learning\nEstimasi Harga Mobil Bekas',
             fontsize=14, fontweight='bold')

n_plot = min(80, len(y_test))
x_idx  = range(n_plot)

# Panel 1: Prediksi vs Aktual
ax = axes[0, 0]
ax.plot(x_idx, y_test[:n_plot]/1e6,   color='#2C3E50', lw=2,   label='Aktual')
ax.plot(x_idx, results['Random Forest']['y_pred'][:n_plot]/1e6,
        color='#E74C3C', lw=1.5, linestyle='--', label='RF (Fuzzy+ML)')
ax.plot(x_idx, results['Gradient Boosting']['y_pred'][:n_plot]/1e6,
        color='#3498DB', lw=1.5, linestyle=':', label='GB (Fuzzy+ML)')
ax.plot(x_idx, y_mand_test[:n_plot]/1e6,
        color='#95A5A6', lw=1, linestyle='-.', label='Hanya Mamdani')
ax.set_title('Prediksi vs Aktual (80 sampel test)', fontweight='bold')
ax.set_xlabel('Index')
ax.set_ylabel('Harga (Juta Rupiah)')
ax.legend(fontsize=8)
ax.grid(True, linestyle='--', alpha=0.4)
ax.set_facecolor('#FAFAFA')

# Panel 2: Scatter
ax = axes[0, 1]
ax.scatter(y_test/1e6, results['Random Forest']['y_pred']/1e6,
           alpha=0.4, color='#E74C3C', s=20, label='Random Forest')
ax.scatter(y_test/1e6, results['Gradient Boosting']['y_pred']/1e6,
           alpha=0.4, color='#3498DB', s=20, label='Gradient Boosting')
mn, mx = y_test.min()/1e6, y_test.max()/1e6
ax.plot([mn, mx], [mn, mx], 'k--', lw=1.5, label='Ideal')
ax.set_title('Scatter: Aktual vs Prediksi', fontweight='bold')
ax.set_xlabel('Aktual (Juta Rupiah)')
ax.set_ylabel('Prediksi (Juta Rupiah)')
ax.legend(fontsize=9)
ax.grid(True, linestyle='--', alpha=0.4)
ax.set_facecolor('#FAFAFA')

# Panel 3: Feature Importance (top 10)
ax = axes[1, 0]
top10 = fi_df.head(10)
colors_bar = ['#E74C3C' if 'fuzzy' in f else '#3498DB' for f in top10['Fitur']]
ax.barh(top10['Fitur'][::-1], top10['Importance'][::-1], color=colors_bar[::-1], alpha=0.8)
ax.set_title('Top 10 Feature Importance (Random Forest)', fontweight='bold')
ax.set_xlabel('Importance')
ax.grid(True, axis='x', linestyle='--', alpha=0.4)
ax.set_facecolor('#FAFAFA')
red_patch  = mpatches.Patch(color='#E74C3C', label='Fitur Fuzzy')
blue_patch = mpatches.Patch(color='#3498DB', label='Fitur Raw')
ax.legend(handles=[red_patch, blue_patch], fontsize=9)

# Panel 4: Perbandingan Metrik
ax = axes[1, 1]
methods = ['Hanya\nMamdani', 'RF\n(Fuzzy+ML)', 'GB\n(Fuzzy+ML)']
maes    = [mae_mand_only/1e6,
           results['Random Forest']['MAE']/1e6,
           results['Gradient Boosting']['MAE']/1e6]
colors_m = ['#95A5A6', '#E74C3C', '#3498DB']
bars = ax.bar(methods, maes, color=colors_m, alpha=0.85, width=0.5)
for bar, val in zip(bars, maes):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f'{val:.3f}M', ha='center', va='bottom', fontsize=10, fontweight='bold')
ax.set_title('Perbandingan MAE (Juta Rupiah)', fontweight='bold')
ax.set_ylabel('MAE (Juta Rupiah)')
ax.grid(True, axis='y', linestyle='--', alpha=0.4)
ax.set_facecolor('#FAFAFA')

plt.tight_layout()
plt.savefig('fuzzy_ml_result.png', dpi=120, bbox_inches='tight')
plt.show()
print("Plot tersimpan: fuzzy_ml_result.png")

# ─────────────────────────────────────────────────────────────
#  7. RINGKASAN
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  RINGKASAN HASIL INTEGRASI FUZZY + ML")
print("=" * 65)
print(f"\nBaseline (Hanya Fuzzy Mamdani):")
print(f"   MAE  = Rp {mae_mand_only:,.0f}  |  MAPE = {mape_mand_only:.2f}%")
print()
for name, res in results.items():
    imp_mae  = (mae_mand_only - res['MAE']) / mae_mand_only * 100
    imp_mape = (mape_mand_only - res['MAPE']) / mape_mand_only * 100
    print(f"{name} (Fuzzy+ML):")
    print(f"   MAE  = Rp {res['MAE']:,.0f}  |  MAPE = {res['MAPE']:.2f}%")
    print(f"   Peningkatan MAE  = {imp_mae:+.1f}%")
    print(f"   Peningkatan MAPE = {imp_mape:+.1f}%")
    print()

print("PERAN FUZZY LOGIC dalam integrasi ini:")
print("  [OK] Fuzzy TETAP berjalan sebagai mesin inferensi utama")
print("  [OK] 15 derajat keanggotaan dipakai sebagai fitur tambahan")
print("  [OK] Prediksi fuzzy (Mamdani & Sugeno) dipakai sebagai fitur ML")
print("  [OK] ML hanya berperan sebagai KOREKTOR / PENYEMPURNA")
print("=" * 65)

if __name__ == "__main__":
    pass
