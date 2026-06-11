"""
fuzzy_dl.py  ─  BONUS 3: Integrasi Fuzzy Logic + Deep Learning
===============================================================
Strategi integrasi (Fuzzy TIDAK digantikan DL):

  ┌──────────────────────────────────────────────────────────────┐
  │  INPUT (5 fitur asli)                                        │
  │       ↓                                                      │
  │  FUZZY ENGINE (Mamdani + Sugeno)                             │
  │       ↓                                                      │
  │  15 membership features + 2 fuzzy outputs + 5 raw features  │
  │       ├─────────── Branch A: Fuzzy Output langsung           │
  │       └─────────── Branch B: Fitur gabungan -> DEEP LEARNING  │
  │                                    ↓                         │
  │              MLP / LSTM-like MLP (error correction)          │
  │                                    ↓                         │
  │  Ensemble: α × Fuzzy + (1-α) × DL Correction                │
  │                        ↓                                     │
  │              Harga prediksi akhir                            │
  └──────────────────────────────────────────────────────────────┘

Jalankan:
    python fuzzy_dl.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings, sys, os
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fuzzy_core import (
    predict_mamdani, predict_sugeno, get_fuzzy_features
)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers, callbacks
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

tf.random.set_seed(42)
np.random.seed(42)

# ─────────────────────────────────────────────────────────────
#  1. LOAD & PREPROCESSING DATA
# ─────────────────────────────────────────────────────────────
print("=" * 65)
print("  BONUS 3: Integrasi Fuzzy Logic + Deep Learning")
print("=" * 65)

try:
    df_raw = pd.read_csv('Car_details_v3.csv')
    print(f"Dataset dimuat: {df_raw.shape}")
except FileNotFoundError:
    print("[INFO] File CSV tidak ditemukan. Menggunakan data sintetis.")
    np.random.seed(42)
    n = 800
    df_raw = pd.DataFrame({
        'year':          np.random.randint(1998, 2020, n),
        'km_driven':     np.random.randint(5000, 195000, n),
        'mileage':       np.random.uniform(8, 35, n),
        'engine':        np.random.uniform(650, 3500, n),
        'max_power':     np.random.uniform(45, 240, n),
        'selling_price': np.random.uniform(15200000, 456000000, n),
    })

df = df_raw.copy()
for col in ['mileage', 'engine', 'max_power']:
    df[col] = pd.to_numeric(df[col].astype(str).str.extract(r'([\d.]+)')[0], errors='coerce')

df = df[['year', 'km_driven', 'mileage', 'engine', 'max_power', 'selling_price']].dropna()
df['selling_price'] = df['selling_price'] * 190
for col in ['km_driven', 'selling_price', 'max_power']:
    q99 = df[col].quantile(0.99)
    df  = df[df[col] <= q99]
df = df.reset_index(drop=True)
print(f"Data setelah preprocessing: {df.shape[0]} baris\n")

# ─────────────────────────────────────────────────────────────
#  2. HITUNG FITUR FUZZY UNTUK SELURUH DATASET
# ─────────────────────────────────────────────────────────────
SAMPLE_SIZE = min(600, len(df))
df_s = df.sample(SAMPLE_SIZE, random_state=42).reset_index(drop=True)

print("[STEP 1] Menghitung fuzzy features...")
X_raw     = []
X_fuzzy   = []
y_true    = []
y_mamdani = []
y_sugeno  = []

for i in range(len(df_s)):
    row = df_s.iloc[i]
    yr, km, ml, en, pw = row['year'], row['km_driven'], row['mileage'], row['engine'], row['max_power']

    pm, _, _, _ = predict_mamdani(yr, km, ml, en, pw)
    ps, _, _    = predict_sugeno (yr, km, ml, en, pw)
    fz_feats    = get_fuzzy_features(yr, km, ml, en, pw)

    X_raw.append([yr, km, ml, en, pw])
    X_fuzzy.append(np.concatenate([[yr, km, ml, en, pw], fz_feats, [pm, ps]]))
    y_true.append(row['selling_price'])
    y_mamdani.append(pm)
    y_sugeno.append(ps)
    if (i + 1) % 150 == 0:
        print(f"   {i+1}/{len(df_s)} selesai")

X_fuzzy   = np.array(X_fuzzy)    # 22 fitur
y_true    = np.array(y_true)
y_mamdani = np.array(y_mamdani)
y_sugeno  = np.array(y_sugeno)

print(f"Dimensi fitur gabungan: {X_fuzzy.shape}")

# ─────────────────────────────────────────────────────────────
#  3. NORMALISASI
# ─────────────────────────────────────────────────────────────
scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

X_norm = scaler_X.fit_transform(X_fuzzy)
y_norm = scaler_y.fit_transform(y_true.reshape(-1, 1)).ravel()

X_train, X_test, y_train, y_test_norm, y_train_true, y_test_true = train_test_split(
    X_norm, y_norm, y_true, test_size=0.2, random_state=42
)

# ─────────────────────────────────────────────────────────────
#  4. ARSITEKTUR DEEP LEARNING (MLP dengan Residual Connection)
# ─────────────────────────────────────────────────────────────
print("\n[STEP 2] Membangun & melatih model Deep Learning...")

def build_fuzzy_mlp(input_dim):
    """
    MLP dengan:
    - Batch Normalization
    - Dropout regularisasi
    - Residual connection (skip connection ala ResNet)
    - Fuzzy features dipisah sebagai input kedua branch
    """
    inp = keras.Input(shape=(input_dim,), name='fuzzy_combined_input')

    # Branch 1: raw features (5 pertama)
    raw_branch = layers.Lambda(lambda x: x[:, :5], name='raw_slice')(inp)
    raw_branch = layers.Dense(32, activation='relu',
                               kernel_regularizer=regularizers.l2(1e-4))(raw_branch)
    raw_branch = layers.BatchNormalization()(raw_branch)
    raw_branch = layers.Dropout(0.2)(raw_branch)

    # Branch 2: fuzzy membership + fuzzy outputs (17 kolom terakhir)
    fz_branch = layers.Lambda(lambda x: x[:, 5:], name='fuzzy_slice')(inp)
    fz_branch = layers.Dense(64, activation='relu',
                               kernel_regularizer=regularizers.l2(1e-4))(fz_branch)
    fz_branch = layers.BatchNormalization()(fz_branch)
    fz_branch = layers.Dropout(0.2)(fz_branch)
    fz_branch = layers.Dense(32, activation='relu')(fz_branch)
    fz_branch = layers.BatchNormalization()(fz_branch)

    # Gabungkan kedua branch
    merged = layers.Concatenate(name='merge_branches')([raw_branch, fz_branch])

    # Deep layers dengan skip connection
    x  = layers.Dense(128, activation='relu',
                       kernel_regularizer=regularizers.l2(1e-4))(merged)
    x  = layers.BatchNormalization()(x)
    x  = layers.Dropout(0.3)(x)

    x2 = layers.Dense(64, activation='relu')(x)
    x2 = layers.BatchNormalization()(x2)
    x2 = layers.Dropout(0.2)(x2)

    x3 = layers.Dense(64, activation='relu')(x2)
    x3 = layers.BatchNormalization()(x3)

    # Skip connection: x2 -> x3 (residual)
    skip = layers.Add(name='residual_skip')([x2, x3])
    skip = layers.Activation('relu')(skip)

    x4   = layers.Dense(32, activation='relu')(skip)
    x4   = layers.Dropout(0.1)(x4)
    out  = layers.Dense(1, activation='linear', name='price_output')(x4)

    model = keras.Model(inputs=inp, outputs=out, name='FuzzyDL_MLP')
    return model

model = build_fuzzy_mlp(X_train.shape[1])
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss='mse',
    metrics=['mae'],
)
model.summary()

# ─────────────────────────────────────────────────────────────
#  5. TRAINING
# ─────────────────────────────────────────────────────────────
early_stop  = callbacks.EarlyStopping(patience=20, restore_best_weights=True, verbose=1)
lr_schedule = callbacks.ReduceLROnPlateau(factor=0.5, patience=8, verbose=1, min_lr=1e-5)

print("\n[STEP 3] Training Deep Learning model...")
history = model.fit(
    X_train, y_train,
    validation_split=0.15,
    epochs=150,
    batch_size=32,
    callbacks=[early_stop, lr_schedule],
    verbose=1,
)

# ─────────────────────────────────────────────────────────────
#  6. EVALUASI
# ─────────────────────────────────────────────────────────────
print("\n[STEP 4] Evaluasi...")

y_pred_norm = model.predict(X_test, verbose=0).ravel()
y_pred_dl   = scaler_y.inverse_transform(y_pred_norm.reshape(-1, 1)).ravel()

# Ambil prediksi fuzzy untuk test set
# X_test masih normalized -> inverse untuk cari index fuzzy output
X_test_orig = scaler_X.inverse_transform(X_test)
y_mand_test = X_test_orig[:, -2]
y_sug_test  = X_test_orig[:, -1]

# ENSEMBLE: Fuzzy + DL (bobot 0.3 fuzzy + 0.7 DL)
ALPHA = 0.3
y_ensemble = ALPHA * y_mand_test + (1 - ALPHA) * y_pred_dl

def eval_metrics(y_true, y_pred, name):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / np.clip(y_true, 1, None))) * 100
    print(f"  [{name:30s}]  MAE=Rp{mae:>10,.0f}  RMSE=Rp{rmse:>10,.0f}  MAPE={mape:.2f}%")
    return mae, rmse, mape

print()
print("=" * 70)
print("  METRIK PERFORMA")
print("=" * 70)
m_mae,  m_rmse,  m_mape  = eval_metrics(y_test_true, y_mand_test,  "Hanya Mamdani (Baseline)")
dl_mae, dl_rmse, dl_mape = eval_metrics(y_test_true, y_pred_dl,    "Deep Learning (Fuzzy Input)")
en_mae, en_rmse, en_mape = eval_metrics(y_test_true, y_ensemble,   "Ensemble Fuzzy+DL (α=0.3)")

# ─────────────────────────────────────────────────────────────
#  7. VISUALISASI
# ─────────────────────────────────────────────────────────────
print("\n[STEP 5] Membuat visualisasi...")

fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle('Bonus 3: Integrasi Fuzzy Logic + Deep Learning\nEstimasi Harga Mobil Bekas',
             fontsize=14, fontweight='bold')

n_plot = min(80, len(y_test_true))
x_idx  = range(n_plot)

# Panel 1: Training loss curve
ax = axes[0, 0]
ax.plot(history.history['loss'],     label='Train Loss', color='#E74C3C', lw=2)
ax.plot(history.history['val_loss'], label='Val Loss',   color='#3498DB', lw=2)
ax.set_title('Learning Curve Deep Learning', fontweight='bold')
ax.set_xlabel('Epoch')
ax.set_ylabel('Loss (MSE)')
ax.legend()
ax.grid(True, linestyle='--', alpha=0.4)
ax.set_facecolor('#FAFAFA')

# Panel 2: Prediksi vs Aktual
ax = axes[0, 1]
ax.plot(x_idx, y_test_true[:n_plot]/1e6, color='#2C3E50', lw=2,   label='Aktual')
ax.plot(x_idx, y_mand_test[:n_plot]/1e6, color='#95A5A6', lw=1.2, linestyle='-.', label='Hanya Mamdani')
ax.plot(x_idx, y_pred_dl[:n_plot]/1e6,  color='#E74C3C', lw=1.5, linestyle='--', label='DL (Fuzzy+DL)')
ax.plot(x_idx, y_ensemble[:n_plot]/1e6, color='#2ECC71', lw=2,   linestyle=':',  label='Ensemble')
ax.set_title('Prediksi vs Aktual', fontweight='bold')
ax.set_xlabel('Index Test')
ax.set_ylabel('Harga (Juta Rupiah)')
ax.legend(fontsize=8)
ax.grid(True, linestyle='--', alpha=0.4)
ax.set_facecolor('#FAFAFA')

# Panel 3: Scatter
ax = axes[0, 2]
ax.scatter(y_test_true/1e6, y_pred_dl/1e6,   alpha=0.4, color='#E74C3C', s=20, label='DL')
ax.scatter(y_test_true/1e6, y_ensemble/1e6,  alpha=0.4, color='#2ECC71', s=20, label='Ensemble')
mn, mx = y_test_true.min()/1e6, y_test_true.max()/1e6
ax.plot([mn, mx], [mn, mx], 'k--', lw=1.5, label='Ideal')
ax.set_title('Scatter: Aktual vs Prediksi', fontweight='bold')
ax.set_xlabel('Aktual (Juta)')
ax.set_ylabel('Prediksi (Juta)')
ax.legend(fontsize=8)
ax.grid(True, linestyle='--', alpha=0.4)
ax.set_facecolor('#FAFAFA')

# Panel 4: Error distribution
ax = axes[1, 0]
err_mand = (y_mand_test - y_test_true) / 1e6
err_dl   = (y_pred_dl   - y_test_true) / 1e6
err_ens  = (y_ensemble  - y_test_true) / 1e6
bins = np.linspace(-1.5, 1.5, 40)
ax.hist(err_mand, bins=bins, alpha=0.5, color='#95A5A6', label='Hanya Mamdani')
ax.hist(err_dl,   bins=bins, alpha=0.5, color='#E74C3C', label='DL')
ax.hist(err_ens,  bins=bins, alpha=0.6, color='#2ECC71', label='Ensemble', linewidth=1.5)
ax.axvline(0, color='black', lw=1.5, linestyle='--')
ax.set_title('Distribusi Error (Pred − Aktual)', fontweight='bold')
ax.set_xlabel('Error (Juta Rupiah)')
ax.set_ylabel('Frekuensi')
ax.legend(fontsize=8)
ax.grid(True, linestyle='--', alpha=0.4)
ax.set_facecolor('#FAFAFA')

# Panel 5: Perbandingan MAE
ax = axes[1, 1]
methods = ['Mamdani\n(Baseline)', 'DL\n(Fuzzy+DL)', 'Ensemble\n(α=0.3)']
maes    = [m_mae/1e6, dl_mae/1e6, en_mae/1e6]
clrs    = ['#95A5A6', '#E74C3C', '#2ECC71']
bars = ax.bar(methods, maes, color=clrs, alpha=0.85, width=0.5)
for bar, val in zip(bars, maes):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
            f'{val:.3f}M', ha='center', va='bottom', fontweight='bold')
ax.set_title('Perbandingan MAE', fontweight='bold')
ax.set_ylabel('MAE (Juta Rupiah)')
ax.grid(True, axis='y', linestyle='--', alpha=0.4)
ax.set_facecolor('#FAFAFA')

# Panel 6: Arsitektur skema integrasi (teks)
ax = axes[1, 2]
ax.axis('off')
schema_text = (
    "SKEMA INTEGRASI FUZZY + DL\n"
    "─────────────────────────────\n"
    "INPUT (5 variabel raw)\n"
    "        ↓\n"
    "FUZZY ENGINE (Mamdani+Sugeno)\n"
    "        ↓\n"
    "22 Fitur Gabungan:\n"
    "  • 5 raw features\n"
    "  • 15 membership degrees\n"
    "  • 2 fuzzy predictions\n"
    "        ↓\n"
    "DEEP LEARNING (MLP + Residual)\n"
    "  Branch Raw -> Dense(32)\n"
    "  Branch Fuzzy -> Dense(64->32)\n"
    "  Merge -> Dense(128->64)\n"
    "  Skip Connection\n"
    "  Output -> price\n"
    "        ↓\n"
    "ENSEMBLE\n"
    "  α × Fuzzy + (1-α) × DL\n"
    "─────────────────────────────\n"
    "Fuzzy TIDAK digantikan DL [OK]"
)
ax.text(0.05, 0.95, schema_text, transform=ax.transAxes,
        fontsize=9, verticalalignment='top', fontfamily='monospace',
        bbox=dict(boxstyle='round', facecolor='#EBF5FB', alpha=0.8))
ax.set_title('Arsitektur Integrasi', fontweight='bold')

plt.tight_layout()
plt.savefig('fuzzy_dl_result.png', dpi=120, bbox_inches='tight')
plt.show()
print("Plot tersimpan: fuzzy_dl_result.png")

# ─────────────────────────────────────────────────────────────
#  8. SIMPAN MODEL
# ─────────────────────────────────────────────────────────────
model.save('fuzzy_dl_model.h5')
print("Model tersimpan: fuzzy_dl_model.h5")

# ─────────────────────────────────────────────────────────────
#  9. RINGKASAN
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  RINGKASAN HASIL INTEGRASI FUZZY + DEEP LEARNING")
print("=" * 70)

for name, (mae, rmse, mape) in [
    ("Hanya Mamdani (Baseline)", (m_mae,  m_rmse,  m_mape )),
    ("Deep Learning (Fuzzy+DL)", (dl_mae, dl_rmse, dl_mape)),
    (f"Ensemble (α={ALPHA})",    (en_mae, en_rmse, en_mape)),
]:
    print(f"\n{name}:")
    print(f"   MAE = Rp {mae:,.0f}  |  RMSE = Rp {rmse:,.0f}  |  MAPE = {mape:.2f}%")

imp_dl  = (m_mae - dl_mae) / m_mae * 100
imp_ens = (m_mae - en_mae) / m_mae * 100
print(f"\nPeningkatan MAE DL  vs Baseline: {imp_dl:+.1f}%")
print(f"Peningkatan MAE Ens vs Baseline: {imp_ens:+.1f}%")

print("\nPERANAN FUZZY LOGIC dalam integrasi ini:")
print("  [OK] Fuzzy TETAP berjalan lengkap (Mamdani + Sugeno)")
print("  [OK] 15 derajat keanggotaan -> fitur eksplisit untuk DL")
print("  [OK] Prediksi fuzzy -> fitur tambahan Deep Learning")
print("  [OK] DL berperan sebagai LEARNER di atas representasi fuzzy")
print("  [OK] Ensemble menggabungkan pengetahuan fuzzy + pola DL")
print("=" * 70)

if __name__ == "__main__":
    pass
