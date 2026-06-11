"""
app_streamlit.py  ─  BONUS 1: Aplikasi Web Streamlit
=====================================================
Jalankan dengan:
    streamlit run app_streamlit.py

Fitur:
  • Input interaktif (slider) untuk 5 variabel
  • Prediksi Mamdani & Sugeno secara real-time
  • Visualisasi fungsi keanggotaan & proses inferensi
  • Tabel derajat keanggotaan
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import sys, os

sys.path.insert(0, os.path.dirname(__file__))
from fuzzy_core import (
    predict_mamdani, predict_sugeno, fuzzify,
    year_universe, km_universe, mileage_universe,
    engine_universe, power_universe, price_universe,
    year_mf, km_mf, mileage_mf, engine_mf, power_mf, price_mf,
    PRICE_LABELS, YEAR_LABELS, KM_LABELS, MILEAGE_LABELS,
    ENGINE_LABELS, POWER_LABELS, SUGENO_SINGLETONS,
)

# ── PAGE CONFIG ─────────────────────────────────────────────
st.set_page_config(
    page_title="🚗 Fuzzy Car Price Estimator",
    page_icon="🚗",
    layout="wide",
)

st.title("🚗 Estimasi Harga Jual Mobil Bekas")
st.caption("Menggunakan Fuzzy Mamdani & Sugeno  |  TUBES DKA")

# ── SIDEBAR INPUT ────────────────────────────────────────────
st.sidebar.header("📥 Input Data Mobil")

year_val    = st.sidebar.slider("Tahun Produksi",    1990, 2020, 2016)
km_val      = st.sidebar.slider("Kilometer Tempuh",  0, 200000, 40000, step=1000)
mileage_val = st.sidebar.slider("Mileage (km/L)",    0.0, 40.0, 20.0, step=0.5)
engine_val  = st.sidebar.slider("Kapasitas Mesin (CC)", 600, 3600, 1500, step=50)
power_val   = st.sidebar.slider("Tenaga Maksimal (bhp)", 40.0, 250.0, 100.0, step=1.0)

st.sidebar.markdown("---")
run_btn = st.sidebar.button("🔍 Hitung Estimasi Harga", use_container_width=True)

# ── HITUNG FUZZY ─────────────────────────────────────────────
price_m, agg_ex, parts_ex, mu_ex = predict_mamdani(year_val, km_val, mileage_val, engine_val, power_val)
price_s, firings_s, _            = predict_sugeno (year_val, km_val, mileage_val, engine_val, power_val)

# ── HASIL UTAMA ───────────────────────────────────────────────
st.markdown("## 💰 Hasil Estimasi Harga")
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Fuzzy Mamdani", f"Rp {price_m:,.0f}")
with col2:
    st.metric("Fuzzy Sugeno",  f"Rp {price_s:,.0f}")
with col3:
    avg = (price_m + price_s) / 2
    st.metric("Rata-rata",     f"Rp {avg:,.0f}")

# Kategori harga
def get_category(price):
    if price < 66500000:   return "🟢 Sangat Murah"
    elif price < 133000000: return "🟡 Murah"
    elif price < 209000000:return "🟠 Menengah"
    elif price < 323000000:return "🔴 Mahal"
    else:                return "🔵 Sangat Mahal"

st.info(f"**Kategori Harga Mamdani:** {get_category(price_m)}  |  "
        f"**Sugeno:** {get_category(price_s)}")

st.markdown("---")

# ── TAB VISUALISASI ───────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Fungsi Keanggotaan Input",
    "🔥 Proses Inferensi Mamdani",
    "📋 Derajat Keanggotaan",
    "📈 Evaluasi Performa",
])

# TAB 1 ── Membership Functions
with tab1:
    st.subheader("Fungsi Keanggotaan Variabel Input")
    colors = ['#E74C3C', '#3498DB', '#2ECC71']

    vars_plot = [
        (year_universe,    year_mf,    f"INPUT 1: Tahun Produksi  (nilai = {year_val})",    year_val,    YEAR_LABELS,    ""),
        (km_universe,      km_mf,      f"INPUT 2: KM Tempuh       (nilai = {km_val:,}km)",  km_val,      KM_LABELS,      "km"),
        (mileage_universe, mileage_mf, f"INPUT 3: Mileage          (nilai = {mileage_val})", mileage_val, MILEAGE_LABELS, "km/L"),
        (engine_universe,  engine_mf,  f"INPUT 4: Kapasitas Mesin  (nilai = {engine_val}CC)",engine_val,  ENGINE_LABELS,  "CC"),
        (power_universe,   power_mf,   f"INPUT 5: Tenaga Maksimal  (nilai = {power_val}bhp)",power_val,   POWER_LABELS,   "bhp"),
    ]

    fig, axes = plt.subplots(3, 2, figsize=(14, 11))
    axes_flat = axes.flatten()

    for idx, (uni, mf_dict, title, val, labels, unit) in enumerate(vars_plot):
        ax = axes_flat[idx]
        for j, (lbl, vals) in enumerate(mf_dict.items()):
            ax.plot(uni, vals, label=lbl, color=colors[j % 3], linewidth=2)
            ax.fill_between(uni, vals, alpha=0.1, color=colors[j % 3])
        ax.axvline(val, color='black', linestyle='--', linewidth=1.5, label=f'Input={val}')
        ax.set_title(title, fontsize=10, fontweight='bold')
        ax.set_ylim(-0.05, 1.15)
        ax.legend(fontsize=8)
        ax.grid(True, linestyle='--', alpha=0.4)
        ax.set_facecolor('#FAFAFA')

    # Plot output MF di axes terakhir
    ax = axes_flat[5]
    out_colors = ['#E74C3C','#F39C12','#3498DB','#2ECC71','#9B59B6']
    for j, (lbl, vals) in enumerate(price_mf.items()):
        ax.plot(price_universe, vals, label=lbl, color=out_colors[j], linewidth=2)
        ax.fill_between(price_universe, vals, alpha=0.1, color=out_colors[j])
    ax.axvline(price_m, color='red', linestyle='--', linewidth=2, label=f'Mamdani={price_m/1e6:.2f}M')
    ax.axvline(price_s, color='blue', linestyle=':', linewidth=2, label=f'Sugeno={price_s/1e6:.2f}M')
    ax.set_title("OUTPUT: Harga Jual", fontsize=10, fontweight='bold')
    ax.set_ylim(-0.05, 1.15)
    ax.legend(fontsize=7)
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.set_facecolor('#FAFAFA')

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# TAB 2 ── Inferensi Mamdani
with tab2:
    st.subheader("Proses Inferensi & Defuzzifikasi Mamdani")

    fig, ax = plt.subplots(figsize=(12, 5))
    out_colors = ['#E74C3C','#F39C12','#3498DB','#2ECC71','#9B59B6']

    for lbl, clr in zip(PRICE_LABELS, out_colors):
        ax.fill_between(price_universe, parts_ex[lbl], alpha=0.35, color=clr, label=lbl)
        ax.plot(price_universe, parts_ex[lbl], color=clr, linewidth=1.2)

    ax.fill_between(price_universe, agg_ex, alpha=0.15, color='black')
    ax.plot(price_universe, agg_ex, color='black', linewidth=2.5,
            linestyle='--', label='Hasil Agregasi')
    ax.axvline(price_m, color='red', linewidth=2.5,
               label=f'COG (Defuzzifikasi) = Rp {price_m:,.0f}')
    ax.set_xlabel("Harga (Rupiah)", fontsize=11)
    ax.set_ylabel("Derajat Keanggotaan μ", fontsize=11)
    ax.set_title("Agregasi Output & Defuzzifikasi Centroid (Mamdani)", fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.set_facecolor('#FAFAFA')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Sugeno firing strengths
    st.subheader("Firing Strength Sugeno per Himpunan Output")
    sg_df = pd.DataFrame({
        'Himpunan Output': list(firings_s.keys()),
        'Firing Strength': [round(v, 4) for v in firings_s.values()],
        'Singleton (Rp)' : [f"{SUGENO_SINGLETONS[k]:,}" for k in firings_s.keys()],
    })
    from fuzzy_core import SUGENO_SINGLETONS
    st.dataframe(sg_df, use_container_width=True)

# TAB 3 ── Derajat Keanggotaan
with tab3:
    st.subheader("Tabel Derajat Keanggotaan (Fuzzifikasi)")
    rows = []
    for var_name, labels, mu_list in [
        ("Year",     YEAR_LABELS,    mu_ex['year']),
        ("KM",       KM_LABELS,      mu_ex['km']),
        ("Mileage",  MILEAGE_LABELS, mu_ex['mileage']),
        ("Engine",   ENGINE_LABELS,  mu_ex['engine']),
        ("Power",    POWER_LABELS,   mu_ex['power']),
    ]:
        for lbl, val in zip(labels, mu_list):
            rows.append({"Variabel": var_name, "Himpunan": lbl,
                         "Derajat Keanggotaan": round(val, 4)})
    mu_df = pd.DataFrame(rows)
    st.dataframe(mu_df, use_container_width=True)

    # Highlight himpunan dominan
    dominant = mu_df.loc[mu_df.groupby("Variabel")["Derajat Keanggotaan"].idxmax()]
    st.markdown("**Himpunan Dominan per Variabel:**")
    st.dataframe(dominant.reset_index(drop=True), use_container_width=True)

# TAB 4 ── Evaluasi Performa
with tab4:
    st.subheader("📈 Evaluasi Metrik Performa pada Dataset")
    st.write("Menguji keakuratan Fuzzy Logic dengan metrik **MAE** dan **RMSE** menggunakan dataset `Car details v3.csv`.")
    
    if st.button("🚀 Jalankan Evaluasi (100 Sampel Acak)"):
        with st.spinner("Menghitung Fuzzifikasi & Inferensi pada 100 data..."):
            from sklearn.metrics import mean_absolute_error, mean_squared_error
            
            # Load & Preprocess minimal
            df_raw = pd.read_csv('Car_details_v3.csv')
            df = df_raw.copy()
            for col in ['mileage', 'engine', 'max_power']:
                df[col] = pd.to_numeric(df[col].astype(str).str.extract(r'([\d.]+)')[0], errors='coerce')
            df = df[['year', 'km_driven', 'mileage', 'engine', 'max_power', 'selling_price']].dropna()
            df['selling_price'] = df['selling_price'] * 190
            for col in ['km_driven', 'selling_price', 'max_power']:
                q99 = df[col].quantile(0.99)
                df = df[df[col] <= q99]
            df = df.reset_index(drop=True)
            
            # Sampling
            df_eval = df.sample(min(100, len(df)), random_state=42).reset_index(drop=True)
            
            y_true = df_eval['selling_price'].values
            y_mand = []
            y_sug  = []
            
            for i in range(len(df_eval)):
                row = df_eval.iloc[i]
                pm, _, _, _ = predict_mamdani(row['year'], row['km_driven'], row['mileage'], row['engine'], row['max_power'])
                ps, _, _    = predict_sugeno(row['year'], row['km_driven'], row['mileage'], row['engine'], row['max_power'])
                y_mand.append(pm)
                y_sug.append(ps)
                
            mae_m = mean_absolute_error(y_true, y_mand)
            rmse_m = np.sqrt(mean_squared_error(y_true, y_mand))
            
            mae_s = mean_absolute_error(y_true, y_sug)
            rmse_s = np.sqrt(mean_squared_error(y_true, y_sug))
            
            st.success("✅ Evaluasi Selesai!")
            
            # Tampilkan metrik
            c1, c2 = st.columns(2)
            with c1:
                st.info("**Metode Mamdani**")
                st.metric("Mean Absolute Error (MAE)", f"Rp {mae_m:,.0f}")
                st.metric("Root Mean Squared Error (RMSE)", f"Rp {rmse_m:,.0f}")
            with c2:
                st.info("**Metode Sugeno**")
                st.metric("Mean Absolute Error (MAE)", f"Rp {mae_s:,.0f}")
                st.metric("Root Mean Squared Error (RMSE)", f"Rp {rmse_s:,.0f}")
                
            # Preview Data
            st.markdown("**Preview Prediksi vs Aktual (5 Sampel Pertama)**")
            df_preview = df_eval[['year', 'km_driven', 'selling_price']].head(5).copy()
            df_preview.columns = ['Tahun', 'KM', 'Harga Aktual']
            df_preview['Prediksi Mamdani'] = np.array(y_mand[:5]).round(0)
            df_preview['Prediksi Sugeno'] = np.array(y_sug[:5]).round(0)
            st.dataframe(df_preview, use_container_width=True)

st.markdown("---")
st.caption("TUBES DKA — Fuzzy Logic Estimasi Harga Mobil Bekas | Mamdani & Sugeno")
