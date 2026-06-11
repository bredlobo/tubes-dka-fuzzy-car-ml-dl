"""
fuzzy_core.py
=============
Modul inti Fuzzy Logic (Mamdani & Sugeno) untuk estimasi harga mobil bekas.
Dipakai bersama oleh:
  - app_streamlit.py   (Bonus 1: Streamlit)
  - fuzzy_ml.py        (Bonus 2: Fuzzy + ML)
  - fuzzy_dl.py        (Bonus 3: Fuzzy + DL)
"""

import numpy as np

# ─────────────────────────────────────────────
#  FUNGSI KEANGGOTAAN (from scratch)
# ─────────────────────────────────────────────

def trimf(x, a, b, c):
    x = np.asarray(x, dtype=float)
    result = np.zeros_like(x)
    mask1 = (x >= a) & (x <= b) & (b != a)
    result[mask1] = (x[mask1] - a) / (b - a)
    mask2 = (x > b) & (x <= c) & (c != b)
    result[mask2] = (c - x[mask2]) / (c - b)
    result[x == b] = 1.0
    return result

def trapmf(x, a, b, c, d):
    x = np.asarray(x, dtype=float)
    result = np.zeros_like(x)
    mask1 = (x >= a) & (x < b) & (b != a)
    result[mask1] = (x[mask1] - a) / (b - a)
    mask2 = (x >= b) & (x <= c)
    result[mask2] = 1.0
    mask3 = (x > c) & (x <= d) & (d != c)
    result[mask3] = (d - x[mask3]) / (d - c)
    return result

# ─────────────────────────────────────────────
#  UNIVERSE OF DISCOURSE
# ─────────────────────────────────────────────

year_universe    = np.linspace(1990, 2020, 500)
km_universe      = np.linspace(0, 200000, 500)
mileage_universe = np.linspace(0, 40, 500)
engine_universe  = np.linspace(600, 3600, 500)
power_universe   = np.linspace(40, 250, 500)
price_universe   = np.linspace(9500000, 475000000, 1000)

# ─────────────────────────────────────────────
#  FUNGSI KEANGGOTAAN PER VARIABEL
# ─────────────────────────────────────────────

year_mf = {
    'Lama'     : trapmf(year_universe, 1990, 1990, 2000, 2007),
    'Menengah' : trimf (year_universe, 2003, 2010, 2016),
    'Baru'     : trapmf(year_universe, 2013, 2018, 2020, 2020),
}
km_mf = {
    'Rendah' : trapmf(km_universe, 0, 0, 30000, 60000),
    'Sedang' : trimf (km_universe, 40000, 80000, 130000),
    'Tinggi' : trapmf(km_universe, 100000, 150000, 200000, 200000),
}
mileage_mf = {
    'Boros'  : trapmf(mileage_universe, 0, 0, 10, 15),
    'Normal' : trimf (mileage_universe, 12, 18, 25),
    'Irit'   : trapmf(mileage_universe, 22, 28, 40, 40),
}
engine_mf = {
    'Kecil'    : trapmf(engine_universe, 600, 600, 1000, 1400),
    'Menengah' : trimf (engine_universe, 1200, 1800, 2400),
    'Besar'    : trapmf(engine_universe, 2000, 2800, 3600, 3600),
}
power_mf = {
    'Lemah' : trapmf(power_universe, 40, 40, 70, 100),
    'Sedang': trimf (power_universe, 80, 120, 160),
    'Kuat'  : trapmf(power_universe, 140, 180, 250, 250),
}
price_mf = {
    'Sangat_Murah' : trapmf(price_universe, 9500000,  9500000,  38000000,  66500000),
    'Murah'        : trimf (price_universe, 47500000, 85500000,  133000000),
    'Menengah'     : trimf (price_universe, 104500000, 152000000, 209000000),
    'Mahal'        : trimf (price_universe, 171000000, 228000000, 323000000),
    'Sangat_Mahal' : trapmf(price_universe, 266000000, 361000000, 475000000, 475000000),
}

PRICE_LABELS = ['Sangat_Murah', 'Murah', 'Menengah', 'Mahal', 'Sangat_Mahal']
YEAR_LABELS    = ['Lama', 'Menengah', 'Baru']
KM_LABELS      = ['Rendah', 'Sedang', 'Tinggi']
MILEAGE_LABELS = ['Boros', 'Normal', 'Irit']
ENGINE_LABELS  = ['Kecil', 'Menengah', 'Besar']
POWER_LABELS   = ['Lemah', 'Sedang', 'Kuat']

# ─────────────────────────────────────────────
#  RULE BASE  (25 aturan)
# ─────────────────────────────────────────────

RULES = [
    (2, 0, 2, 2, 2, 4), (2, 0, 1, 2, 2, 3), (2, 0, 1, 1, 1, 2),
    (2, 1, 1, 1, 1, 2), (2, 0, 2, 0, 0, 1), (1, 0, 2, 2, 2, 3),
    (1, 0, 1, 1, 1, 2), (1, 1, 1, 1, 1, 1), (1, 1, 0, 0, 0, 0),
    (1, 2, 0, 0, 0, 0), (0, 2, 0, 0, 0, 0), (0, 1, 0, 0, 0, 0),
    (0, 0, 1, 1, 1, 1), (0, 0, 2, 2, 2, 2), (0, 2, 1, 1, 1, 0),
    (2, 2, 1, 1, 1, 1), (2, 2, 0, 0, 0, 0), (1, 0, 2, 1, 2, 3),
    (2, 1, 2, 1, 1, 2), (0, 0, 2, 1, 1, 1), (2, 0, 2, 2, 1, 3),
    (1, 2, 2, 2, 2, 2), (2, 1, 0, 2, 2, 2), (1, 0, 2, 2, 1, 2),
    (0, 1, 2, 2, 2, 2),
]

SUGENO_SINGLETONS = {
    'Sangat_Murah': 33250000,
    'Murah':        85500000,
    'Menengah':     152000000,
    'Mahal':       228000000,
    'Sangat_Mahal':361000000,
}

# ─────────────────────────────────────────────
#  ENGINE FUZZY
# ─────────────────────────────────────────────

def fuzzify(year_val, km_val, mileage_val, engine_val, power_val):
    y = float(np.clip(year_val,    1990, 2020))
    k = float(np.clip(km_val,      0,    200000))
    m = float(np.clip(mileage_val, 0,    40))
    e = float(np.clip(engine_val,  600,  3600))
    p = float(np.clip(power_val,   40,   250))

    def _mf(val, fn_list):
        return [float(f(np.array([val]))[0]) for f in fn_list]

    mu = {
        'year':    [float(trapmf(np.array([y]), 1990,1990,2000,2007)[0]),
                    float(trimf (np.array([y]), 2003,2010,2016)[0]),
                    float(trapmf(np.array([y]), 2013,2018,2020,2020)[0])],
        'km':      [float(trapmf(np.array([k]), 0,0,30000,60000)[0]),
                    float(trimf (np.array([k]), 40000,80000,130000)[0]),
                    float(trapmf(np.array([k]), 100000,150000,200000,200000)[0])],
        'mileage': [float(trapmf(np.array([m]), 0,0,10,15)[0]),
                    float(trimf (np.array([m]), 12,18,25)[0]),
                    float(trapmf(np.array([m]), 22,28,40,40)[0])],
        'engine':  [float(trapmf(np.array([e]), 600,600,1000,1400)[0]),
                    float(trimf (np.array([e]), 1200,1800,2400)[0]),
                    float(trapmf(np.array([e]), 2000,2800,3600,3600)[0])],
        'power':   [float(trapmf(np.array([p]), 40,40,70,100)[0]),
                    float(trimf (np.array([p]), 80,120,160)[0]),
                    float(trapmf(np.array([p]), 140,180,250,250)[0])],
    }
    return mu


def mamdani_infer(mu):
    agg = {label: np.zeros(len(price_universe)) for label in PRICE_LABELS}
    for rule in RULES:
        yl, kl, ml, el, pl, out_idx = rule
        firing = min(mu['year'][yl], mu['km'][kl], mu['mileage'][ml],
                     mu['engine'][el], mu['power'][pl])
        if firing <= 0:
            continue
        out_label = PRICE_LABELS[out_idx]
        clipped   = np.minimum(firing, price_mf[out_label])
        agg[out_label] = np.maximum(agg[out_label], clipped)
    aggregated = np.zeros(len(price_universe))
    for label in PRICE_LABELS:
        aggregated = np.maximum(aggregated, agg[label])
    return aggregated, agg


def defuzzify_centroid(aggregated_mf, universe):
    total = np.sum(aggregated_mf)
    if total == 0:
        return float(np.mean(universe))
    return float(np.sum(aggregated_mf * universe) / total)


def predict_mamdani(year_val, km_val, mileage_val, engine_val, power_val):
    mu         = fuzzify(year_val, km_val, mileage_val, engine_val, power_val)
    agg, parts = mamdani_infer(mu)
    result     = defuzzify_centroid(agg, price_universe)
    return result, agg, parts, mu


def sugeno_infer(mu):
    firing_per_output = {label: 0.0 for label in PRICE_LABELS}
    for rule in RULES:
        yl, kl, ml, el, pl, out_idx = rule
        firing = min(mu['year'][yl], mu['km'][kl], mu['mileage'][ml],
                     mu['engine'][el], mu['power'][pl])
        out_label = PRICE_LABELS[out_idx]
        firing_per_output[out_label] = max(firing_per_output[out_label], firing)
    return firing_per_output


def defuzzify_weighted_average(firing_per_output):
    num, den = 0.0, 0.0
    for label, w in firing_per_output.items():
        z    = SUGENO_SINGLETONS[label]
        num += w * z
        den += w
    if den == 0:
        return float(np.mean(list(SUGENO_SINGLETONS.values())))
    return float(num / den)


def predict_sugeno(year_val, km_val, mileage_val, engine_val, power_val):
    mu      = fuzzify(year_val, km_val, mileage_val, engine_val, power_val)
    firings = sugeno_infer(mu)
    result  = defuzzify_weighted_average(firings)
    return result, firings, mu


def get_fuzzy_features(year_val, km_val, mileage_val, engine_val, power_val):
    """
    Kembalikan 15 derajat keanggotaan sebagai fitur vektor.
    Dipakai sebagai input tambahan untuk ML/DL.
    """
    mu = fuzzify(year_val, km_val, mileage_val, engine_val, power_val)
    features = []
    for key in ['year', 'km', 'mileage', 'engine', 'power']:
        features.extend(mu[key])   # 3 nilai per variabel -> 15 total
    return np.array(features, dtype=float)
