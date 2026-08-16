"""
Retrain model XGBoost dengan environment saat ini.
Identik dengan alur notebook (4 skenario, composite rank, step names 'preprocessor'+'model').
Simpan ke models/model_xgboost.pkl.
"""
import os, sys
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

# ── Data ──────────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
df = pd.read_csv(os.path.join(ROOT, "data", "dataset_final.csv"))
print(f"Dataset: {len(df)} baris")

X = df.drop(columns=["harga"])
y = np.log1p(df["harga"])

# ── Pipeline ──────────────────────────────────────────────────────────────────
categorical_features = ["nama_mobil", "merek", "transmisi", "sumber"]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ],
    remainder="passthrough",
)

params = {
    "n_estimators"    : 1000,
    "learning_rate"   : 0.05,
    "max_depth"       : 8,
    "subsample"       : 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha"       : 0.1,
    "reg_lambda"      : 1,
    "random_state"    : 42,
    "n_jobs"          : -1,
}

# ── 4 Skenario ────────────────────────────────────────────────────────────────
skenario_names = ["Skenario 1", "Skenario 2", "Skenario 3", "Skenario 4"]
test_sizes     = [0.10, 0.20, 0.30, 0.40]

mae_all, rmse_all, r2_all, pipelines = [], [], [], []

for name, ts in zip(skenario_names, test_sizes):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=ts, random_state=42)

    pipe = Pipeline([
        ("preprocessor", preprocessor.__class__(
            transformers=[
                ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
            ],
            remainder="passthrough",
        )),
        ("model", XGBRegressor(**params)),
    ])
    pipe.fit(X_tr, y_tr)

    pred_log = pipe.predict(X_te)
    pred_rp  = np.expm1(pred_log)
    actual   = np.expm1(y_te)

    mae  = mean_absolute_error(actual, pred_rp)
    rmse = np.sqrt(mean_squared_error(actual, pred_rp))
    r2   = r2_score(actual, pred_rp)

    mae_all.append(mae)
    rmse_all.append(rmse)
    r2_all.append(r2)
    pipelines.append(pipe)

    print(f"{name} ({int((1-ts)*100)}:{int(ts*100)}): MAE={mae:,.0f}  RMSE={rmse:,.0f}  R²={r2:.4f}")

# ── Pilih model terbaik ───────────────────────────────────────────────────────
best_mae_idx  = mae_all.index(min(mae_all))
best_rmse_idx = rmse_all.index(min(rmse_all))
best_r2_idx   = r2_all.index(max(r2_all))

if best_mae_idx == best_rmse_idx == best_r2_idx:
    best_idx = best_mae_idx
    print(f"\nModel terbaik: {skenario_names[best_idx]} (unggul ketiga metrik)")
else:
    def _rank_asc(vals):
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        r = [0] * len(vals)
        for pos, idx in enumerate(order):
            r[idx] = pos + 1
        return r

    def _rank_desc(vals):
        order = sorted(range(len(vals)), key=lambda i: vals[i], reverse=True)
        r = [0] * len(vals)
        for pos, idx in enumerate(order):
            r[idx] = pos + 1
        return r

    ranks_mae  = _rank_asc(mae_all)
    ranks_rmse = _rank_asc(rmse_all)
    ranks_r2   = _rank_desc(r2_all)
    total_rank = [ranks_mae[i] + ranks_rmse[i] + ranks_r2[i] for i in range(4)]
    best_idx   = total_rank.index(min(total_rank))
    print(f"\nModel terbaik: {skenario_names[best_idx]} (composite rank {total_rank[best_idx]})")

best_pipeline = pipelines[best_idx]

# ── Verifikasi prediksi ───────────────────────────────────────────────────────
test_data = pd.DataFrame([{
    "nama_mobil": "Avanza",
    "merek"     : "Toyota",
    "tahun"     : 2019,
    "kilometer" : 50000.0,
    "transmisi" : "Automatic",
    "sumber"    : "GitHub",
}])
pred_log = best_pipeline.predict(test_data)[0]
pred_rp  = int(np.expm1(pred_log))
print(f"Verifikasi Toyota Avanza 2019: Rp {pred_rp:,}")
assert pred_rp > 10_000_000, f"Prediksi terlalu kecil: {pred_rp}"

# ── Simpan ────────────────────────────────────────────────────────────────────
out_path = os.path.join(ROOT, "models", "model_xgboost.pkl")
joblib.dump(best_pipeline, out_path)
print(f"\nModel disimpan: {out_path}")
