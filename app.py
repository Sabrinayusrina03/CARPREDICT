import os

# Batasi thread OpenMP sebelum import library apapun (wajib untuk shared hosting)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import glob
import json
import time
import uuid

import requests
from dotenv import load_dotenv
from flask import Flask, render_template, request, jsonify

import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

load_dotenv()
GNEWS_API_KEY = os.getenv("GNEWS_API_KEY")

# Direktori absolut agar path tidak bergantung pada working directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__, static_folder=os.path.join(BASE_DIR, "static"))
app.config["TEMPLATES_AUTO_RELOAD"] = True

# ── ARTIKEL CACHE ─────────────────────────────────────────────────────────────
ARTIKEL_CACHE_TTL = 900
_artikel_cache = {"timestamp": 0, "articles": None, "artikel_error": None}

# ── MODEL ─────────────────────────────────────────────────────────────────────
model = joblib.load(os.path.join(BASE_DIR, "models", "model_xgboost.pkl"))

# ── DROPDOWN DATA DARI DATASET ────────────────────────────────────────────────
_df = pd.read_csv(os.path.join(BASE_DIR, "data", "dataset_final.csv"))

BRANDS = sorted(_df["merek"].dropna().unique().tolist())
YEARS  = sorted(_df["tahun"].dropna().astype(int).unique().tolist(), reverse=True)

BRAND_MODELS: dict[str, list[str]] = {
    brand: sorted(_df[_df["merek"] == brand]["nama_mobil"].dropna().unique().tolist())
    for brand in BRANDS
}
BRAND_MODELS_JSON = json.dumps(BRAND_MODELS, ensure_ascii=False)


# ── HELPERS ───────────────────────────────────────────────────────────────────

def _rp(value: float) -> str:
    return f"Rp {int(value):,}".replace(",", ".")


def bersihkan_shap_lama(usia_maksimal_detik: int = 3600) -> None:
    sekarang = time.time()
    for path in glob.glob(os.path.join(BASE_DIR, "static", "images", "shap_result_*.png")):
        if sekarang - os.path.getmtime(path) > usia_maksimal_detik:
            os.remove(path)


def _fmt_rp(value: float) -> str:
    v = abs(value)
    if v >= 1_000_000_000:
        return f"Rp {v / 1_000_000_000:.2f}M"
    if v >= 1_000_000:
        return f"Rp {v / 1_000_000:.0f}jt"
    return f"Rp {v / 1_000:.0f}rb"


def _generate_waterfall(contributions: list, base_rp: int, pred_rp: int, filename: str) -> None:
    """
    Waterfall bar chart dari kontribusi fitur SHAP (style SHAP).
    Merah  = kontribusi positif (menaikkan harga).
    Biru   = kontribusi negatif (menurunkan harga).
    """
    labels  = [c["label"]     for c in contributions]
    values  = [c["contrib_rp"] for c in contributions]
    n       = len(labels)

    # Hitung bottom dan height setiap bar
    running = base_rp
    bottoms, heights, colors = [], [], []
    for v in values:
        if v >= 0:
            bottoms.append(running)
            heights.append(v)
            colors.append("#ef4444")
        else:
            bottoms.append(running + v)
            heights.append(abs(v))
            colors.append("#3b82f6")
        running += v

    all_labels  = ["Base\nValue"] + labels + ["Prediksi"]
    all_bottoms = [0] + bottoms + [0]
    all_heights = [base_rp] + heights + [pred_rp]
    all_colors  = ["#94a3b8"] + colors + ["#16a34a"]
    xs          = list(range(n + 2))

    fig, ax = plt.subplots(figsize=(max(10, n * 1.6 + 3), 5))
    ax.bar(xs, all_heights, bottom=all_bottoms, color=all_colors,
           alpha=0.85, width=0.58, zorder=3)

    # Garis konektor antar bar
    prev_top = base_rp
    for i, v in enumerate(values):
        b, h = bottoms[i], heights[i]
        top  = b + h
        ax.plot([i + 0.29, i + 0.71 + 1], [prev_top, prev_top],
                color="#888", linewidth=0.8, linestyle="--", alpha=0.45, zorder=2)
        prev_top = top

    # Label nilai dalam bar
    def bar_label(ax_obj, x, bottom, height, text):
        y_mid = bottom + height / 2
        ax_obj.text(x, y_mid, text, ha="center", va="center",
                    fontsize=8, color="white", fontweight="bold", zorder=4)

    bar_label(ax, 0, 0, base_rp, _fmt_rp(base_rp))
    for i, (v, b, h) in enumerate(zip(values, bottoms, heights)):
        sign = "+" if v >= 0 else "-"
        bar_label(ax, i + 1, b, h, f"{sign}{_fmt_rp(abs(v))}")
    bar_label(ax, n + 1, 0, pred_rp, _fmt_rp(pred_rp))

    ax.set_xticks(xs)
    ax.set_xticklabels(all_labels, fontsize=10)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: _fmt_rp(v)))
    ax.set_title("Interpretasi Hasil Prediksi (SHAP)",
                 fontsize=13, fontweight="bold", pad=14)
    ax.grid(axis="y", alpha=0.25, linestyle="--", zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, "static", "images", filename), dpi=150, bbox_inches="tight")
    plt.close()


def _hitung_kontribusi(data: pd.DataFrame, prediction: int):
    """
    Menghitung nilai SHAP dan mengonversinya ke kontribusi dalam Rp.
    Mengembalikan (shap_filename, base_value_rp, contributions_list).
    """
    prep    = model.named_steps["preprocessor"]
    booster = model.named_steps["model"]

    X_tf    = prep.transform(data)
    explainer   = shap.TreeExplainer(booster)
    shap_arr    = explainer.shap_values(X_tf)[0]
    base_log    = float(explainer.expected_value)
    base_rp     = int(np.expm1(base_log))

    feat_names  = prep.get_feature_names_out()

    label_map = {
        "nama_mobil": "Model",
        "merek"     : "Merek",
        "tahun"     : "Tahun",
        "kilometer" : "Kilometer",
        "transmisi" : "Transmisi",
    }

    grouped: dict[str, float] = {}
    for fname, val in zip(feat_names, shap_arr):
        kolom = fname.split("__", 1)[1] if "__" in fname else fname
        for asal, label in label_map.items():
            if kolom == asal or kolom.startswith(asal + "_"):
                grouped[label] = grouped.get(label, 0.0) + float(val)
                break

    total_shap      = sum(grouped.values())
    total_rp_effect = prediction - base_rp

    contributions = []
    for label, sv in sorted(grouped.items(), key=lambda x: abs(x[1]), reverse=True):
        contrib_rp = int(sv / total_shap * total_rp_effect) if abs(total_shap) > 1e-10 else 0
        sign = "+" if contrib_rp >= 0 else "-"
        contributions.append({
            "label"      : label,
            "contrib_rp" : contrib_rp,
            "contrib_str": f"{sign}{_rp(abs(contrib_rp))}",
            "is_positive": contrib_rp >= 0,
        })

    bersihkan_shap_lama()
    shap_filename = f"shap_result_{uuid.uuid4().hex}.png"
    _generate_waterfall(contributions, base_rp, prediction, shap_filename)

    return shap_filename, _rp(base_rp), contributions


# ── ROUTES ────────────────────────────────────────────────────────────────────

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/prediksi")
def prediksi():
    return render_template(
        "prediksi.html",
        prediction=None,
        show_shap=False,
        error=None,
        brands=BRANDS,
        years=YEARS,
        brand_models_json=BRAND_MODELS_JSON,
        selected_brand=None,
        selected_model=None,
        selected_year=None,
        selected_transmisi=None,
        selected_km=None,
    )


@app.route("/api/models/<brand>")
def api_models(brand: str):
    return jsonify(BRAND_MODELS.get(brand, []))


@app.route("/tentang")
def tentang():
    return render_template("tentang.html")


@app.route("/artikel")
def artikel():
    sekarang = time.time()
    if (sekarang - _artikel_cache["timestamp"] < ARTIKEL_CACHE_TTL
            and _artikel_cache["articles"] is not None):
        return render_template(
            "artikel.html",
            articles=_artikel_cache["articles"],
            artikel_error=_artikel_cache["artikel_error"],
        )

    url    = "https://gnews.io/api/v4/search"
    params = {
        "q"      : "otomotif OR mobil",
        "lang"   : "id",
        "country": "id",
        "max"    : 50,
        "sortby" : "publishedAt",
        "apikey" : GNEWS_API_KEY,
    }

    keywords = [
        "mobil", "mobil bekas", "harga mobil", "harga mobil bekas",
        "review", "test drive", "spesifikasi", "peluncuran", "facelift",
        "generasi baru", "otomotif", "dealer",
        "toyota", "honda", "mitsubishi", "suzuki", "daihatsu", "hyundai",
        "mazda", "nissan", "kia", "chery", "wuling", "ford",
        "bmw", "mercedes", "audi", "lexus",
        "avanza", "xenia", "innova", "fortuner", "rush", "terios",
        "xpander", "pajero", "brio", "hr-v", "cr-v", "civic",
        "sigra", "calya", "ertiga", "xl7", "raize", "rocky",
    ]

    blacklist = [
        "mobil listrik", "kendaraan listrik", "electric vehicle", "ev",
        "tesla", "byd", "vinfast", "gac", "baterai",
        "pembunuhan", "dibunuh", "mayat", "korban", "kriminal", "polisi",
        "penjara", "tersangka", "korupsi", "kejaksaan", "hakim", "sidang",
        "vonis", "begal", "curanmor", "narkoba", "bunuh diri",
        "terbakar", "meledak", "kebakaran", "tabrakan", "ditabrak",
        "terguling", "evakuasi", "laka", "mobil tahanan", "mobil tangki",
        "dokter", "hilang", "meninggal", "tewas",
    ]

    advertorial_blacklist = [
        "advertorial", "lebih nyaman", "aktivitas harian",
        "aktivitas outdoor", "temani perjalanan", "gaya hidup",
        "solusi mobilitas", "bersama mitsubishi",
    ]

    articles      = []
    titles_seen   = set()
    artikel_error = None

    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()

        for item in data.get("articles", []):
            title       = item.get("title", "").strip()
            description = item.get("description", "") or ""
            image       = item.get("image")
            published   = item.get("publishedAt", "")
            source      = item.get("source", {}).get("name", "")

            if not title or title.lower() in titles_seen:
                continue

            text = f"{title} {description}".lower()
            titles_seen.add(title.lower())

            if any(w in text for w in blacklist):
                continue
            if any(w in text for w in advertorial_blacklist):
                continue
            if not any(w in text for w in keywords):
                continue

            articles.append({
                "title"      : title,
                "description": description,
                "url"        : item.get("url"),
                "urlToImage" : image if image else "https://via.placeholder.com/600x350?text=No+Image",
                "publishedAt": published[:10] if published else "",
                "source"     : source,
            })

        articles.sort(key=lambda x: x["publishedAt"], reverse=True)

    except requests.exceptions.RequestException as e:
        status = getattr(e.response, "status_code", None)
        body   = getattr(e.response, "text", "")[:500] if e.response is not None else ""
        print(f"GNews Error: {e} | status={status} | body={body}")
        artikel_error = "Gagal mengambil berita dari GNews. Silakan coba lagi nanti."

    except Exception as e:
        print("Error:", e)
        artikel_error = "Terjadi kesalahan saat memuat berita. Silakan coba lagi nanti."

    if artikel_error is None:
        _artikel_cache.update({
            "timestamp"   : sekarang,
            "articles"    : articles,
            "artikel_error": None,
        })
    elif _artikel_cache["articles"] is not None:
        return render_template(
            "artikel.html",
            articles=_artikel_cache["articles"],
            artikel_error=None,
        )

    return render_template(
        "artikel.html",
        articles=articles,
        artikel_error=artikel_error,
    )


@app.route("/predict", methods=["POST"])
def predict():
    brand      = request.form.get("brand", "").strip()
    nama_mobil = request.form.get("car_name", "").strip()
    transmisi  = request.form.get("transmission", "Automatic").strip()

    try:
        tahun     = int(request.form.get("year", 0))
        kilometer = float(request.form.get("mileage", 0))
    except ValueError:
        return render_template(
            "prediksi.html",
            prediction=None,
            show_shap=False,
            error="Input tidak valid. Pastikan tahun dan kilometer berupa angka.",
            brands=BRANDS,
            years=YEARS,
            brand_models_json=BRAND_MODELS_JSON,
            selected_brand=brand,
            selected_model=nama_mobil,
            selected_year=None,
            selected_transmisi=transmisi,
            selected_km=None,
        )

    data = pd.DataFrame([{
        "nama_mobil": nama_mobil,
        "merek"     : brand,
        "tahun"     : tahun,
        "kilometer" : kilometer,
        "transmisi" : transmisi,
        "sumber"    : "GitHub",
    }])

    prediction_log = model.predict(data)[0]
    prediction     = int(np.expm1(prediction_log))

    shap_filename, base_value_rp, contributions = _hitung_kontribusi(data, prediction)

    return render_template(
        "prediksi.html",
        prediction=_rp(prediction),
        show_shap=True,
        error=None,
        shap_image=shap_filename,
        base_value_rp=base_value_rp,
        contributions=contributions,
        brands=BRANDS,
        years=YEARS,
        brand_models_json=BRAND_MODELS_JSON,
        selected_brand=brand,
        selected_model=nama_mobil,
        selected_year=str(tahun),
        selected_transmisi=transmisi,
        selected_km=str(int(kilometer)),
    )


if __name__ == "__main__":
    debug_mode = os.getenv("FLASK_DEBUG", "False") == "True"
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=debug_mode)
