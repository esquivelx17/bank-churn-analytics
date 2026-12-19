import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

USER_SITE = r"C:\Users\esqui\AppData\Roaming\Python\Python315\site-packages"
if USER_SITE not in sys.path:
    sys.path.append(USER_SITE)

import joblib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

CANDIDATE_DIRS = [
    Path(r"C:\Portafolio\bank-churn-analytics\models"),
    Path("models"),
]
MODELS_DIR = next((p for p in CANDIDATE_DIRS if p.exists()), CANDIDATE_DIRS[0])


def get_val(df, keyword, default):
    for col in df.columns:
        if keyword.lower() in col.lower():
            val = df[col].iloc[0]
            if pd.notna(val):
                return val
    return default


edad = float(get_val(dataset, "edad", 52))
saldo_mxn = float(get_val(dataset, "saldo", 2200000))
credit = float(get_val(dataset, "credit", 620))
productos = float(get_val(dataset, "prod", 1))
pais_es = str(get_val(dataset, "pais", "Alemania"))
genero_es = str(get_val(dataset, "gen", "Femenino"))
is_active = float(get_val(dataset, "activ", 0.0))

PAISES_MAP = {"Francia": "France", "Alemania": "Germany", "España": "Spain", "México": "Spain"}
GENEROS_MAP = {"Femenino": "Female", "Masculino": "Male"}

svm_model = joblib.load(MODELS_DIR / "svm_model.joblib")
rf_model = joblib.load(MODELS_DIR / "rf_model.joblib")
imputer = joblib.load(MODELS_DIR / "imputer.joblib")
encoder = joblib.load(MODELS_DIR / "encoder.joblib")
scaler = joblib.load(MODELS_DIR / "scaler.joblib")
meta = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
threshold = float(meta["optimal_threshold"])

RAW_NUM_COLS_V2 = [
    "CreditScore", "Age", "Tenure", "Balance",
    "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary",
]
CAT_COLS = ["Geography", "Gender"]
ENGINEERED_COLS = ["Balance_Salary_Ratio", "Products_Per_Tenure", "Is_Zero_Balance"]

balance_usd = saldo_mxn / 20.0
salary_usd = 1200000.0 / 20.0

input_df = pd.DataFrame([{
    "CreditScore": credit,
    "Geography": PAISES_MAP.get(pais_es, "Germany"),
    "Gender": GENEROS_MAP.get(genero_es, "Female"),
    "Age": edad,
    "Tenure": 4.0,
    "Balance": balance_usd,
    "NumOfProducts": productos,
    "HasCrCard": 1.0,
    "IsActiveMember": is_active,
    "EstimatedSalary": salary_usd,
}])

input_df[RAW_NUM_COLS_V2] = imputer.transform(input_df[RAW_NUM_COLS_V2])
input_df["Balance_Salary_Ratio"] = input_df["Balance"] / (input_df["EstimatedSalary"] + 1.0)
input_df["Products_Per_Tenure"] = input_df["NumOfProducts"] / (input_df["Tenure"] + 1.0)
input_df["Is_Zero_Balance"] = (input_df["Balance"] <= 0).astype(float)

X_enc = np.asarray(encoder.transform(input_df[CAT_COLS + RAW_NUM_COLS_V2 + ENGINEERED_COLS]), dtype=np.float32)
X_sc = scaler.transform(X_enc)

proba_raw = float(svm_model.predict_proba(X_sc)[0][1])
proba = proba_raw * 100.0
pred = int(proba_raw >= threshold)
dist = float(svm_model.decision_function(X_sc)[0])
rf_proba = float(rf_model.predict_proba(X_sc)[0][1]) * 100.0
cap_riesgo = saldo_mxn if pred == 1 else 0.0

if pred == 1 and proba >= 65.0:
    color_main, bg_soft = "#DC2626", "#FEF2F2"
    titulo = "ALERTA CRÍTICA: RIESGO DE FUGA (CLASE 1 · v2)"
elif pred == 1 or abs(dist) < 0.75:
    color_main, bg_soft = "#D97706", "#FFFBEB"
    titulo = "ZONA DE RIESGO MODERADO / MARGEN SVM"
else:
    color_main, bg_soft = "#16A34A", "#F0FDF4"
    titulo = "CLIENTE ESTABLE / FIDELIZADO (CLASE 0 · v2)"

fig = plt.figure(figsize=(7.6, 5.4), dpi=130, facecolor="#FFFFFF")

ax1 = fig.add_axes([0.03, 0.58, 0.94, 0.39])
ax1.set_xlim(0, 1)
ax1.set_ylim(0, 1)
ax1.axis("off")

ax1.add_patch(FancyBboxPatch((0.0, 0.44), 1.0, 0.54, boxstyle="round,pad=0.01,rounding_size=0.04",
                             facecolor=bg_soft, edgecolor=color_main, linewidth=2.2))
ax1.text(0.03, 0.80, titulo, color=color_main, fontsize=11.8, fontweight="bold", va="center")
ax1.text(
    0.03, 0.58,
    f"Perfil: {pais_es} | {genero_es} | {int(edad)} años | Score {int(credit)} | "
    f"{int(productos)} prod. | Saldo ${saldo_mxn:,.0f} MXN",
    color="#334155", fontsize=8.5, va="center"
)

kpis = [
    (f"PROB. SVM v2 (≥{int(threshold*100)}%)", f"{proba:.2f}%", color_main),
    ("2ª OPINIÓN (RF v2)", f"{rf_proba:.1f}%", "#1D4ED8"),
    ("CAPITAL EN RIESGO", f"${cap_riesgo:,.0f}", "#DC2626" if pred == 1 else "#16A34A"),
]
for i, (lbl, val, col) in enumerate(kpis):
    x0 = i * 0.34
    ax1.add_patch(FancyBboxPatch((x0, 0.02), 0.32, 0.36, boxstyle="round,pad=0.01,rounding_size=0.03",
                                 facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.1))
    ax1.text(x0 + 0.16, 0.28, lbl, color="#64748B", fontsize=7.2, fontweight="bold", ha="center", va="center")
    ax1.text(x0 + 0.16, 0.12, val, color=col, fontsize=11.2, fontweight="bold", ha="center", va="center")

LABELS_ES = {
    "Geography_Germany": "Alemania",
    "Geography_Spain": "España/MX",
    "Gender_Male": "Masculino",
    "CreditScore": "Buró Crédito",
    "Age": "Edad",
    "Tenure": "Antigüedad",
    "Balance": "Saldo",
    "NumOfProducts": "Productos",
    "HasCrCard": "Tarjeta Créd.",
    "IsActiveMember": "Miembro Activo",
    "EstimatedSalary": "Salario",
    "Balance_Salary_Ratio": "Saldo/Salario",
    "Products_Per_Tenure": "Prod./Antig.",
    "Is_Zero_Balance": "Saldo Cero",
}
ax2 = fig.add_axes([0.23, 0.08, 0.73, 0.44])
labels = [LABELS_ES.get(c, c) for c in meta["feature_names"]]
vals = X_sc[0]
colors = ["#1D4ED8" if v >= 0 else "#60A5FA" for v in vals]
ax2.barh(labels, vals, color=colors, height=0.68)
ax2.axvline(0, color="#0F172A", linewidth=1.0)
ax2.set_xlim(-3.2, 3.2)
ax2.set_title("Vector Estandarizado v2 (14 Z-Scores enviados al SVM)", fontsize=9.2, fontweight="bold", color="#0F172A", pad=5)
ax2.tick_params(axis="both", labelsize=7.3)
ax2.grid(axis="x", linestyle="--", alpha=0.4)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

plt.show()