"""
Módulo de Inferencia v2 para Clientes Nuevos (Individual, Lote Semilla y Batch CSV).
Sincroniza automáticamente data/processed/nuevos_clientes_evaluados.csv y la tabla SQLite new_client_predictions.
"""

import argparse
import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.database import sync_new_predictions_table
from src.preprocessing import transform_features_v2

MODELS_DIR = ROOT_DIR / "models"
OUT_CSV = ROOT_DIR / "data" / "processed" / "nuevos_clientes_evaluados.csv"
TIPO_CAMBIO_MXN = 20.0

PAISES_MAP = {
    "francia": ("Francia", "France"),
    "france": ("Francia", "France"),
    "alemania": ("Alemania", "Germany"),
    "germany": ("Alemania", "Germany"),
    "españa": ("España", "Spain"),
    "espana": ("España", "Spain"),
    "spain": ("España", "Spain"),
    "mexico": ("México", "Spain"),
    "méxico": ("México", "Spain"),
}

GENEROS_MAP = {
    "f": ("Femenino", "Female"),
    "femenino": ("Femenino", "Female"),
    "female": ("Femenino", "Female"),
    "m": ("Masculino", "Male"),
    "masculino": ("Masculino", "Male"),
    "male": ("Masculino", "Male"),
}


def load_artifacts():
    model = joblib.load(MODELS_DIR / "svm_model.joblib")
    imputer = joblib.load(MODELS_DIR / "imputer.joblib")
    encoder = joblib.load(MODELS_DIR / "encoder.joblib")
    scaler = joblib.load(MODELS_DIR / "scaler.joblib")
    meta = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    threshold = float(meta["optimal_threshold"])
    return model, imputer, encoder, scaler, threshold


def evaluate_client_record(model, imputer, encoder, scaler, threshold: float, record: dict) -> dict:
    pais_es, pais_model = PAISES_MAP.get(str(record["Pais"]).strip().lower(), ("España", "Spain"))
    gen_es, gen_model = GENEROS_MAP.get(str(record["Genero"]).strip().lower(), ("Femenino", "Female"))

    saldo_mxn = float(record["Saldo_MXN"])
    salario_mxn = float(record["Salario_MXN"])
    has_card = int(record.get("HasCrCard", 1))
    is_active = int(record.get("IsActiveMember", 1))

    input_df = pd.DataFrame([{
        "CreditScore": float(record["CreditScore"]),
        "Geography": pais_model,
        "Gender": gen_model,
        "Age": float(record["Age"]),
        "Tenure": float(record["Tenure"]),
        "Balance": saldo_mxn / TIPO_CAMBIO_MXN,
        "NumOfProducts": float(record["NumOfProducts"]),
        "HasCrCard": float(has_card),
        "IsActiveMember": float(is_active),
        "EstimatedSalary": salario_mxn / TIPO_CAMBIO_MXN,
    }])

    X_sc = transform_features_v2(input_df, imputer, encoder, scaler)
    proba = float(model.predict_proba(X_sc)[0][1])
    pred = int(proba >= threshold)
    proba_pct = round(proba * 100.0, 2)
    dist = round(float(model.decision_function(X_sc)[0]), 4)

    if abs(dist) < 1.0:
        zona = "Zona de Margen (Vector Soporte)"
    elif pred == 1:
        zona = "Riesgo Crítico Confirmado"
    else:
        zona = "Zona Segura (Fidelizado)"

    return {
        "ID_Nuevo": record["ID_Nuevo"],
        "Nombre_Cliente": record["Nombre_Cliente"],
        "Pais_ES": pais_es,
        "Pais_Modelo": pais_model,
        "Genero_ES": gen_es,
        "Age": int(record["Age"]),
        "Tenure": int(record["Tenure"]),
        "CreditScore": int(record["CreditScore"]),
        "HasCrCard": has_card,
        "IsActiveMember": is_active,
        "Saldo_MXN": round(saldo_mxn, 2),
        "Salario_MXN": round(salario_mxn, 2),
        "NumOfProducts": int(record["NumOfProducts"]),
        "Prediccion_SVM": pred,
        "Dictamen_SVM": "Riesgo de Fuga (1)" if pred == 1 else "Cliente Estable (0)",
        "Probabilidad_Fuga_Pct": proba_pct,
        "Distancia_Hiperplano": dist,
        "Zona_SVM": zona,
        "Capital_En_Riesgo_MXN": round(saldo_mxn if pred == 1 else 0.0, 2),
        "Fecha_Evaluacion": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }


def seed_initial_new_clients():
    model, imputer, encoder, scaler, threshold = load_artifacts()
    sample_clients = [
        {
            "ID_Nuevo": "NEW-001", "Nombre_Cliente": "Sofía Mendoza", "Pais": "México",
            "Genero": "Femenino", "Age": 31, "Tenure": 6, "CreditScore": 730,
            "HasCrCard": 1, "IsActiveMember": 1, "Saldo_MXN": 450000, "Salario_MXN": 980000, "NumOfProducts": 2,
        },
        {
            "ID_Nuevo": "NEW-002", "Nombre_Cliente": "Hans Weber", "Pais": "Alemania",
            "Genero": "Masculino", "Age": 55, "Tenure": 3, "CreditScore": 590,
            "HasCrCard": 1, "IsActiveMember": 0, "Saldo_MXN": 2650000, "Salario_MXN": 1450000, "NumOfProducts": 1,
        },
        {
            "ID_Nuevo": "NEW-003", "Nombre_Cliente": "Laura Castillo", "Pais": "España",
            "Genero": "Femenino", "Age": 49, "Tenure": 2, "CreditScore": 615,
            "HasCrCard": 1, "IsActiveMember": 0, "Saldo_MXN": 1950000, "Salario_MXN": 1100000, "NumOfProducts": 3,
        },
        {
            "ID_Nuevo": "NEW-004", "Nombre_Cliente": "Jean Moreau", "Pais": "Francia",
            "Genero": "Masculino", "Age": 42, "Tenure": 5, "CreditScore": 660,
            "HasCrCard": 1, "IsActiveMember": 1, "Saldo_MXN": 1600000, "Salario_MXN": 1250000, "NumOfProducts": 1,
        },
        {
            "ID_Nuevo": "NEW-005", "Nombre_Cliente": "Clara Richter", "Pais": "Alemania",
            "Genero": "Femenino", "Age": 58, "Tenure": 1, "CreditScore": 540,
            "HasCrCard": 0, "IsActiveMember": 0, "Saldo_MXN": 3100000, "Salario_MXN": 1750000, "NumOfProducts": 4,
        },
    ]

    evaluated = [evaluate_client_record(model, imputer, encoder, scaler, threshold, c) for c in sample_clients]
    df_out = pd.DataFrame(evaluated)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    sync_new_predictions_table(df_out)

    print(f"\n[+] 5 clientes nuevos evaluados (umbral={threshold}) y sincronizados en CSV + SQLite:")
    print(
        df_out[
            ["ID_Nuevo", "Nombre_Cliente", "Pais_ES", "IsActiveMember", "Dictamen_SVM", "Probabilidad_Fuga_Pct"]
        ].to_string(index=False)
    )


def ask_value(prompt: str, default, cast_fn=str):
    raw = input(f"{prompt} [{default}]: ").strip()
    if not raw:
        return cast_fn(default)
    if cast_fn in (int, float):
        raw = raw.replace(",", "").replace("$", "").strip()
    return cast_fn(raw)


def interactive_new_client():
    model, imputer, encoder, scaler, threshold = load_artifacts()
    df_prev = pd.read_csv(OUT_CSV) if OUT_CSV.exists() else pd.DataFrame()
    next_num = len(df_prev) + 1

    print("\n=== EVALUACIÓN EN VIVO DE CLIENTE NUEVO (SVM v2) ===")
    record = {
        "ID_Nuevo": f"NEW-{next_num:03d}",
        "Nombre_Cliente": ask_value("Nombre del cliente", f"Cliente Nuevo {next_num}", str),
        "Pais": ask_value("País (Francia / Alemania / España / México)", "Alemania", str),
        "Genero": ask_value("Género (Femenino / Masculino)", "Femenino", str),
        "Age": ask_value("Edad (18-90)", 52, int),
        "Tenure": ask_value("Antigüedad en años (0-10)", 3, int),
        "CreditScore": ask_value("Credit Score (350-850)", 620, int),
        "HasCrCard": ask_value("¿Tiene tarjeta de crédito? (1=Sí, 0=No)", 1, int),
        "IsActiveMember": ask_value("¿Es miembro activo? (1=Sí, 0=No)", 0, int),
        "Saldo_MXN": ask_value("Saldo en Cuenta ($ MXN)", 2200000, float),
        "Salario_MXN": ask_value("Salario Anual ($ MXN)", 1300000, float),
        "NumOfProducts": ask_value("Número de productos (1-4)", 1, int),
    }

    result = evaluate_client_record(model, imputer, encoder, scaler, threshold, record)
    df_new = pd.concat([df_prev, pd.DataFrame([result])], ignore_index=True)
    df_new.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    sync_new_predictions_table(df_new)
    print(f"\n[+] {result['Nombre_Cliente']}: {result['Dictamen_SVM']} ({result['Probabilidad_Fuga_Pct']:.2f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inferencia SVM v2 para clientes nuevos.")
    parser.add_argument("--nuevo", action="store_true", help="Capturar un cliente nuevo por consola.")
    args = parser.parse_args()

    if args.nuevo:
        interactive_new_client()
    else:
        seed_initial_new_clients()