"""
Pruebas unitarias para validar calidad de datos, ingeniería de características,
vistas analíticas SQLite e inferencia en producción v2.0.
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
from src.database import query_view
from src.predict_new import evaluate_client_record, load_artifacts
from src.preprocessing import (
    ENGINEERED_COLS,
    add_engineered_features,
    load_clean_raw_dataset,
)


def test_raw_dataset_quality():
    df, audit = load_clean_raw_dataset()
    assert audit["valid_rows"] == 10000
    assert audit["duplicates_removed"] == 0
    assert "IsActiveMember" in df.columns
    assert "Exited" in df.columns


def test_engineered_features_no_nulls_or_inf():
    df, _ = load_clean_raw_dataset()
    df_fe = add_engineered_features(df)
    for col in ENGINEERED_COLS:
        assert col in df_fe.columns
        assert df_fe[col].isna().sum() == 0
        assert np.isfinite(df_fe[col]).all()


def test_sqlite_analytical_views():
    kpis = query_view("vw_executive_kpis")
    assert len(kpis) == 1
    assert int(kpis.loc[0, "total_clientes"]) == 10000
    assert int(kpis.loc[0, "clientes_en_riesgo"]) > 0
    assert float(kpis.loc[0, "capital_en_riesgo_mxn"]) > 0

    by_country = query_view("vw_risk_by_country")
    assert set(by_country["pais"]) == {"Alemania", "Francia", "España"}


def test_inference_high_vs_low_risk():
    model, imputer, encoder, scaler, threshold = load_artifacts()

    low_risk_client = {
        "ID_Nuevo": "TEST-LOW",
        "Nombre_Cliente": "Cliente Estable",
        "Pais": "México",
        "Genero": "Femenino",
        "Age": 30,
        "Tenure": 6,
        "CreditScore": 740,
        "HasCrCard": 1,
        "IsActiveMember": 1,
        "Saldo_MXN": 400000,
        "Salario_MXN": 1000000,
        "NumOfProducts": 2,
    }
    high_risk_client = {
        "ID_Nuevo": "TEST-HIGH",
        "Nombre_Cliente": "Cliente Riesgo",
        "Pais": "Alemania",
        "Genero": "Femenino",
        "Age": 56,
        "Tenure": 2,
        "CreditScore": 560,
        "HasCrCard": 1,
        "IsActiveMember": 0,
        "Saldo_MXN": 2800000,
        "Salario_MXN": 1400000,
        "NumOfProducts": 1,
    }

    res_low = evaluate_client_record(model, imputer, encoder, scaler, threshold, low_risk_client)
    res_high = evaluate_client_record(model, imputer, encoder, scaler, threshold, high_risk_client)

    assert 0.0 <= res_low["Probabilidad_Fuga_Pct"] <= 100.0
    assert 0.0 <= res_high["Probabilidad_Fuga_Pct"] <= 100.0
    assert res_high["Probabilidad_Fuga_Pct"] > res_low["Probabilidad_Fuga_Pct"]
    assert res_high["Prediccion_SVM"] == 1
    assert res_low["Prediccion_SVM"] == 0