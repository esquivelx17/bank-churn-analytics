"""
Módulo de Entrenamiento v2:
- Comparativa reproducible: SVM v1 (Baseline) vs. Logistic Regression (v2) vs. Random Forest (v2) vs. SVM RBF (v2 Optimizado).
- Optimización de umbral de decisión mediante validación cruzada en X_train (cero data leakage).
- Persistencia de artefactos .joblib, metadatos JSON, CSV enriquecido para Power BI y base SQLite.
"""

import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_predict
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.database import build_analytics_database, query_view
from src.preprocessing import (
    DEFAULT_RAW_PATH,
    prepare_data,
    prepare_data_v1,
    transform_features_v2,
)

MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
TIPO_CAMBIO_MXN = 20.0


def find_optimal_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """Encuentra el umbral de probabilidad que maximiza el F1-Score sobre predicciones OOF de entrenamiento."""
    best_thr = 0.50
    best_f1 = -1.0
    for thr in np.arange(0.25, 0.71, 0.01):
        preds = (y_proba >= thr).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thr = float(round(thr, 2))
    return best_thr


def compute_metrics(
    model_name: str,
    version: str,
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float,
) -> dict:
    y_pred = (y_proba >= threshold).astype(int)
    vn, fp, fn, vp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "model": model_name,
        "version": version,
        "threshold": round(float(threshold), 2),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "vn": int(vn),
        "fp": int(fp),
        "fn": int(fn),
        "vp": int(vp),
    }


def export_powerbi_dataset(
    df_raw: pd.DataFrame,
    model: SVC,
    imputer,
    encoder,
    scaler,
    threshold: float,
) -> pd.DataFrame:
    """Genera el CSV maestro enriquecido en MXN compatible con el tablero de Power BI."""
    X_sc = transform_features_v2(df_raw, imputer, encoder, scaler)
    probas = model.predict_proba(X_sc)[:, 1]
    preds = (probas >= threshold).astype(int)

    df_bi = df_raw.copy()
    df_bi["Pais_ES"] = df_bi["Geography"].map(
        {"France": "Francia", "Germany": "Alemania", "Spain": "España"}
    )
    df_bi["Genero_ES"] = df_bi["Gender"].map({"Female": "Femenino", "Male": "Masculino"})
    df_bi["Estado_Actividad"] = np.where(df_bi["IsActiveMember"] == 1, "Activo", "Inactivo")
    df_bi["Segmento_Edad"] = pd.cut(
        df_bi["Age"],
        bins=[0, 30, 45, 60, 100],
        labels=["Joven (18-30)", "Adulto (31-45)", "Maduro (46-60)", "Senior (60+)"],
    )
    df_bi["Nivel_CreditScore"] = pd.cut(
        df_bi["CreditScore"],
        bins=[0, 580, 670, 740, 900],
        labels=["Bajo (<580)", "Regular (580-669)", "Bueno (670-739)", "Excelente (740+)"],
    )
    df_bi["Saldo_MXN"] = (df_bi["Balance"] * TIPO_CAMBIO_MXN).round(2)
    df_bi["Salario_MXN"] = (df_bi["EstimatedSalary"] * TIPO_CAMBIO_MXN).round(2)
    df_bi["Estado_Real"] = np.where(df_bi["Exited"] == 1, "Abandonó (1)", "Retenido (0)")
    df_bi["Prediccion_SVM"] = preds
    df_bi["Etiqueta_Prediccion"] = np.where(preds == 1, "Riesgo de Fuga", "Cliente Estable")
    df_bi["Probabilidad_Fuga_Pct"] = (probas * 100.0).round(2)
    df_bi["Nivel_Riesgo_SVM"] = pd.cut(
        df_bi["Probabilidad_Fuga_Pct"],
        bins=[-1, 35, 65, 100],
        labels=["1. Riesgo Bajo", "2. Riesgo Moderado", "3. Riesgo Crítico"],
    )
    df_bi["Capital_En_Riesgo_MXN"] = np.where(preds == 1, df_bi["Saldo_MXN"], 0.0)

    out_file = PROCESSED_DIR / "churn_powerbi_dashboard.csv"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    df_bi.to_csv(out_file, index=False, encoding="utf-8-sig")
    print(f"[+] Dataset maestro para Power BI generado en: '{out_file}'")
    return df_bi


def run_pipeline() -> dict:
    print("=== BANK CHURN ANALYTICS v2.0 — PIPELINE DE DATOS Y MODELADO ===")

    if not DEFAULT_RAW_PATH.exists():
        raise FileNotFoundError(f"No se encontró el dataset en '{DEFAULT_RAW_PATH}'.")

    # 1. Baseline v1 (8 variables originales, sin balanceo, umbral 0.50)
    print("\n[1/4] Reproduciendo SVM RBF v1 (Baseline histórico)...")
    v1 = prepare_data_v1(DEFAULT_RAW_PATH)
    svm_v1 = SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=42)
    svm_v1.fit(v1["X_train"], v1["y_train"])
    proba_v1 = svm_v1.predict_proba(v1["X_test"])[:, 1]
    res_v1 = compute_metrics("SVM RBF (v1 Baseline)", "v1", v1["y_test"], proba_v1, 0.50)

    # 2. Preprocesamiento v2 (10 variables + 3 derivadas, cero data leakage)
    print("\n[2/4] Ejecutando preprocesamiento v2 y comparativa de modelos...")
    v2 = prepare_data(DEFAULT_RAW_PATH, save_clean_csv=True)
    X_train, X_test = v2["X_train"], v2["X_test"]
    y_train, y_test = v2["y_train"], v2["y_test"]

    candidates = {
        "Logistic Regression (v2)": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "Random Forest (v2)": RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=4,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
        "SVM RBF (v2 Optimizado)": SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight="balanced",
            probability=True,
            random_state=42,
        ),
    }

    benchmarks = [res_v1]
    fitted_models = {}
    test_probas = {"SVM RBF (v1 Baseline)": proba_v1.tolist()}

    for name, clf in candidates.items():
        print(f"    -> Optimizando umbral (CV 3-fold) y entrenando: {name}...")
        oof_proba = cross_val_predict(
            clf, X_train, y_train, cv=3, method="predict_proba", n_jobs=-1
        )[:, 1]
        opt_thr = find_optimal_threshold(y_train, oof_proba)

        clf.fit(X_train, y_train)
        proba_test = clf.predict_proba(X_test)[:, 1]
        metrics = compute_metrics(name, "v2", y_test, proba_test, opt_thr)
        benchmarks.append(metrics)
        fitted_models[name] = (clf, opt_thr)
        test_probas[name] = proba_test.tolist()

    df_bench = pd.DataFrame(benchmarks)
    print("\n[*] Tabla Comparativa de Modelos (Conjunto de Prueba — 2,000 clientes):")
    print(
        df_bench[
            ["model", "threshold", "accuracy", "precision", "recall", "f1", "roc_auc"]
        ].to_string(index=False)
    )

    # 3. Persistir artefactos del modelo principal SVM RBF v2 + Random Forest de respaldo
    print("\n[3/4] Guardando artefactos .joblib y metadatos...")
    svm_v2, svm_v2_thr = fitted_models["SVM RBF (v2 Optimizado)"]
    rf_v2, rf_v2_thr = fitted_models["Random Forest (v2)"]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(svm_v2, MODELS_DIR / "svm_model.joblib")
    joblib.dump(rf_v2, MODELS_DIR / "rf_model.joblib")
    joblib.dump(v2["imputer"], MODELS_DIR / "imputer.joblib")
    joblib.dump(v2["encoder"], MODELS_DIR / "encoder.joblib")
    joblib.dump(v2["scaler"], MODELS_DIR / "scaler.joblib")

    # 4. Exportar dataset enriquecido para Power BI y construir SQLite + vistas SQL
    print("\n[4/4] Exportando CSV para Power BI y construyendo base SQLite...")
    df_bi = export_powerbi_dataset(
        v2["df_raw"], svm_v2, v2["imputer"], v2["encoder"], v2["scaler"], svm_v2_thr
    )
    build_analytics_database(df_bi, df_bench)

    kpis_sql = query_view("vw_executive_kpis").iloc[0].to_dict()
    by_country_sql = query_view("vw_risk_by_country")
    print("\n[*] Verificación directa desde SQLite (vw_risk_by_country):")
    print(by_country_sql.to_string(index=False))

    metadata = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "primary_model": "SVM RBF (v2 Optimizado)",
        "optimal_threshold": svm_v2_thr,
        "rf_threshold": rf_v2_thr,
        "feature_names": v2["feature_names"],
        "data_audit": v2["audit"],
        "executive_kpis": kpis_sql,
        "benchmarks": benchmarks,
    }
    (MODELS_DIR / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (REPORTS_DIR / "metrics_summary.json").write_text(
        json.dumps(
            {"metadata": metadata, "y_test": y_test.tolist(), "test_probas": test_probas},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\n[+] Metadatos guardados en '{MODELS_DIR / 'model_metadata.json'}'")
    return metadata


if __name__ == "__main__":
    run_pipeline()