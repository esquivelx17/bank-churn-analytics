"""
Capa de Ingeniería de Datos: persistencia analítica en SQLite y vistas SQL reproducibles.
"""

from pathlib import Path
import sqlite3
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = ROOT_DIR / "data" / "processed" / "bank_churn.db"
SQL_VIEWS_PATH = ROOT_DIR / "sql" / "analytics_views.sql"

ANALYTICS_VIEWS_SQL = """-- Vistas analíticas para Bank Churn Analytics (SQLite)

DROP VIEW IF EXISTS vw_executive_kpis;
CREATE VIEW vw_executive_kpis AS
SELECT
    COUNT(*) AS total_clientes,
    SUM(Prediccion_SVM) AS clientes_en_riesgo,
    ROUND(AVG(Probabilidad_Fuga_Pct), 2) AS prob_media_fuga_pct,
    ROUND(SUM(Capital_En_Riesgo_MXN), 2) AS capital_en_riesgo_mxn,
    ROUND(AVG(Saldo_MXN), 2) AS saldo_promedio_mxn
FROM customers_scored;

DROP VIEW IF EXISTS vw_risk_by_country;
CREATE VIEW vw_risk_by_country AS
SELECT
    Pais_ES AS pais,
    COUNT(*) AS total_clientes,
    SUM(Prediccion_SVM) AS clientes_en_riesgo,
    ROUND(100.0 * SUM(Prediccion_SVM) / COUNT(*), 2) AS tasa_riesgo_pct,
    ROUND(AVG(Probabilidad_Fuga_Pct), 2) AS prob_media_pct,
    ROUND(SUM(Capital_En_Riesgo_MXN), 2) AS capital_en_riesgo_mxn
FROM customers_scored
GROUP BY Pais_ES
ORDER BY capital_en_riesgo_mxn DESC;

DROP VIEW IF EXISTS vw_risk_by_products;
CREATE VIEW vw_risk_by_products AS
SELECT
    NumOfProducts AS num_productos,
    COUNT(*) AS total_clientes,
    SUM(Prediccion_SVM) AS clientes_en_riesgo,
    ROUND(AVG(Probabilidad_Fuga_Pct), 2) AS prob_media_pct,
    ROUND(SUM(Capital_En_Riesgo_MXN), 2) AS capital_en_riesgo_mxn
FROM customers_scored
GROUP BY NumOfProducts
ORDER BY NumOfProducts;

DROP VIEW IF EXISTS vw_risk_by_activity;
CREATE VIEW vw_risk_by_activity AS
SELECT
    Estado_Actividad AS actividad,
    COUNT(*) AS total_clientes,
    SUM(Prediccion_SVM) AS clientes_en_riesgo,
    ROUND(AVG(Probabilidad_Fuga_Pct), 2) AS prob_media_pct,
    ROUND(SUM(Capital_En_Riesgo_MXN), 2) AS capital_en_riesgo_mxn
FROM customers_scored
GROUP BY Estado_Actividad;

DROP VIEW IF EXISTS vw_top_high_risk_clients;
CREATE VIEW vw_top_high_risk_clients AS
SELECT
    CustomerId,
    Surname,
    Pais_ES,
    Genero_ES,
    Age,
    NumOfProducts,
    Estado_Actividad,
    Saldo_MXN,
    Probabilidad_Fuga_Pct,
    Nivel_Riesgo_SVM
FROM customers_scored
WHERE Prediccion_SVM = 1
ORDER BY Probabilidad_Fuga_Pct DESC, Saldo_MXN DESC
LIMIT 25;
"""


def build_analytics_database(
    df_scored: pd.DataFrame,
    df_benchmarks: pd.DataFrame,
    db_path: Path = DB_PATH,
) -> Path:
    """Persiste tablas principales y crea vistas analíticas SQL en SQLite."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    SQL_VIEWS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SQL_VIEWS_PATH.write_text(ANALYTICS_VIEWS_SQL, encoding="utf-8")

    with sqlite3.connect(db_path) as conn:
        df_scored.to_sql("customers_scored", conn, if_exists="replace", index=False)
        df_benchmarks.to_sql("model_benchmarks", conn, if_exists="replace", index=False)
        conn.executescript(ANALYTICS_VIEWS_SQL)

    print(f"[+] Base analítica SQLite actualizada en: '{db_path}'")
    print(f"[+] Vistas SQL exportadas en: '{SQL_VIEWS_PATH}'")
    return db_path


def sync_new_predictions_table(df_new: pd.DataFrame, db_path: Path = DB_PATH) -> None:
    """Sincroniza la tabla de clientes nuevos evaluados en SQLite."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        df_new.to_sql("new_client_predictions", conn, if_exists="replace", index=False)


def query_view(view_name: str, db_path: Path = DB_PATH) -> pd.DataFrame:
    """Ejecuta una lectura rápida sobre una vista analítica SQLite."""
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(f"SELECT * FROM {view_name}", conn)