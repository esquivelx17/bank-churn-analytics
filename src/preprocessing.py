"""
Módulo de Ingesta, Limpieza ETL, Ingeniería de Características y Escalado sin Data Leakage.
Soporta tanto el esquema v1 (baseline de 8 variables) como el esquema v2 (10 variables + 3 derivadas).
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_RAW_PATH = ROOT_DIR / "data" / "raw" / "Churn_Modelling.csv"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

CAT_COLS = ["Geography", "Gender"]

RAW_NUM_COLS_V1 = [
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "EstimatedSalary",
]
RAW_FEATURES_V1 = [
    "CreditScore",
    "Geography",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "EstimatedSalary",
]

RAW_NUM_COLS_V2 = [
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]
RAW_FEATURES_V2 = [
    "CreditScore",
    "Geography",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]

ENGINEERED_COLS = [
    "Balance_Salary_Ratio",
    "Products_Per_Tenure",
    "Is_Zero_Balance",
]
ALL_NUM_COLS_V2 = RAW_NUM_COLS_V2 + ENGINEERED_COLS


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega variables financieras derivadas de alto valor predictivo."""
    out = df.copy()
    out["Balance_Salary_Ratio"] = out["Balance"] / (out["EstimatedSalary"] + 1.0)
    out["Products_Per_Tenure"] = out["NumOfProducts"] / (out["Tenure"] + 1.0)
    out["Is_Zero_Balance"] = (out["Balance"] <= 0).astype(float)
    return out


def load_clean_raw_dataset(filepath: str | Path = DEFAULT_RAW_PATH) -> tuple[pd.DataFrame, dict]:
    """Carga el CSV crudo, valida esquema, elimina duplicados y audita calidad."""
    df = pd.read_csv(filepath)
    initial_rows = len(df)
    required = set(RAW_FEATURES_V2 + ["Exited"])
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(f"Columnas faltantes en el dataset: {sorted(missing_cols)}")

    df = df.drop_duplicates().reset_index(drop=True)
    duplicates_removed = initial_rows - len(df)
    nulls_detected = int(df[RAW_FEATURES_V2].isna().sum().sum())

    audit = {
        "initial_rows": initial_rows,
        "valid_rows": len(df),
        "duplicates_removed": duplicates_removed,
        "nulls_detected": nulls_detected,
    }
    return df, audit


def _clean_feature_names(encoder: ColumnTransformer) -> list[str]:
    return [name.split("__", 1)[-1] for name in encoder.get_feature_names_out()]


def transform_features_v2(
    df_raw: pd.DataFrame,
    imputer: SimpleImputer,
    encoder: ColumnTransformer,
    scaler: StandardScaler,
) -> np.ndarray:
    """Aplica exactamente las mismas transformaciones v2 a datos nuevos o completos."""
    X_df = df_raw[RAW_FEATURES_V2].copy()
    X_df[RAW_NUM_COLS_V2] = imputer.transform(X_df[RAW_NUM_COLS_V2])
    X_df = add_engineered_features(X_df)
    X_enc = np.asarray(encoder.transform(X_df[CAT_COLS + ALL_NUM_COLS_V2]), dtype=np.float32)
    return scaler.transform(X_enc)


def prepare_data_v1(filepath: str | Path = DEFAULT_RAW_PATH) -> dict:
    """Reproduce el preprocesamiento v1 (8 variables originales) para contraste histórico."""
    df, audit = load_clean_raw_dataset(filepath)
    X_df = df[RAW_FEATURES_V1].copy()
    y = df["Exited"].astype(int).values

    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X_df, y, test_size=0.20, random_state=42, stratify=y
    )

    imputer = SimpleImputer(strategy="mean")
    X_train_df[RAW_NUM_COLS_V1] = imputer.fit_transform(X_train_df[RAW_NUM_COLS_V1])
    X_test_df[RAW_NUM_COLS_V1] = imputer.transform(X_test_df[RAW_NUM_COLS_V1])

    encoder = ColumnTransformer(
        transformers=[
            ("one_hot", OneHotEncoder(categories="auto", drop="first", sparse_output=False), CAT_COLS)
        ],
        remainder="passthrough",
    )
    X_train_enc = np.asarray(encoder.fit_transform(X_train_df[CAT_COLS + RAW_NUM_COLS_V1]), dtype=np.float32)
    X_test_enc = np.asarray(encoder.transform(X_test_df[CAT_COLS + RAW_NUM_COLS_V1]), dtype=np.float32)

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train_enc)
    X_test_sc = scaler.transform(X_test_enc)

    return {
        "X_train": X_train_sc,
        "X_test": X_test_sc,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": _clean_feature_names(encoder),
        "audit": audit,
    }


def prepare_data(filepath: str | Path = DEFAULT_RAW_PATH, save_clean_csv: bool = True) -> dict:
    """
    Pipeline v2 completo sin fuga de datos:
    1. Validación de esquema y eliminación de duplicados.
    2. Split estratificado 80/20 ANTES de imputar, codificar y escalar.
    3. Imputación por mediana (ajustada solo en train) + Feature Engineering.
    4. OneHotEncoder(drop='first') + StandardScaler (ajustados solo en train).
    """
    df, audit = load_clean_raw_dataset(filepath)
    X_df = df[RAW_FEATURES_V2].copy()
    y = df["Exited"].astype(int).values

    print(
        f"[*] ETL v2: {audit['valid_rows']:,} registros válidos | "
        f"Duplicados eliminados: {audit['duplicates_removed']} | "
        f"Nulos detectados: {audit['nulls_detected']}"
    )

    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X_df, y, test_size=0.20, random_state=42, stratify=y
    )

    imputer = SimpleImputer(strategy="median")
    X_train_df = X_train_df.copy()
    X_test_df = X_test_df.copy()
    X_train_df[RAW_NUM_COLS_V2] = imputer.fit_transform(X_train_df[RAW_NUM_COLS_V2])
    X_test_df[RAW_NUM_COLS_V2] = imputer.transform(X_test_df[RAW_NUM_COLS_V2])

    X_train_fe = add_engineered_features(X_train_df)
    X_test_fe = add_engineered_features(X_test_df)

    if save_clean_csv:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        df_clean = X_df.copy()
        df_clean[RAW_NUM_COLS_V2] = imputer.transform(df_clean[RAW_NUM_COLS_V2])
        df_clean = add_engineered_features(df_clean)
        df_clean["Exited"] = y
        df_clean.to_csv(PROCESSED_DIR / "churn_imputed.csv", index=False)

    ordered_cols = CAT_COLS + ALL_NUM_COLS_V2
    encoder = ColumnTransformer(
        transformers=[
            (
                "one_hot",
                OneHotEncoder(
                    categories="auto",
                    drop="first",
                    sparse_output=False,
                    handle_unknown="ignore",
                ),
                CAT_COLS,
            )
        ],
        remainder="passthrough",
    )

    X_train_enc = np.asarray(encoder.fit_transform(X_train_fe[ordered_cols]), dtype=np.float32)
    X_test_enc = np.asarray(encoder.transform(X_test_fe[ordered_cols]), dtype=np.float32)

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train_enc)
    X_test_sc = scaler.transform(X_test_enc)

    feature_names = _clean_feature_names(encoder)
    print(
        f"[*] Partición estratificada 80/20 -> Train: {X_train_sc.shape} | "
        f"Test: {X_test_sc.shape} | Features: {len(feature_names)}"
    )

    return {
        "df_raw": df,
        "X_train": X_train_sc,
        "X_test": X_test_sc,
        "y_train": y_train,
        "y_test": y_test,
        "imputer": imputer,
        "encoder": encoder,
        "scaler": scaler,
        "feature_names": feature_names,
        "audit": audit,
    }


if __name__ == "__main__":
    bundle = prepare_data()
    print("[+] Features finales v2:", bundle["feature_names"])