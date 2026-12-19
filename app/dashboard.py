"""
Bank Churn Analytics v2.0 — Plataforma Interactiva de Riesgo y Retención Bancaria.
Consume la base analítica SQLite, el benchmark v1 vs. v2 y los artefactos .joblib
para análisis de cartera, simulación individual y scoring por lotes (Batch CSV).
"""

import json
import sqlite3
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)

from src.preprocessing import transform_features_v2

# ------------------------------------------------------------------------------
# CONFIGURACIÓN DE PÁGINA Y ESTILOS
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="Bank Churn Analytics · Risk & Retention Engine",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .stApp { background-color: #F1F5F9; color: #0F172A; }
    section[data-testid="stSidebar"] {
        background-color: #0F172A;
        color: #F8FAFC;
    }
    section[data-testid="stSidebar"] * { color: #E2E8F0 !important; }
    section[data-testid="stSidebar"] hr { border-color: #334155 !important; }
    section[data-testid="stSidebar"] code {
        background-color: #1E293B !important;
        color: #38BDF8 !important;
        border: 1px solid #334155 !important;
        padding: 2px 6px !important;
        border-radius: 5px !important;
    }
    .hero-card {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 65%, #1D4ED8 100%);
        color: #FFFFFF;
        border-radius: 14px;
        padding: 1.45rem 1.9rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.18);
    }
    .hero-badge {
        display: inline-block;
        background-color: rgba(255, 255, 255, 0.14);
        color: #E0F2FE;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 1.1px;
        text-transform: uppercase;
        padding: 4px 12px;
        border-radius: 20px;
        margin-bottom: 0.45rem;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 800;
        margin: 0;
        color: #FFFFFF;
    }
    .hero-subtitle {
        font-size: 0.92rem;
        color: #CBD5E1;
        margin-top: 0.35rem;
    }
    .section-card {
        background-color: #FFFFFF;
        border-left: 5px solid #1D4ED8;
        border-radius: 10px;
        padding: 0.85rem 1.2rem;
        margin: 0.8rem 0;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05);
    }
    .section-step {
        color: #1D4ED8;
        font-size: 0.74rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.9px;
    }
    .section-title {
        color: #0F172A;
        font-size: 1.08rem;
        font-weight: 700;
        margin: 2px 0;
    }
    .section-desc {
        color: #475569;
        font-size: 0.87rem;
        margin: 0;
    }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 4px solid #1D4ED8;
        border-radius: 12px;
        padding: 0.9rem 1.05rem;
        box-shadow: 0 3px 10px rgba(15, 23, 42, 0.04);
    }
    div[data-testid="stMetricLabel"] { color: #475569 !important; font-weight: 600 !important; }
    div[data-testid="stMetricValue"] { color: #0F172A !important; font-weight: 800 !important; }
    .verdict-safe {
        background-color: #FFFFFF; border: 1.5px solid #16A34A;
        border-left: 8px solid #16A34A; border-radius: 12px; padding: 1rem 1.3rem;
    }
    .verdict-risk {
        background-color: #FFFFFF; border: 1.5px solid #DC2626;
        border-left: 8px solid #DC2626; border-radius: 12px; padding: 1rem 1.3rem;
    }
    .verdict-margin {
        background-color: #FFFFFF; border: 1.5px solid #D97706;
        border-left: 8px solid #D97706; border-radius: 12px; padding: 1rem 1.3rem;
    }
</style>
""",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------------------
# RUTAS Y DICCIONARIOS
# ------------------------------------------------------------------------------
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
RAW_DATA_PATH = ROOT_DIR / "data" / "raw" / "Churn_Modelling.csv"
DB_PATH = PROCESSED_DIR / "bank_churn.db"
SQL_VIEWS_PATH = ROOT_DIR / "sql" / "analytics_views.sql"
TIPO_CAMBIO_MXN = 20.0

PAISES_MAP = {
    "México": "Spain",
    "Alemania": "Germany",
    "Francia": "France",
    "España": "Spain",
}
GENEROS_MAP = {"Femenino": "Female", "Masculino": "Male"}
PRODUCTOS_MAP = {
    "1 - Cuenta de Débito / Nómina": 1,
    "2 - Débito + Tarjeta de Crédito": 2,
    "3 - Débito + Crédito + Inversión": 3,
    "4 - Portafolio Patrimonial Completo": 4,
}
FEATURE_LABELS_ES = {
    "Geography_Germany": "Región: Alemania",
    "Geography_Spain": "Región: España / MX",
    "Gender_Male": "Género: Masculino",
    "CreditScore": "Buró de Crédito",
    "Age": "Edad",
    "Tenure": "Antigüedad (Años)",
    "Balance": "Saldo Homologado",
    "NumOfProducts": "Núm. Productos",
    "HasCrCard": "Tiene Tarjeta Crédito",
    "IsActiveMember": "Miembro Activo",
    "EstimatedSalary": "Ingreso Estimado",
    "Balance_Salary_Ratio": "Ratio Saldo / Ingreso",
    "Products_Per_Tenure": "Productos / Antigüedad",
    "Is_Zero_Balance": "Cuenta en Saldo Cero",
}


# ------------------------------------------------------------------------------
# CARGA EN CACHÉ DE ARTEFACTOS Y BASE SQLITE
# ------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Inicializando modelos ML v2...")
def load_artifacts():
    metadata = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    summary = json.loads((REPORTS_DIR / "metrics_summary.json").read_text(encoding="utf-8"))
    try:
        svm_model = joblib.load(MODELS_DIR / "svm_model.joblib")
        rf_model = joblib.load(MODELS_DIR / "rf_model.joblib")
        imputer = joblib.load(MODELS_DIR / "imputer.joblib")
        encoder = joblib.load(MODELS_DIR / "encoder.joblib")
        scaler = joblib.load(MODELS_DIR / "scaler.joblib")
    except Exception:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.svm import SVC
        from src.preprocessing import prepare_data

        v2 = prepare_data(RAW_DATA_PATH, save_clean_csv=False)

        svm_model = SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight="balanced",
            probability=True,
            random_state=42,
        )
        svm_model.fit(v2["X_train"], v2["y_train"])

        rf_model = RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=4,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        )
        rf_model.fit(v2["X_train"], v2["y_train"])

        imputer = v2["imputer"]
        encoder = v2["encoder"]
        scaler = v2["scaler"]

    return svm_model, rf_model, imputer, encoder, scaler, metadata, summary


@st.cache_data
def load_sql_tables():
    with sqlite3.connect(DB_PATH) as conn:
        df_customers = pd.read_sql_query("SELECT * FROM customers_scored", conn)
        df_country = pd.read_sql_query("SELECT * FROM vw_risk_by_country", conn)
        df_products = pd.read_sql_query("SELECT * FROM vw_risk_by_products", conn)
        df_activity = pd.read_sql_query("SELECT * FROM vw_risk_by_activity", conn)
        df_top = pd.read_sql_query("SELECT * FROM vw_top_high_risk_clients", conn)
    return df_customers, df_country, df_products, df_activity, df_top


@st.cache_data
def load_pca_reference(_imputer, _encoder, _scaler):
    df_sample = pd.read_csv(RAW_DATA_PATH).drop_duplicates().sample(600, random_state=42)
    X_sc = transform_features_v2(df_sample, _imputer, _encoder, _scaler)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_sc)
    df_plot = pd.DataFrame({
        "PC1": coords[:, 0],
        "PC2": coords[:, 1],
        "Estado": np.where(df_sample["Exited"] == 1, "Abandona (1)", "Estable (0)"),
        "Edad": df_sample["Age"].values,
        "Saldo_MXN": (df_sample["Balance"].values * TIPO_CAMBIO_MXN).round(0),
        "País": df_sample["Geography"].map({"France": "Francia", "Germany": "Alemania", "Spain": "España"}).values,
        "Activo": np.where(df_sample["IsActiveMember"] == 1, "Sí", "No"),
    })
    return df_plot, pca


try:
    svm_model, rf_model, imputer, encoder, scaler, metadata, summary = load_artifacts()
    df_customers, df_country_sql, df_products_sql, df_activity_sql, df_top_sql = load_sql_tables()
except Exception as exc:
    st.error(
        f"No se pudieron cargar los artefactos v2. Ejecuta primero `python src/train.py`: {exc}"
    )
    st.stop()

OPT_THR_SVM = float(metadata["optimal_threshold"])
OPT_THR_RF = float(metadata["rf_threshold"])
FEATURE_NAMES = metadata["feature_names"]
DF_BENCH = pd.DataFrame(metadata["benchmarks"])

# ------------------------------------------------------------------------------
# BARRA LATERAL (RESUMEN DE ARQUITECTURA Y NAVEGACIÓN)
# ------------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🏦 Bank Churn Analytics")
    st.caption("Motor de Scoring de Fuga Bancaria · v2.0")
    st.divider()

    st.markdown("### Arquitectura del Sistema")
    st.markdown(
        """
- **Datos:** 10,000 clientes bancarios reales (homologados a MXN)
- **Ingeniería de Datos:** ETL sin *data leakage* + **SQLite** con 5 vistas SQL
- **Modelado v2:** SVM RBF optimizado + contraste con Random Forest y Regresión Logística
- **BI Corporativo:** Tablero ejecutivo de 7 páginas en **Power BI**
        """
    )
    st.divider()

    v1_row = DF_BENCH[DF_BENCH["model"] == "SVM RBF (v1 Baseline)"].iloc[0]
    v2_row = DF_BENCH[DF_BENCH["model"] == metadata["primary_model"]].iloc[0]
    st.markdown("### Salto v1 → v2 (SVM RBF)")
    st.markdown(
        f"""
- **Recall Fuga:** `{v1_row['recall']*100:.1f}%` → **`{v2_row['recall']*100:.1f}%`**
- **F1-Score:** `{v1_row['f1']:.3f}` → **`{v2_row['f1']:.3f}`**
- **ROC-AUC:** `{v1_row['roc_auc']:.4f}` → **`{v2_row['roc_auc']:.4f}`**
- **Umbral Óptimo:** `{OPT_THR_SVM:.2f}` (CV 3-fold)
        """
    )
    st.divider()
    st.caption("Desarrollado por Emilio Esquivel · Python · SQL · Scikit-Learn · Plotly · Power BI")

# ------------------------------------------------------------------------------
# ENCABEZADO HERO
# ------------------------------------------------------------------------------
st.markdown(
    """
<div class="hero-card">
    <div class="hero-badge">Data Engineering · Machine Learning · Business Intelligence (MXN)</div>
    <div class="hero-title">Bank Churn Analytics — Plataforma Predictiva de Retención Bancaria</div>
    <div class="hero-subtitle">
        Pipeline ETL + SQLite + Comparativa de Modelos (SVM RBF v2, Random Forest y Regresión Logística) con Simulador en Vivo y Scoring por Lotes.
    </div>
</div>
""",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------------------
# 4 PESTAÑAS PRINCIPALES
# ------------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Panorama de Cartera (SQL)",
    "🔬 Benchmark de Modelos (v1 vs. v2)",
    "🎛️ Simulador Individual en Vivo",
    "📂 Scoring por Lotes (Batch CSV)",
])

# ==============================================================================
# PESTAÑA 1: PANORAMA DE CARTERA (SQLITE + EXPLORACIÓN INTERACTIVA)
# ==============================================================================
with tab1:
    st.markdown(
        """
    <div class="section-card">
        <div class="section-step">Capa de Datos · SQLite (bank_churn.db)</div>
        <div class="section-title">Exploración Ejecutiva de Cartera y Exposición Financiera (MXN)</div>
        <p class="section-desc">Filtra la base de 10,000 clientes puntuados por el modelo SVM RBF v2 para identificar focos geográficos, de actividad y tenencia de productos.</p>
    </div>
    """,
        unsafe_allow_html=True,
    )

    f1, f2, f3, f4 = st.columns([1, 0.9, 0.85, 1.45])
    paises_sel = f1.multiselect(
        "País", options=sorted(df_customers["Pais_ES"].dropna().unique()), default=sorted(df_customers["Pais_ES"].dropna().unique())
    )
    generos_sel = f2.multiselect(
        "Género", options=sorted(df_customers["Genero_ES"].dropna().unique()), default=sorted(df_customers["Genero_ES"].dropna().unique())
    )
    actividad_sel = f3.multiselect(
        "Actividad", options=sorted(df_customers["Estado_Actividad"].dropna().unique()), default=sorted(df_customers["Estado_Actividad"].dropna().unique())
    )
    riesgo_sel = f4.multiselect(
        "Nivel de Riesgo",
        options=sorted(df_customers["Nivel_Riesgo_SVM"].dropna().unique()),
        default=sorted(df_customers["Nivel_Riesgo_SVM"].dropna().unique()),
    )

    df_filt = df_customers[
        df_customers["Pais_ES"].isin(paises_sel)
        & df_customers["Genero_ES"].isin(generos_sel)
        & df_customers["Estado_Actividad"].isin(actividad_sel)
        & df_customers["Nivel_Riesgo_SVM"].isin(riesgo_sel)
    ]

    if df_filt.empty:
        st.warning("No hay registros con los filtros seleccionados. Ajusta los filtros arriba.")
    else:
        total_cli = len(df_filt)
        en_riesgo = int(df_filt["Prediccion_SVM"].sum())
        tasa_riesgo = (en_riesgo / total_cli) * 100
        cap_riesgo = float(df_filt["Capital_En_Riesgo_MXN"].sum())
        prob_media = float(df_filt["Probabilidad_Fuga_Pct"].mean())

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Clientes Analizados", f"{total_cli:,}")
        k2.metric("Clientes en Riesgo (SVM v2)", f"{en_riesgo:,}", f"{tasa_riesgo:.1f}% de la cartera", delta_color="off")
        k3.metric("Capital en Riesgo (MXN)", f"${cap_riesgo / 1e9:.2f} mil M" if cap_riesgo >= 1e9 else f"${cap_riesgo / 1e6:,.1f} M")
        k4.metric("Probabilidad Media de Fuga", f"{prob_media:.2f}%")

        st.markdown("<br>", unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        with c1:
            geo_agg = (
                df_filt.groupby("Pais_ES", as_index=False)
                .agg(
                    Clientes=("CustomerId", "count"),
                    En_Riesgo=("Prediccion_SVM", "sum"),
                    Capital_Riesgo_M=("Capital_En_Riesgo_MXN", lambda s: s.sum() / 1e6),
                    Prob_Media=("Probabilidad_Fuga_Pct", "mean"),
                )
                .sort_values("Capital_Riesgo_M", ascending=False)
            )
            geo_agg["Tasa_Riesgo_Pct"] = (geo_agg["En_Riesgo"] / geo_agg["Clientes"] * 100).round(1)
            max_geo = float(geo_agg["Capital_Riesgo_M"].max()) if not geo_agg.empty else 100.0
            fig_geo = px.bar(
                geo_agg,
                x="Pais_ES",
                y="Capital_Riesgo_M",
                color="Tasa_Riesgo_Pct",
                text=geo_agg.apply(lambda r: f"${r['Capital_Riesgo_M']:,.0f}M<br>({r['Tasa_Riesgo_Pct']}%)", axis=1),
                color_continuous_scale=["#93C5FD", "#1D4ED8", "#991B1B"],
                labels={"Pais_ES": "País", "Capital_Riesgo_M": "Capital en Riesgo (Millones MXN)", "Tasa_Riesgo_Pct": "Tasa Riesgo (%)"},
                title="Capital en Riesgo y Tasa de Alerta por Mercado",
            )
            fig_geo.update_traces(textposition="outside", cliponaxis=False)
            fig_geo.update_layout(
                paper_bgcolor="#FFFFFF", plot_bgcolor="#F8FAFC", height=380,
                margin=dict(t=60, b=20, l=20, r=20),
                yaxis=dict(range=[0, max_geo * 1.22]),
            )
            st.plotly_chart(fig_geo, use_container_width=True)

        with c2:
            prod_agg = (
                df_filt.groupby("NumOfProducts", as_index=False)
                .agg(
                    Clientes=("CustomerId", "count"),
                    En_Riesgo=("Prediccion_SVM", "sum"),
                    Capital_Riesgo_M=("Capital_En_Riesgo_MXN", lambda s: s.sum() / 1e6),
                )
            )
            prod_agg["Productos"] = prod_agg["NumOfProducts"].astype(str) + " prod."
            max_prod = float(prod_agg["Capital_Riesgo_M"].max()) if not prod_agg.empty else 100.0
            fig_prod = px.bar(
                prod_agg,
                x="Productos",
                y="Capital_Riesgo_M",
                color="Productos",
                text=prod_agg["Capital_Riesgo_M"].map(lambda v: f"${v:,.0f}M"),
                color_discrete_sequence=["#1D4ED8", "#10B981", "#F59E0B", "#DC2626"],
                labels={"Capital_Riesgo_M": "Capital en Riesgo (Millones MXN)"},
                title="Exposición Financiera por Número de Productos Contratados",
            )
            fig_prod.update_traces(textposition="outside", cliponaxis=False)
            fig_prod.update_layout(
                paper_bgcolor="#FFFFFF", plot_bgcolor="#F8FAFC", showlegend=False, height=380,
                margin=dict(t=60, b=20, l=20, r=20),
                yaxis=dict(range=[0, max_prod * 1.18]),
            )
            st.plotly_chart(fig_prod, use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            age_agg = (
                df_filt.groupby(["Segmento_Edad", "Nivel_Riesgo_SVM"], as_index=False)
                .size()
                .rename(columns={"size": "Clientes"})
            )
            fig_age = px.bar(
                age_agg,
                x="Clientes",
                y="Segmento_Edad",
                color="Nivel_Riesgo_SVM",
                orientation="h",
                color_discrete_map={
                    "1. Riesgo Bajo": "#60A5FA",
                    "2. Riesgo Moderado": "#F59E0B",
                    "3. Riesgo Crítico": "#DC2626",
                },
                category_orders={"Segmento_Edad": ["Joven (18-30)", "Adulto (31-45)", "Maduro (46-60)", "Senior (60+)"]},
                labels={"Segmento_Edad": "Segmento de Edad", "Nivel_Riesgo_SVM": "Nivel de Riesgo"},
                title="Distribución de Riesgo por Segmento de Edad",
            )
            fig_age.update_layout(
                paper_bgcolor="#FFFFFF", plot_bgcolor="#F8FAFC", height=350, margin=dict(t=50, b=20, l=20, r=20),
                legend=dict(orientation="h", y=-0.22, title_text=""),
            )
            st.plotly_chart(fig_age, use_container_width=True)

        with c4:
            act_agg = (
                df_filt.groupby(["Estado_Actividad", "Etiqueta_Prediccion"], as_index=False)
                .agg(Clientes=("CustomerId", "count"), Saldo_Prom=("Saldo_MXN", "mean"))
            )
            fig_act = px.bar(
                act_agg,
                x="Estado_Actividad",
                y="Clientes",
                color="Etiqueta_Prediccion",
                barmode="group",
                color_discrete_map={"Cliente Estable": "#3B82F6", "Riesgo de Fuga": "#DC2626"},
                text_auto=True,
                labels={"Estado_Actividad": "Actividad del Cliente", "Etiqueta_Prediccion": "Dictamen"},
                title="Impacto de la Actividad del Cliente (Variable v2: IsActiveMember)",
            )
            fig_act.update_layout(
                paper_bgcolor="#FFFFFF", plot_bgcolor="#F8FAFC", height=350, margin=dict(t=50, b=20, l=20, r=20),
                legend=dict(orientation="h", y=-0.22, title_text=""),
            )
            st.plotly_chart(fig_act, use_container_width=True)

        st.markdown("#### 🎯 Top 15 Clientes Prioritarios para Campaña de Retención")
        top15 = (
            df_filt[df_filt["Prediccion_SVM"] == 1]
            .sort_values(["Probabilidad_Fuga_Pct", "Saldo_MXN"], ascending=[False, False])
            .head(15)[
                ["CustomerId", "Surname", "Pais_ES", "Age", "NumOfProducts", "Estado_Actividad", "Saldo_MXN", "Probabilidad_Fuga_Pct", "Nivel_Riesgo_SVM"]
            ]
        )
        st.dataframe(
            top15,
            use_container_width=True,
            hide_index=True,
            column_config={
                "CustomerId": st.column_config.NumberColumn("ID Cliente", format="%d"),
                "Surname": "Apellido",
                "Pais_ES": "País",
                "Age": st.column_config.NumberColumn("Edad", format="%d años"),
                "NumOfProducts": st.column_config.NumberColumn("Productos", format="%d"),
                "Estado_Actividad": "Actividad",
                "Saldo_MXN": st.column_config.NumberColumn("Saldo (MXN)", format="$%,.0f"),
                "Probabilidad_Fuga_Pct": st.column_config.ProgressColumn(
                    "Prob. Fuga (%)", format="%.2f%%", min_value=0, max_value=100
                ),
                "Nivel_Riesgo_SVM": "Nivel de Riesgo",
            },
        )

        with st.expander("🗄️ Ver vistas analíticas SQL ejecutadas en SQLite (`sql/analytics_views.sql`)"):
            if SQL_VIEWS_PATH.exists():
                st.code(SQL_VIEWS_PATH.read_text(encoding="utf-8"), language="sql")
            st.caption("Resumen directo de `vw_risk_by_country` desde `bank_churn.db`:")
            st.dataframe(
                df_country_sql,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "pais": "País",
                    "total_clientes": st.column_config.NumberColumn("Total Clientes", format="%,d"),
                    "clientes_en_riesgo": st.column_config.NumberColumn("En Riesgo", format="%,d"),
                    "tasa_riesgo_pct": st.column_config.NumberColumn("Tasa Riesgo", format="%.2f%%"),
                    "prob_media_pct": st.column_config.NumberColumn("Prob. Media", format="%.2f%%"),
                    "capital_en_riesgo_mxn": st.column_config.NumberColumn("Capital en Riesgo (MXN)", format="$%,.0f"),
                },
            )

# ==============================================================================
# PESTAÑA 2: BENCHMARK DE MODELOS (v1 vs. v2) + UMBRAL INTERACTIVO
# ==============================================================================
with tab2:
    st.markdown(
        """
    <div class="section-card">
        <div class="section-step">Evaluación Científica · Conjunto de Prueba Estratificado (2,000 Clientes)</div>
        <div class="section-title">Evolución del Modelo (v1 Baseline → v2 Optimizado) y Contraste de Algoritmos</div>
        <p class="section-desc">Todos los modelos se evaluaron sobre exactamente los mismos 2,000 clientes de prueba (20%) sin fuga de datos. Los umbrales v2 se calibraron mediante validación cruzada (CV 3-fold) solo en entrenamiento.</p>
    </div>
    """,
        unsafe_allow_html=True,
    )

    rf_row = DF_BENCH[DF_BENCH["model"] == "Random Forest (v2)"].iloc[0]
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Recall SVM (v1 → v2)", f"{v2_row['recall']*100:.2f}%", f"+{(v2_row['recall']-v1_row['recall'])*100:.2f} pts vs v1")
    b2.metric("F1-Score SVM (v1 → v2)", f"{v2_row['f1']:.4f}", f"+{v2_row['f1']-v1_row['f1']:.4f} vs v1")
    b3.metric("ROC-AUC SVM (v1 → v2)", f"{v2_row['roc_auc']:.4f}", f"+{v2_row['roc_auc']-v1_row['roc_auc']:.4f} vs v1")
    b4.metric("Mejor ROC-AUC Global (RF v2)", f"{rf_row['roc_auc']:.4f}", f"Recall {rf_row['recall']*100:.1f}% · F1 {rf_row['f1']:.3f}")

    st.markdown("<br>", unsafe_allow_html=True)

    df_display_bench = DF_BENCH[["model", "threshold", "accuracy", "precision", "recall", "f1", "roc_auc"]].copy()
    df_display_bench.columns = ["Modelo", "Umbral", "Accuracy", "Precision (Fuga)", "Recall (Fuga)", "F1-Score", "ROC-AUC"]
    st.dataframe(
        df_display_bench,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Umbral": st.column_config.NumberColumn("Umbral", format="%.2f"),
            "Accuracy": st.column_config.NumberColumn("Accuracy", format="%.4f"),
            "Precision (Fuga)": st.column_config.NumberColumn("Precision (Fuga)", format="%.4f"),
            "Recall (Fuga)": st.column_config.NumberColumn("Recall (Fuga)", format="%.4f"),
            "F1-Score": st.column_config.NumberColumn("F1-Score", format="%.4f"),
            "ROC-AUC": st.column_config.NumberColumn("ROC-AUC", format="%.4f"),
        },
    )

    st.info(
        "**Lectura técnica:** Incorporar `IsActiveMember`, `HasCrCard`, variables financieras derivadas, balanceo de clases (`class_weight='balanced'`) y ajuste de umbral elevó la detección real de fugas del SVM en **+23.6 puntos porcentuales** (de 163 a 259 fugas detectadas). **Random Forest (v2)** logra el mayor ROC-AUC global (`0.8650`), por lo que ambos modelos se exponen en el simulador en vivo."
    )

    col_roc, col_cm = st.columns([1.15, 1])
    y_test = np.asarray(summary["y_test"])
    test_probas = summary["test_probas"]

    with col_roc:
        fig_roc = go.Figure()
        palette = {
            "SVM RBF (v1 Baseline)": ("#94A3B8", "dash", 2),
            "Logistic Regression (v2)": ("#F59E0B", "dot", 2.2),
            "Random Forest (v2)": ("#10B981", "solid", 2.8),
            "SVM RBF (v2 Optimizado)": ("#1D4ED8", "solid", 3.2),
        }
        for _, row in DF_BENCH.iterrows():
            name = row["model"]
            fpr, tpr, _ = roc_curve(y_test, test_probas[name], pos_label=1)
            color, dash, width = palette.get(name, ("#334155", "solid", 2))
            fig_roc.add_trace(
                go.Scatter(
                    x=fpr, y=tpr, mode="lines",
                    name=f"{name} (AUC={row['roc_auc']:.4f})",
                    line=dict(color=color, dash=dash, width=width),
                )
            )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1], y=[0, 1], mode="lines",
                name="Azar (AUC=0.50)", line=dict(color="#64748B", dash="dash", width=1.5),
            )
        )
        fig_roc.update_layout(
            title="Curvas ROC Comparativas (v1 vs. v2)",
            xaxis_title="Tasa de Falsos Positivos (FPR)",
            yaxis_title="Tasa de Verdaderos Positivos (Recall)",
            paper_bgcolor="#FFFFFF", plot_bgcolor="#F8FAFC", height=440,
            legend=dict(x=0.38, y=0.05, bgcolor="rgba(255,255,255,0.88)"),
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    with col_cm:
        st.markdown("#### 🎚️ Simulador de Umbral y Matriz de Confusión")
        sel_model = st.selectbox(
            "Modelo a inspeccionar",
            options=list(test_probas.keys()),
            index=3,
        )
        default_thr = float(DF_BENCH[DF_BENCH["model"] == sel_model].iloc[0]["threshold"])
        thr_slider = st.slider(
            "Umbral de decisión P(Fuga ≥ umbral)",
            min_value=0.15, max_value=0.85, value=default_thr, step=0.01,
            help="Mueve el umbral para ver el intercambio entre Precisión (menos falsas alarmas) y Recall (más fugas detectadas).",
        )

        probs_sel = np.asarray(test_probas[sel_model])
        preds_sel = (probs_sel >= thr_slider).astype(int)
        cm = confusion_matrix(y_test, preds_sel, labels=[0, 1])
        vn, fp, fn, vp = cm.ravel()

        sm1, sm2, sm3, sm4 = st.columns(4)
        sm1.metric("Accuracy", f"{accuracy_score(y_test, preds_sel)*100:.1f}%")
        sm2.metric("Precision", f"{precision_score(y_test, preds_sel, zero_division=0)*100:.1f}%")
        sm3.metric("Recall", f"{recall_score(y_test, preds_sel, zero_division=0)*100:.1f}%")
        sm4.metric("F1", f"{f1_score(y_test, preds_sel, zero_division=0):.3f}")

        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=["Predicho: Estable (0)", "Predicho: Fuga (1)"],
                y=["Real: Estable (0)", "Real: Fuga (1)"],
                text=[
                    [f"{vn:,}<br>(VN)", f"{fp:,}<br>(FP)"],
                    [f"{fn:,}<br>(FN)", f"{vp:,}<br>(VP)"],
                ],
                texttemplate="%{text}",
                textfont={"size": 14, "color": "#0F172A"},
                colorscale=[[0, "#F8FAFC"], [0.5, "#BAE6FD"], [1, "#60A5FA"]],
                showscale=False,
            )
        )
        fig_cm.update_layout(
            paper_bgcolor="#FFFFFF", height=270, margin=dict(t=15, b=10, l=10, r=10),
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(fig_cm, use_container_width=True)

# ==============================================================================
# PESTAÑA 3: SIMULADOR INDIVIDUAL EN VIVO (SVM v2 + SEGUNDA OPINIÓN RF v2)
# ==============================================================================
with tab3:
    st.markdown(
        """
    <div class="section-card">
        <div class="section-step">Inferencia en Tiempo Real · Artefactos v2 (.joblib)</div>
        <div class="section-title">Simulador Individual de Riesgo de Abandono (MXN)</div>
        <p class="section-desc">Captura el perfil de un cliente nuevo para obtener el dictamen calibrado del modelo SVM RBF v2, la segunda opinión de Random Forest v2, su perfil de Z-Scores y su ubicación en el espacio PCA 2D.</p>
    </div>
    """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        r1c1, r1c2, r1c3, r1c4, r1c5 = st.columns(5)
        pais_es = r1c1.selectbox("País de Residencia", list(PAISES_MAP.keys()), index=1)
        genero_es = r1c2.selectbox("Género", list(GENEROS_MAP.keys()), index=0)
        edad = r1c3.number_input("Edad (años)", 18, 90, 52)
        antiguedad = r1c4.number_input("Antigüedad (años)", 0, 10, 3)
        credit_score = r1c5.number_input("Score Buró (300-850)", 300, 850, 620, step=5)

        r2c1, r2c2, r2c3, r2c4, r2c5 = st.columns(5)
        saldo_mxn = r2c1.number_input("Saldo en Cuenta ($ MXN)", 0.0, 6000000.0, 2200000.0, step=50000.0, format="%.0f")
        ingreso_mxn = r2c2.number_input("Ingreso Anual ($ MXN)", 0.0, 5000000.0, 1300000.0, step=50000.0, format="%.0f")
        prod_label = r2c3.selectbox("Productos Contratados", list(PRODUCTOS_MAP.keys()), index=0)
        has_card = r2c4.selectbox("¿Tiene Tarjeta de Crédito?", ["Sí", "No"], index=0)
        is_active = r2c5.selectbox("¿Miembro Activo?", ["No", "Sí"], index=0)

    num_productos = PRODUCTOS_MAP[prod_label]
    input_df = pd.DataFrame([{
        "CreditScore": float(credit_score),
        "Geography": PAISES_MAP[pais_es],
        "Gender": GENEROS_MAP[genero_es],
        "Age": float(edad),
        "Tenure": float(antiguedad),
        "Balance": float(saldo_mxn) / TIPO_CAMBIO_MXN,
        "NumOfProducts": float(num_productos),
        "HasCrCard": 1.0 if has_card == "Sí" else 0.0,
        "IsActiveMember": 1.0 if is_active == "Sí" else 0.0,
        "EstimatedSalary": float(ingreso_mxn) / TIPO_CAMBIO_MXN,
    }])

    X_sc = transform_features_v2(input_df, imputer, encoder, scaler)
    svm_proba = float(svm_model.predict_proba(X_sc)[0][1])
    svm_pred = int(svm_proba >= OPT_THR_SVM)
    svm_dist = float(svm_model.decision_function(X_sc)[0])

    rf_proba = float(rf_model.predict_proba(X_sc)[0][1])
    rf_pred = int(rf_proba >= OPT_THR_RF)
    capital_riesgo = saldo_mxn if svm_pred == 1 else 0.0

    if svm_pred == 1 and svm_proba >= 0.65:
        st.markdown(
            f"""
        <div class="verdict-risk">
            <h3 style="margin:0; color:#DC2626;">🚨 ALERTA CRÍTICA: RIESGO DE FUGA (Clase 1)</h3>
            <p style="margin:6px 0 0 0;">
                Probabilidad SVM v2 de <b>{svm_proba*100:.2f}%</b> (umbral {OPT_THR_SVM*100:.0f}%) · Distancia al hiperplano: <b>{svm_dist:+.4f}</b> ·
                Capital expuesto: <b>${capital_riesgo:,.0f} MXN</b>. Se recomienda contacto prioritario de retención.
            </p>
        </div>
        """,
            unsafe_allow_html=True,
        )
    elif svm_pred == 1 or abs(svm_dist) < 0.75:
        st.markdown(
            f"""
        <div class="verdict-margin">
            <h3 style="margin:0; color:#D97706;">⚠️ ZONA DE RIESGO MODERADO / MARGEN SVM</h3>
            <p style="margin:6px 0 0 0;">
                Probabilidad SVM v2 de <b>{svm_proba*100:.2f}%</b> · Distancia al hiperplano: <b>{svm_dist:+.4f}</b> ·
                Dictamen actual: <b>{"Riesgo de Fuga (1)" if svm_pred == 1 else "Estable bajo vigilancia (0)"}</b>.
            </p>
        </div>
        """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
        <div class="verdict-safe">
            <h3 style="margin:0; color:#16A34A;">✅ CLIENTE ESTABLE / FIDELIZADO (Clase 0)</h3>
            <p style="margin:6px 0 0 0;">
                Probabilidad SVM v2 de <b>{svm_proba*100:.2f}%</b> (debajo del umbral {OPT_THR_SVM*100:.0f}%) · Distancia al hiperplano: <b>{svm_dist:+.4f}</b> ·
                Saldo protegido: <b>${saldo_mxn:,.0f} MXN</b>.
            </p>
        </div>
        """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Dictamen SVM v2", "RIESGO (1)" if svm_pred == 1 else "ESTABLE (0)")
    m2.metric("Probabilidad SVM v2", f"{svm_proba*100:.2f}%")
    m3.metric("Distancia Hiperplano", f"{svm_dist:+.4f}")
    m4.metric("Capital en Riesgo (MXN)", f"${capital_riesgo:,.0f}")
    m5.metric(
        "2ª Opinión (Random Forest)",
        "RIESGO (1)" if rf_pred == 1 else "ESTABLE (0)",
        f"Prob: {rf_proba*100:.1f}%",
        delta_color="off",
    )

    g1, g2 = st.columns([1, 1.35])
    with g1:
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=svm_proba * 100,
                number={"suffix": "%", "font": {"size": 38, "color": "#0F172A"}},
                title={"text": f"Probabilidad Calibrada SVM v2 (Corte {OPT_THR_SVM*100:.0f}%)", "font": {"size": 14}},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#DC2626" if svm_pred == 1 else "#1D4ED8"},
                    "steps": [
                        {"range": [0, OPT_THR_SVM * 100], "color": "#DCFCE7"},
                        {"range": [OPT_THR_SVM * 100, 65], "color": "#FEF3C7"},
                        {"range": [65, 100], "color": "#FEE2E2"},
                    ],
                    "threshold": {"line": {"color": "#0F172A", "width": 3}, "thickness": 0.8, "value": OPT_THR_SVM * 100},
                },
            )
        )

        fig_gauge.update_layout(paper_bgcolor="#FFFFFF", height=360, margin=dict(l=38, r=38, t=55, b=15))
        st.plotly_chart(fig_gauge, use_container_width=True)

    with g2:
        z_labels = [FEATURE_LABELS_ES.get(col, col) for col in FEATURE_NAMES]
        z_vals = X_sc[0]
        fig_z = go.Figure(
            go.Bar(
                x=z_vals,
                y=z_labels,
                orientation="h",
                marker_color=["#1D4ED8" if v >= 0 else "#60A5FA" for v in z_vals],
                text=[f"{v:+.2f}σ" for v in z_vals],
                textposition="outside",
            )
        )
        fig_z.update_layout(
            title="Vector Estandarizado de 14 Características (Z-Scores)",
            paper_bgcolor="#FFFFFF", plot_bgcolor="#F8FAFC", height=360,
            margin=dict(l=15, r=40, t=45, b=20),
            xaxis=dict(title="Desviaciones respecto a la media (σ)", range=[-3.5, 3.8], zerolinecolor="#0F172A"),
        )
        st.plotly_chart(fig_z, use_container_width=True)

    df_pca, pca_model = load_pca_reference(imputer, encoder, scaler)
    client_pca = pca_model.transform(X_sc)[0]
    fig_pca = px.scatter(
        df_pca,
        x="PC1",
        y="PC2",
        color="Estado",
        color_discrete_map={"Estable (0)": "#3B82F6", "Abandona (1)": "#E11D48"},
        hover_data=["País", "Edad", "Saldo_MXN", "Activo"],
        opacity=0.68,
        title="Ubicación del Cliente Simulado frente a 600 Clientes Históricos (PCA 2D)",
    )
    fig_pca.add_trace(
        go.Scatter(
            x=[client_pca[0]],
            y=[client_pca[1]],
            mode="markers+text",
            marker=dict(size=20, color="#F59E0B", symbol="star", line=dict(width=2, color="#0F172A")),
            text=[f"  CLIENTE ({pais_es.upper()})"],
            textposition="middle right",
            textfont=dict(color="#0F172A", size=12, family="Arial Black"),
            name="Cliente Evaluado",
        )
    )
    fig_pca.update_layout(
        paper_bgcolor="#FFFFFF", plot_bgcolor="#F8FAFC", height=390,
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_pca, use_container_width=True)

# ==============================================================================
# PESTAÑA 4: SCORING POR LOTES (BATCH CSV)
# ==============================================================================
with tab4:
    st.markdown(
        """
    <div class="section-card">
        <div class="section-step">Operación Productiva · Inferencia Masiva</div>
        <div class="section-title">Scoring por Lotes (Carga de Archivo CSV de Clientes Nuevos)</div>
        <p class="section-desc">Descarga la plantilla, sube un archivo CSV con nuevos clientes y obtén en segundos las probabilidades de SVM RBF v2 y Random Forest v2 listas para exportar.</p>
    </div>
    """,
        unsafe_allow_html=True,
    )

    sample_template = pd.DataFrame([
        {"Nombre_Cliente": "Sofía Mendoza", "Pais": "México", "Genero": "Femenino", "Age": 31, "Tenure": 6, "CreditScore": 730, "HasCrCard": 1, "IsActiveMember": 1, "Saldo_MXN": 450000, "Salario_MXN": 980000, "NumOfProducts": 2},
        {"Nombre_Cliente": "Hans Weber", "Pais": "Alemania", "Genero": "Masculino", "Age": 55, "Tenure": 3, "CreditScore": 590, "HasCrCard": 1, "IsActiveMember": 0, "Saldo_MXN": 2650000, "Salario_MXN": 1450000, "NumOfProducts": 1},
        {"Nombre_Cliente": "Laura Castillo", "Pais": "España", "Genero": "Femenino", "Age": 49, "Tenure": 2, "CreditScore": 615, "HasCrCard": 1, "IsActiveMember": 0, "Saldo_MXN": 1950000, "Salario_MXN": 1100000, "NumOfProducts": 3},
        {"Nombre_Cliente": "Jean Moreau", "Pais": "Francia", "Genero": "Masculino", "Age": 42, "Tenure": 5, "CreditScore": 660, "HasCrCard": 1, "IsActiveMember": 1, "Saldo_MXN": 1600000, "Salario_MXN": 1250000, "NumOfProducts": 1},
        {"Nombre_Cliente": "Clara Richter", "Pais": "Alemania", "Genero": "Femenino", "Age": 58, "Tenure": 1, "CreditScore": 540, "HasCrCard": 0, "IsActiveMember": 0, "Saldo_MXN": 3100000, "Salario_MXN": 1750000, "NumOfProducts": 4},
    ])

    up1, up2 = st.columns([1.6, 1])
    uploaded = up1.file_uploader("Sube tu archivo CSV de clientes nuevos", type=["csv"])
    up2.markdown("<br>", unsafe_allow_html=True)
    up2.download_button(
        "⬇️ Descargar plantilla CSV de ejemplo",
        data=sample_template.to_csv(index=False).encode("utf-8-sig"),
        file_name="plantilla_clientes_nuevos.csv",
        mime="text/csv",
        use_container_width=True,
    )

    df_batch = pd.read_csv(uploaded) if uploaded is not None else sample_template.copy()
    if uploaded is None:
        st.caption("Mostrando evaluación sobre el lote de ejemplo (5 clientes nuevos). Sube tu propio CSV arriba para evaluar otra cartera.")

    required_batch = {"Pais", "Genero", "Age", "Tenure", "CreditScore", "Saldo_MXN", "Salario_MXN", "NumOfProducts"}
    missing = required_batch - set(df_batch.columns)

    if missing:
        st.error(f"Al CSV le faltan columnas obligatorias: {sorted(missing)}")
    else:
        pais_norm = df_batch["Pais"].astype(str).str.strip().str.lower().map(
            {"francia": "France", "france": "France", "alemania": "Germany", "germany": "Germany", "españa": "Spain", "espana": "Spain", "spain": "Spain", "méxico": "Spain", "mexico": "Spain"}
        ).fillna("Spain")
        gen_norm = df_batch["Genero"].astype(str).str.strip().str.lower().map(
            {"femenino": "Female", "female": "Female", "f": "Female", "masculino": "Male", "male": "Male", "m": "Male"}
        ).fillna("Female")

        batch_model_df = pd.DataFrame({
            "CreditScore": df_batch["CreditScore"].astype(float),
            "Geography": pais_norm,
            "Gender": gen_norm,
            "Age": df_batch["Age"].astype(float),
            "Tenure": df_batch["Tenure"].astype(float),
            "Balance": df_batch["Saldo_MXN"].astype(float) / TIPO_CAMBIO_MXN,
            "NumOfProducts": df_batch["NumOfProducts"].astype(float),
            "HasCrCard": df_batch["HasCrCard"].astype(float) if "HasCrCard" in df_batch.columns else 1.0,
            "IsActiveMember": df_batch["IsActiveMember"].astype(float) if "IsActiveMember" in df_batch.columns else 1.0,
            "EstimatedSalary": df_batch["Salario_MXN"].astype(float) / TIPO_CAMBIO_MXN,
        })

        X_batch_sc = transform_features_v2(batch_model_df, imputer, encoder, scaler)
        probs_svm = svm_model.predict_proba(X_batch_sc)[:, 1]
        preds_svm = (probs_svm >= OPT_THR_SVM).astype(int)
        probs_rf = rf_model.predict_proba(X_batch_sc)[:, 1]

        df_res = df_batch.copy()
        df_res["Dictamen_SVM_v2"] = np.where(preds_svm == 1, "Riesgo de Fuga", "Estable")
        df_res["Prob_SVM_v2_Pct"] = (probs_svm * 100).round(2)
        df_res["Prob_RF_v2_Pct"] = (probs_rf * 100).round(2)
        df_res["Capital_Riesgo_MXN"] = np.where(preds_svm == 1, df_res["Saldo_MXN"], 0.0).round(2)

        bk1, bk2, bk3 = st.columns(3)
        bk1.metric("Clientes en Lote", f"{len(df_res):,}")
        bk2.metric("Alertas de Fuga (SVM v2)", f"{int(preds_svm.sum()):,}")
        bk3.metric("Capital Expuesto del Lote", f"${df_res['Capital_Riesgo_MXN'].sum():,.0f} MXN")

        st.dataframe(
            df_res,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Saldo_MXN": st.column_config.NumberColumn("Saldo (MXN)", format="$%,.0f"),
                "Salario_MXN": st.column_config.NumberColumn("Salario (MXN)", format="$%,.0f"),
                "Capital_Riesgo_MXN": st.column_config.NumberColumn("Capital Riesgo (MXN)", format="$%,.0f"),
                "Prob_SVM_v2_Pct": st.column_config.ProgressColumn("Prob. SVM v2", format="%.2f%%", min_value=0, max_value=100),
                "Prob_RF_v2_Pct": st.column_config.ProgressColumn("Prob. RF v2", format="%.2f%%", min_value=0, max_value=100),
            },
        )
        st.download_button(
            "⬇️ Descargar resultados puntuados (.csv)",
            data=df_res.to_csv(index=False).encode("utf-8-sig"),
            file_name="resultados_churn_scoring_v2.csv",
            mime="text/csv",
        )