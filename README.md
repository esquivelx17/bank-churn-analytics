# 🏦 Bank Churn Analytics — Plataforma Predictiva de Retención Bancaria (v2.0)

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML%20Pipeline-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![SQLite](https://img.shields.io/badge/SQLite-Analytics%20DB-003B57?logo=sqlite&logoColor=white)](https://www.sqlite.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live%20App-FF4B4B?logo=streamlit&logoColor=white)](https://bank-churn-analytics-emilio.streamlit.app)
[![Power BI](https://img.shields.io/badge/Power%20BI-7--Page%20Dashboard-F2C811?logo=powerbi&logoColor=black)](#dashboard-ejecutivo-en-power-bi)
[![Pytest](https://img.shields.io/badge/Tests-Pytest%20Passing-16A34A?logo=pytest&logoColor=white)](tests/test_pipeline.py)

Sistema **end-to-end de Ingeniería de Datos, Machine Learning y Business Intelligence** para predecir la fuga de clientes bancarios (*Customer Churn*) sobre **10,000 cuentas reales** (homologadas a MXN), cuantificar el capital expuesto y operar scoring en tiempo real tanto en web (**Streamlit**) como en **Power BI**.

🔗 **App Web Interactiva en Vivo:** [Abrir Bank Churn Analytics en Streamlit](https://bank-churn-analytics-emilio.streamlit.app)

---

## 🎯 Problema de Negocio y Evolución v1 → v2

En banca minorista, retener a un cliente con saldo alto cuesta una fracción de adquirir uno nuevo. La primera iteración del modelo (**v1 Baseline**) lograba `85.40%` de exactitud global, pero sufría el efecto típico del desbalance de clases (`80/20`): solo detectaba el **`40.05%`** de las fugas reales (*Recall*).

En esta **versión 2.0** se rediseñó el pipeline completo para resolver esa brecha:
* **Cero *Data Leakage*:** partición estratificada `80/20` *antes* de ajustar imputador (`SimpleImputer`), codificador (`OneHotEncoder`) y escalador (`StandardScaler`).
* **Feature Engineering (14 características):** incorporación de `IsActiveMember`, `HasCrCard` y 3 variables financieras derivadas (`Balance_Salary_Ratio`, `Products_Per_Tenure`, `Is_Zero_Balance`).
* **Balanceo y Calibración de Umbral:** `class_weight='balanced'` + búsqueda de umbral óptimo mediante validación cruzada (*CV 3-fold*) exclusivamente sobre entrenamiento.
* **Capa de Datos Analítica:** persistencia en **SQLite** (`bank_churn.db`) con **5 vistas SQL** reproducibles (`sql/analytics_views.sql`) y pruebas automatizadas con `pytest`.

---

## 📊 Benchmark de Modelos (Conjunto de Prueba · 2,000 Clientes)

| Modelo | Umbral | Accuracy | Precision (Fuga) | Recall (Fuga) | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| SVM RBF (v1 Baseline) | 0.50 | 85.40% | 77.25% | 40.05% | 0.5275 | 0.8114 |
| Logistic Regression (v2) | 0.56 | 75.50% | 42.86% | 61.18% | 0.5040 | 0.7763 |
| **Random Forest (v2)** | **0.51** | **83.50%** | **58.35%** | **66.09%** | **0.6198** | **0.8650** |
| **SVM RBF (v2 Optimizado)** | **0.36** | **83.10%** | **57.68%** | **63.64%** | **0.6051** | **0.8494** |

> **Impacto clave:** El modelo SVM v2 incrementó el **Recall en +23.59 puntos porcentuales** (pasando de `163` a `259` fugas detectadas), elevó el **F1-Score en +0.0776** y subió el **ROC-AUC a `0.8494`**. Al contrastar algoritmos, **Random Forest v2** alcanzó el mayor ROC-AUC global (`0.8650`), por lo que ambos modelos operan en conjunto como **primera y segunda opinión** en el simulador en vivo.

<p align="center">
  <img src="reports/comparativa_modelos.png" alt="Benchmark v1 vs v2" width="48%"/>
  <img src="reports/curva_roc.png" alt="Curvas ROC Comparativas" width="48%"/>
</p>

---

## 💡 Hallazgos Principales de Cartera (SQLite + Power BI)

* **Exposición total:** `2,280` clientes en riesgo (`22.8%` de la cartera), equivalentes a **`$4.11 mil millones MXN`** en saldos asociados al riesgo.
* **Concentración geográfica:** **Alemania** presenta una tasa de alerta del **`45.20%`** (`$2,728M MXN` en riesgo), casi el triple que Francia (`15.02%`) y España (`15.87%`).
* **Vulnerabilidad por producto y actividad:** Los clientes con **1 solo producto** concentran la mayor parte del capital expuesto y los **miembros inactivos (`IsActiveMember = 0`)** duplican la incidencia de alertas frente a clientes activos.

---

## 🖥️ Aplicación Web en Navegador (Streamlit)

La app pública cuenta con 4 módulos interactivos alimentados directo desde `bank_churn.db` y los artefactos `.joblib`:
1. **Panorama de Cartera (SQL):** KPIs dinámicos, filtros cruzados, gráficas Plotly, Top 15 clientes prioritarios y visor de vistas SQL.
2. **Benchmark de Modelos (v1 vs. v2):** Curvas ROC comparadas y simulador interactivo de **umbral de decisión vs. Matriz de Confusión**.
3. **Simulador Individual en Vivo:** Inferencia instantánea con **SVM RBF v2 + 2ª Opinión Random Forest v2**, gráfica de 14 *Z-Scores* y proyección **PCA 2D**.
4. **Scoring por Lotes (Batch CSV):** Descarga de plantilla, carga de nuevos clientes en masa y exportación de resultados puntuados.

![App Web Streamlit](docs/screenshots/streamlit_app.png)

---

## 📈 Dashboard Ejecutivo en Power BI

El archivo [`Dashboard_Churn_SVM.pbix`](Dashboard_Churn_SVM.pbix) integra **7 páginas ejecutivas** (Portada, Análisis de Clientes, Análisis Geográfico, Análisis de Productos, Diagnóstico SVM v1 vs. v2, **Predicción en Vivo con Python integrado** y Conclusiones).

<p align="center">
  <img src="docs/screenshots/pbi_portada.png" alt="Portada Power BI" width="48%"/>
  <img src="docs/screenshots/pbi_clientes.png" alt="Análisis Geográfico Power BI" width="48%"/>
</p>
<p align="center">
  <img src="docs/screenshots/pbi_simulador.png" alt="Simulador en Vivo Power BI" width="80%"/>
</p>

---

## 🏗️ Arquitectura y Estructura del Repositorio

```text
├── app/
│   └── dashboard.py               # App web multipágina (Streamlit + Plotly + SQLite)
├── assets/                        # 7 plantillas ejecutivas HD generadas dinámicamente
├── data/
│   ├── raw/Churn_Modelling.csv    # Dataset original (10,000 clientes)
│   └── processed/
│       ├── bank_churn.db          # Base analítica SQLite (tablas + 5 vistas SQL)
│       ├── churn_powerbi_dashboard.csv
│       └── nuevos_clientes_evaluados.csv
├── docs/screenshots/              # Galería visual de Power BI y Streamlit
├── models/                        # Artefactos serializados (.joblib) y model_metadata.json
├── reports/                       # Gráficas HD, métricas JSON y reporte de evaluación
├── sql/
│   └── analytics_views.sql        # Definición reproducible de las 5 vistas SQL
├── src/
│   ├── preprocessing.py           # ETL sin data leakage + Feature Engineering v2
│   ├── database.py                # Persistencia y consultas sobre SQLite
│   ├── train.py                   # Benchmark 4 modelos, CV threshold tuning y exportación
│   ├── evaluate.py                # Generador de gráficas y reporte comparativo
│   ├── predict_new.py             # Inferencia CLI y sincronización CSV + SQLite
│   ├── generate_pbi_backgrounds.py# Generador dinámico de fondos HD para Power BI
│   └── pbi_python_visual.py       # Script de inferencia en vivo embebido en Power BI
├── tests/
│   └── test_pipeline.py           # Suite de pruebas unitarias (pytest)
├── Dashboard_Churn_SVM.pbix       # Tablero ejecutivo de 7 páginas en Power BI Desktop
└── requirements.txt
```

---

## 🚀 Ejecución Local

```bash
# 1. Instalar dependencias
pip install -r requirements.txt

# 2. Ejecutar el pipeline completo (ETL + Benchmark v1/v2 + SQLite + Exportación Power BI)
python src/train.py
python src/evaluate.py
python src/predict_new.py

# 3. Correr pruebas unitarias
pytest -v

# 4. Iniciar la aplicación web local
streamlit run app/dashboard.py
```

---

## 👤 Autor

**José Emilio Esquivel Narváez**  
Ingeniería en TICs · Enfoque en Ingeniería de Datos, Machine Learning y Business Intelligence  
[LinkedIn](https://www.linkedin.com/in/esquivelx17/) · [GitHub](https://github.com/esquivelx17)