"""
Generador dinámico de 7 plantillas ejecutivas (16:9 HD) para Power BI — v2.0.
Lee automáticamente models/model_metadata.json y data/processed/churn_powerbi_dashboard.csv
para mantener todas las cifras sincronizadas con el pipeline de ML y SQLite.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans", "Arial"]

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT_DIR / "assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)
META_PATH = ROOT_DIR / "models" / "model_metadata.json"
BI_CSV_PATH = ROOT_DIR / "data" / "processed" / "churn_powerbi_dashboard.csv"

BG_LIGHT = "#E4EBF0"
NAVY = "#1E293B"
NAVY_DARK = "#0F172A"
BLUE = "#1D4ED8"
BLUE_SOFT = "#4180AB"
CYAN = "#38BDF8"
WHITE = "#FFFFFF"
BORDER = "#CBD5E1"
TEXT_DARK = "#0F172A"
TEXT_MUTED = "#475569"
RED = "#DC2626"
AMBER = "#D97706"
GREEN = "#16A34A"


def load_v2_stats() -> dict:
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    df_bi = pd.read_csv(BI_CSV_PATH)
    df_bench = pd.DataFrame(meta["benchmarks"])

    v1 = df_bench[df_bench["model"] == "SVM RBF (v1 Baseline)"].iloc[0]
    v2 = df_bench[df_bench["model"] == meta["primary_model"]].iloc[0]
    rf = df_bench[df_bench["model"] == "Random Forest (v2)"].iloc[0]

    total_cli = len(df_bi)
    en_riesgo = int(df_bi["Prediccion_SVM"].sum())
    cap_total = float(df_bi["Capital_En_Riesgo_MXN"].sum())
    prob_media = float(df_bi["Probabilidad_Fuga_Pct"].mean())

    cap_mono = float(df_bi.loc[df_bi["NumOfProducts"] == 1, "Capital_En_Riesgo_MXN"].sum())
    pct_mono = (cap_mono / cap_total * 100.0) if cap_total > 0 else 0.0

    inact_riesgo = int(df_bi.loc[df_bi["IsActiveMember"] == 0, "Prediccion_SVM"].sum())
    pct_inact_riesgo = (inact_riesgo / en_riesgo * 100.0) if en_riesgo > 0 else 0.0

    return {
        "meta": meta,
        "df_bench": df_bench,
        "v1": v1,
        "v2": v2,
        "rf": rf,
        "total_cli": total_cli,
        "en_riesgo": en_riesgo,
        "cap_total_b": cap_total / 1e9,
        "cap_mono_b": cap_mono / 1e9,
        "pct_mono": pct_mono,
        "prob_media": prob_media,
        "pct_inact_riesgo": pct_inact_riesgo,
    }


def new_canvas(bg_color=BG_LIGHT):
    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor=bg_color)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 1, 1, facecolor=bg_color, edgecolor="none", zorder=0))
    return fig, ax


def add_card(ax, x, y, w, h, facecolor=WHITE, edgecolor=BORDER, radius=0.015, lw=1.2, zorder=2):
    ax.add_patch(
        FancyBboxPatch(
            (x + 0.003, y - 0.005),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={radius}",
            facecolor="#94A3B8",
            edgecolor="none",
            alpha=0.22,
            zorder=zorder - 0.5,
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={radius}",
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=lw,
            zorder=zorder,
        )
    )


def add_sidebar_and_header(ax, title, subtitle):
    ax.add_patch(Rectangle((0, 0), 0.16, 1, facecolor=NAVY, edgecolor="none", zorder=2))
    ax.add_patch(Rectangle((0.158, 0), 0.003, 1, facecolor=BLUE, edgecolor="none", zorder=3))

    ax.text(0.08, 0.945, "CHURN ANALYTICS", color=CYAN, fontsize=11.5, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(0.08, 0.910, "PORTFOLIO ENGINE v2.0", color="#CBD5E1", fontsize=7.6, ha="center", va="center", zorder=4)
    ax.plot([0.02, 0.14], [0.880, 0.880], color="#334155", lw=1.2, zorder=4)
    ax.text(0.08, 0.855, "MENÚ PRINCIPAL", color="#94A3B8", fontsize=7.8, fontweight="bold", ha="center", va="center", zorder=4)

    ax.plot([0.02, 0.14], [0.088, 0.088], color="#334155", lw=1.0, zorder=4)
    ax.text(0.08, 0.058, "Emilio Esquivel", color="#CBD5E1", fontsize=8.0, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(0.08, 0.033, "Data & ML Portfolio", color="#94A3B8", fontsize=7.2, ha="center", va="center", zorder=4)

    add_card(ax, 0.175, 0.895, 0.81, 0.085, facecolor=WHITE, edgecolor=BORDER, radius=0.012, zorder=2)
    ax.add_patch(Rectangle((0.175, 0.895), 0.006, 0.085, facecolor=BLUE, edgecolor="none", zorder=3))
    ax.text(0.195, 0.952, title, color=TEXT_DARK, fontsize=16.2, fontweight="bold", ha="left", va="center", zorder=4)
    ax.text(0.195, 0.916, subtitle, color=TEXT_MUTED, fontsize=9.4, ha="left", va="center", zorder=4)


def add_filter_bar(ax, label="FILTROS\nDINÁMICOS"):
    add_card(ax, 0.175, 0.795, 0.81, 0.082, facecolor="#F8FAFC", edgecolor=BORDER, radius=0.012, zorder=2)
    ax.text(0.19, 0.836, label, color=BLUE, fontsize=8.3, fontweight="bold", ha="left", va="center", zorder=3)


def build_portada(stats: dict):
    fig, ax = new_canvas("#F8FAFC")

    ax.add_patch(Rectangle((0.49, 0), 0.51, 1, facecolor=NAVY_DARK, edgecolor="none", zorder=1))
    ax.add_patch(Rectangle((0.49, 0), 0.005, 1, facecolor=CYAN, edgecolor="none", zorder=3))

    for gx in np.linspace(0.52, 0.98, 12):
        ax.plot([gx, gx], [0.05, 0.95], color="#1E293B", lw=0.8, zorder=2)
    for gy in np.linspace(0.08, 0.92, 10):
        ax.plot([0.51, 0.98], [gy, gy], color="#1E293B", lw=0.8, zorder=2)

    rng = np.random.default_rng(42)
    t = np.linspace(0.54, 0.96, 200)
    y_center = 0.56 + 0.14 * np.sin((t - 0.54) * 9.5)
    ax.fill_between(t, y_center - 0.08, y_center + 0.08, color=CYAN, alpha=0.10, zorder=3)
    ax.plot(t, y_center, color=CYAN, lw=2.8, zorder=4)
    ax.plot(t, y_center + 0.08, color=CYAN, lw=1.3, ls="--", alpha=0.7, zorder=4)
    ax.plot(t, y_center - 0.08, color=CYAN, lw=1.3, ls="--", alpha=0.7, zorder=4)

    x_safe = rng.uniform(0.54, 0.94, 48)
    y_safe = 0.56 + 0.14 * np.sin((x_safe - 0.54) * 9.5) - rng.uniform(0.11, 0.27, 48)
    x_risk = rng.uniform(0.54, 0.94, 34)
    y_risk = 0.56 + 0.14 * np.sin((x_risk - 0.54) * 9.5) + rng.uniform(0.11, 0.26, 34)
    ax.scatter(x_safe, y_safe, s=55, color=BLUE_SOFT, edgecolors=CYAN, linewidths=0.8, alpha=0.9, zorder=5)
    ax.scatter(x_risk, y_risk, s=55, color=RED, edgecolors="#FCA5A5", linewidths=0.8, alpha=0.9, zorder=5)

    ax.text(0.745, 0.91, "HIPERPLANO NO LINEAL · SVM RBF v2.0", color=CYAN, fontsize=11, fontweight="bold", ha="center", zorder=6)
    ax.text(0.745, 0.875, "Separación calibrada con 14 features y balanceo de clases", color="#94A3B8", fontsize=9.4, ha="center", zorder=6)

    v2 = stats["v2"]
    kpi_cards = [
        (f"{stats['total_cli']:,}", "Clientes Analizados"),
        (f"{v2['recall']*100:.2f}%", "Recall Fuga (v2)"),
        (f"{v2['roc_auc']:.4f}", "ROC-AUC (SVM v2)"),
    ]
    for i, (val, lbl) in enumerate(kpi_cards):
        bx = 0.525 + i * 0.152
        add_card(ax, bx, 0.09, 0.138, 0.135, facecolor="#1E293B", edgecolor="#334155", radius=0.014, lw=1.2, zorder=5)
        ax.text(bx + 0.069, 0.175, val, color=CYAN, fontsize=16, fontweight="bold", ha="center", va="center", zorder=6)
        ax.text(bx + 0.069, 0.125, lbl, color="#E2E8F0", fontsize=8.5, ha="center", va="center", zorder=6)

    add_card(ax, 0.05, 0.855, 0.36, 0.048, facecolor="#DBEAFE", edgecolor="#93C5FD", radius=0.015, lw=1.0, zorder=3)
    ax.text(0.23, 0.879, "DATA ENGINEERING & ML PORTFOLIO  •  v2.0", color=BLUE, fontsize=8.5, fontweight="bold", ha="center", va="center", zorder=4)

    ax.text(
        0.05, 0.768,
        "Bank Churn Analytics:\nRetención y Scoring SVM",
        color=NAVY_DARK, fontsize=25, fontweight="bold", ha="left", va="center", linespacing=1.18, zorder=4
    )
    ax.text(
        0.05,
        0.642,
        "Plataforma analítica y predictiva sobre 10,000 clientes bancarios\n"
        "para cuantificar capital expuesto (MXN), comparar modelos v1 vs. v2\n"
        "y evaluar clientes nuevos en tiempo real.",
        color=TEXT_MUTED, fontsize=10.8, ha="left", va="center", linespacing=1.45, zorder=4,
    )

    add_card(ax, 0.05, 0.255, 0.40, 0.30, facecolor=WHITE, edgecolor=BORDER, radius=0.014, zorder=3)
    ax.text(0.07, 0.525, "AUTOR: José Emilio Esquivel Narváez  |  Data & BI", color=BLUE, fontsize=9.2, fontweight="bold", ha="left", va="center", zorder=4)
    ax.plot([0.07, 0.43], [0.50, 0.50], color=BORDER, lw=1.0, zorder=4)
    ax.text(0.07, 0.472, "ARQUITECTURA Y EVOLUCIÓN v2.0:", color=TEXT_DARK, fontsize=9, fontweight="bold", ha="left", va="center", zorder=4)

    v1 = stats["v1"]
    rf = stats["rf"]
    highlights = [
        "• Pipeline ETL sin data leakage + SQLite (5 vistas SQL)",
        "• Feature Engineering (14 variables) + IsActiveMember",
        f"• Recall SVM: {v1['recall']*100:.1f}% → {v2['recall']*100:.1f}% (+{(v2['recall']-v1['recall'])*100:.1f} pts)",
        f"• Contraste: SVM v2 ({v2['roc_auc']:.4f}) vs. RF v2 ({rf['roc_auc']:.4f})",
        "• Simulador Python en vivo en Power BI + App Web Streamlit",
    ]
    ax.text(0.072, 0.365, "\n".join(highlights), color=TEXT_MUTED, fontsize=9.1, ha="left", va="center", linespacing=1.55, zorder=4)

    ax.text(0.05, 0.06, "Stack: Python · SQLite · Scikit-Learn · Plotly · Streamlit · Power BI", color="#64748B", fontsize=8.8, ha="left", va="center", zorder=4)

    fig.savefig(OUT_DIR / "bg_portada.png", dpi=120)
    plt.close(fig)


def build_clientes():
    fig, ax = new_canvas(BG_LIGHT)
    add_sidebar_and_header(
        ax,
        "Análisis de Clientes y Perfiles de Riesgo de Fuga (v2.0)",
        "Indicadores clave (KPIs), segmentación demográfica y Top clientes expuestos en MXN",
    )
    add_filter_bar(ax)
    fig.savefig(OUT_DIR / "bg_clientes.png", dpi=120)
    fig.savefig(OUT_DIR / "bg_dashboard.png", dpi=120)
    plt.close(fig)


def build_geografico():
    fig, ax = new_canvas(BG_LIGHT)
    add_sidebar_and_header(
        ax,
        "Análisis Geográfico y Comportamiento Regional",
        "Comparativa de abandono real vs. predicción SVM v2 y capital en riesgo por mercado (Francia, Alemania, España)",
    )
    add_filter_bar(ax, label="FILTROS\nREGIONALES")
    fig.savefig(OUT_DIR / "bg_geografico.png", dpi=120)
    plt.close(fig)


def build_productos(stats: dict):
    fig, ax = new_canvas(BG_LIGHT)
    add_sidebar_and_header(
        ax,
        "Análisis de Productos Bancarios y Perfil Financiero",
        f"Impacto de la tenencia de productos ({stats['pct_mono']:.1f}% del capital en riesgo en monoproducto), buró y antigüedad",
    )
    add_filter_bar(ax, label="FILTROS\nFINANCIEROS")
    fig.savefig(OUT_DIR / "bg_productos.png", dpi=120)
    plt.close(fig)


def build_diagnostico(stats: dict):
    fig, ax = new_canvas(BG_LIGHT)
    add_sidebar_and_header(
        ax,
        "Diagnóstico Estadístico y Benchmark de Modelos (v1 vs. v2)",
        "Evaluación estratificada sobre 2,000 clientes de prueba (umbral calibrado por CV 3-fold en entrenamiento)",
    )

    add_card(ax, 0.175, 0.675, 0.81, 0.205, facecolor=WHITE, edgecolor=BORDER, radius=0.014, zorder=2)
    ax.text(
        0.195, 0.858,
        "BENCHMARK DE MODELOS (CONJUNTO DE PRUEBA · 2,000 CLIENTES)",
        color=BLUE, fontsize=10.2, fontweight="bold", ha="left", va="center", zorder=3
    )

    cols_x = [0.195, 0.415, 0.495, 0.585, 0.675, 0.765, 0.855]
    headers = ["Modelo Evaluado", "Umbral", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    ax.add_patch(Rectangle((0.190, 0.815), 0.78, 0.028, facecolor="#F1F5F9", edgecolor="none", zorder=3))
    for cx, h in zip(cols_x, headers):
        ax.text(cx, 0.829, h, color=TEXT_DARK, fontsize=8.6, fontweight="bold", ha="left", va="center", zorder=4)

    df_bench = stats["df_bench"]
    for idx, (_, row) in enumerate(df_bench.iterrows()):
        ry = 0.793 - idx * 0.030
        is_primary = row["model"] == stats["meta"]["primary_model"]
        is_best_auc = row["model"] == "Random Forest (v2)"
        if is_primary:
            ax.add_patch(Rectangle((0.190, ry - 0.013), 0.78, 0.026, facecolor="#DBEAFE", edgecolor="none", zorder=3))
        elif is_best_auc:
            ax.add_patch(Rectangle((0.190, ry - 0.013), 0.78, 0.026, facecolor="#ECFDF5", edgecolor="none", zorder=3))

        weight = "bold" if (is_primary or is_best_auc) else "normal"
        row_color = NAVY_DARK if (is_primary or is_best_auc) else TEXT_MUTED
        vals = [
            row["model"],
            f"{row['threshold']:.2f}",
            f"{row['accuracy']*100:.2f}%",
            f"{row['precision']*100:.2f}%",
            f"{row['recall']*100:.2f}%",
            f"{row['f1']:.4f}",
            f"{row['roc_auc']:.4f}",
        ]
        for cx, val in zip(cols_x, vals):
            c = BLUE if (is_primary and cx == cols_x[0]) else (GREEN if (is_best_auc and cx == cols_x[0]) else row_color)
            ax.text(cx, ry, val, color=c, fontsize=8.7, fontweight=weight, ha="left", va="center", zorder=4)

    fig.savefig(OUT_DIR / "bg_diagnostico.png", dpi=120)
    plt.close(fig)


def build_nuevos(stats: dict):
    thr = stats["meta"]["optimal_threshold"]
    fig, ax = new_canvas(BG_LIGHT)
    add_sidebar_and_header(
        ax,
        "Predicción en Vivo: Clientes Nuevos (Inferencia v2.0)",
        f"Scoring directo con artefactos .joblib (umbral óptimo {thr:.2f}) + contraste con Random Forest v2",
    )

    add_card(ax, 0.175, 0.035, 0.445, 0.840, facecolor="#F8FAFC", edgecolor=BORDER, radius=0.014, zorder=2)
    ax.add_patch(Rectangle((0.175, 0.863), 0.445, 0.012, facecolor=BLUE, edgecolor="none", zorder=3))
    ax.text(0.192, 0.835, "OPCIÓN A · SIMULADOR SVM v2 EN VIVO (PYTHON EN POWER BI)", color=BLUE, fontsize=9.2, fontweight="bold", ha="left", va="center", zorder=4)

    add_card(ax, 0.635, 0.035, 0.350, 0.840, facecolor="#F8FAFC", edgecolor=BORDER, radius=0.014, zorder=2)
    ax.add_patch(Rectangle((0.635, 0.863), 0.350, 0.012, facecolor=NAVY, edgecolor="none", zorder=3))
    ax.text(0.652, 0.835, "OPCIÓN B · REGISTRO DE NUEVOS CASOS (SQLITE / CSV)", color=NAVY, fontsize=9.2, fontweight="bold", ha="left", va="center", zorder=4)

    fig.savefig(OUT_DIR / "bg_nuevos.png", dpi=120)
    plt.close(fig)


def build_conclusiones(stats: dict):
    v1 = stats["v1"]
    v2 = stats["v2"]
    rf = stats["rf"]
    recall_gain = (v2["recall"] - v1["recall"]) * 100.0

    fig, ax = new_canvas(BG_LIGHT)
    add_sidebar_and_header(
        ax,
        "Conclusiones Ejecutivas y Estrategia de Retención (v2.0)",
        "Impacto financiero, hallazgos clave y salto predictivo derivado de la arquitectura v2",
    )

    cards = [
        (
            0.175,
            RED,
            "01  •  EXPOSICIÓN FINANCIERA",
            "Capital Concentrado en Riesgo",
            f"${stats['cap_total_b']:.2f} mil M MXN",
            f"El modelo SVM v2 detectó {stats['en_riesgo']:,} clientes\n"
            f"en riesgo sobre {stats['total_cli']:,} cuentas activas,\n"
            f"captando {v2['recall']*100:.1f}% de las fugas reales.\n\n"
            f"La probabilidad media global es de\n"
            f"{stats['prob_media']:.2f}%, lo que permite priorizar\n"
            "campañas con retorno medible.",
        ),
        (
            0.452,
            AMBER,
            "02  •  PERFIL DE ALTA VULNERABILIDAD",
            "Monoproducto, Inactividad y Región",
            f"{stats['pct_mono']:.1f}% del Riesgo",
            f"${stats['cap_mono_b']:.2f} mil M MXN del capital expuesto\n"
            "corresponde a clientes con un solo\n"
            "producto bancario contratado.\n\n"
            f"Además, el {stats['pct_inact_riesgo']:.1f}% de las alertas se\n"
            "concentra en miembros inactivos,\n"
            "edad 46-60 años y mercado Alemania.",
        ),
        (
            0.729,
            BLUE,
            "03  •  EVOLUCIÓN DEL MODELO",
            "Salto de v1 a v2 Optimizado",
            f"+{recall_gain:.1f} pts Recall",
            f"Agregar IsActiveMember, 3 ratios\n"
            f"financieros, balanceo y umbral ({v2['threshold']:.2f})\n"
            f"elevó el Recall de {v1['recall']*100:.1f}% a {v2['recall']*100:.1f}%.\n\n"
            f"ROC-AUC subió a {v2['roc_auc']:.4f} (SVM v2)\n"
            f"y {rf['roc_auc']:.4f} (Random Forest v2),\n"
            "operando en vivo en Power BI y Web.",
        ),
    ]

    for cx, accent, tag, title, big_num, body in cards:
        add_card(ax, cx, 0.34, 0.256, 0.53, facecolor=WHITE, edgecolor=BORDER, radius=0.015, zorder=2)
        ax.add_patch(Rectangle((cx, 0.858), 0.256, 0.012, facecolor=accent, edgecolor="none", zorder=3))
        ax.text(cx + 0.018, 0.822, tag, color=accent, fontsize=8.5, fontweight="bold", ha="left", va="center", zorder=4)
        ax.text(cx + 0.018, 0.778, title, color=TEXT_DARK, fontsize=12.6, fontweight="bold", ha="left", va="center", zorder=4)
        ax.text(cx + 0.018, 0.705, big_num, color=accent, fontsize=19.5, fontweight="bold", ha="left", va="center", zorder=4)
        ax.plot([cx + 0.018, cx + 0.238], [0.655, 0.655], color=BORDER, lw=1.0, zorder=4)
        ax.text(cx + 0.018, 0.502, body, color=TEXT_MUTED, fontsize=9.6, ha="left", va="center", linespacing=1.46, zorder=4)

    add_card(ax, 0.175, 0.045, 0.81, 0.265, facecolor=NAVY, edgecolor=NAVY, radius=0.015, zorder=2)
    ax.add_patch(Rectangle((0.175, 0.045), 0.008, 0.265, facecolor=GREEN, edgecolor="none", zorder=3))
    ax.text(0.20, 0.27, "PLAN DE ACCIÓN RECOMENDADO PARA RETENCIÓN", color=CYAN, fontsize=11.5, fontweight="bold", ha="left", va="center", zorder=4)

    acciones = [
        "1. Venta Cruzada (Cross-Selling): Ofrecer un segundo producto (tarjeta sin anualidad o pagaré) a clientes monoproducto de saldo alto para llevarlos al punto óptimo de retención.",
        "2. Reactivación de Miembros Inactivos y Foco Regional: Priorizar contacto ejecutivo en cuentas inactivas (IsActiveMember = 0), segmento 46-60 años y Alemania con riesgo > 65%.",
        "3. Operación Continua de Scoring: Integrar la inferencia v2 (Power BI en vivo + App Web Streamlit con scoring por lotes CSV y vistas SQLite) en la revisión mensual de cartera.",
    ]
    ax.text(0.20, 0.15, "\n\n".join(acciones), color="#E2E8F0", fontsize=9.6, ha="left", va="center", linespacing=1.34, zorder=4)

    fig.savefig(OUT_DIR / "bg_conclusiones.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    stats = load_v2_stats()
    build_portada(stats)
    build_clientes()
    build_geografico()
    build_productos(stats)
    build_diagnostico(stats)
    build_nuevos(stats)
    build_conclusiones(stats)
    print("[+] 7 plantillas HD v2.0 generadas dinámicamente en 'assets/'")