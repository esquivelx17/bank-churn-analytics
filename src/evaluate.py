"""
Módulo de Evaluación Comparativa v2:
Genera el reporte textual y 3 gráficas HD en reports/:
- matriz_confusion.png (v1 Baseline vs. v2 Optimizado lado a lado)
- curva_roc.png (curvas ROC de los 4 modelos en un solo gráfico)
- comparativa_modelos.png (barras de Recall, Precision, F1 y ROC-AUC)
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve

ROOT_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT_DIR / "reports"
SUMMARY_PATH = REPORTS_DIR / "metrics_summary.json"


def generate_evaluation_artifacts() -> None:
    if not SUMMARY_PATH.exists():
        raise FileNotFoundError(
            f"No existe '{SUMMARY_PATH}'. Ejecuta primero: python src/train.py"
        )

    payload = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    meta = payload["metadata"]
    y_test = np.asarray(payload["y_test"])
    test_probas = payload["test_probas"]
    df_bench = pd.DataFrame(meta["benchmarks"])

    v1_row = df_bench[df_bench["model"] == "SVM RBF (v1 Baseline)"].iloc[0]
    v2_row = df_bench[df_bench["model"] == meta["primary_model"]].iloc[0]

    # 1. Reporte textual
    recall_gain = (v2_row["recall"] - v1_row["recall"]) * 100
    f1_gain = v2_row["f1"] - v1_row["f1"]
    auc_gain = v2_row["roc_auc"] - v1_row["roc_auc"]

    report_text = (
        "====================================================================\n"
        "BANK CHURN ANALYTICS v2.0 — REPORTE DE EVALUACIÓN COMPARATIVA\n"
        "====================================================================\n\n"
        f"Fecha de generación: {meta['updated_at']}\n"
        f"Modelo principal:    {meta['primary_model']} (umbral={meta['optimal_threshold']})\n\n"
        "TABLA COMPARATIVA (2,000 clientes de prueba estratificados):\n"
        + df_bench[["model", "threshold", "accuracy", "precision", "recall", "f1", "roc_auc"]].to_string(index=False)
        + "\n\nMEJORA SVM v1 (Baseline) -> SVM v2 (Optimizado):\n"
        f"  • Recall Fuga:  {v1_row['recall']*100:.2f}% -> {v2_row['recall']*100:.2f}% ({recall_gain:+.2f} pts)\n"
        f"  • F1-Score:     {v1_row['f1']:.4f} -> {v2_row['f1']:.4f} ({f1_gain:+.4f})\n"
        f"  • ROC-AUC:      {v1_row['roc_auc']:.4f} -> {v2_row['roc_auc']:.4f} ({auc_gain:+.4f})\n"
        f"  • Matriz v2:    VN={v2_row['vn']} | FP={v2_row['fp']} | FN={v2_row['fn']} | VP={v2_row['vp']}\n"
    )
    print(report_text)
    (REPORTS_DIR / "reporte_evaluacion.txt").write_text(report_text, encoding="utf-8")

    # 2. Matrices de confusión comparadas (v1 vs v2)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), facecolor="white")
    labels = ["Estable (0)", "Fuga (1)"]

    cm_v1 = np.array([[v1_row["vn"], v1_row["fp"]], [v1_row["fn"], v1_row["vp"]]])
    cm_v2 = np.array([[v2_row["vn"], v2_row["fp"]], [v2_row["fn"], v2_row["vp"]]])

    ConfusionMatrixDisplay(cm_v1, display_labels=labels).plot(
        ax=axes[0], cmap="Greys", values_format="d", colorbar=False
    )
    axes[0].set_title(
        f"SVM v1 Baseline (Umbral 0.50)\nRecall: {v1_row['recall']*100:.1f}% | F1: {v1_row['f1']:.3f}",
        fontsize=10.5,
        fontweight="bold",
    )
    axes[0].set_xlabel("Predicho")
    axes[0].set_ylabel("Real")

    ConfusionMatrixDisplay(cm_v2, display_labels=labels).plot(
        ax=axes[1], cmap="Blues", values_format="d", colorbar=False
    )
    axes[1].set_title(
        f"SVM v2 Optimizado (Umbral {v2_row['threshold']:.2f})\nRecall: {v2_row['recall']*100:.1f}% | F1: {v2_row['f1']:.3f}",
        fontsize=10.5,
        fontweight="bold",
        color="#0F4C81",
    )
    axes[1].set_xlabel("Predicho")
    axes[1].set_ylabel("Real")

    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "matriz_confusion.png", dpi=160)
    plt.close(fig)

    # 3. Curva ROC comparativa
    fig, ax = plt.subplots(figsize=(7.5, 5.2), facecolor="white")
    styles = {
        "SVM RBF (v1 Baseline)": ("#94A3B8", "--", 1.8),
        "Logistic Regression (v2)": ("#F59E0B", "-.", 1.9),
        "Random Forest (v2)": ("#10B981", "-", 2.2),
        "SVM RBF (v2 Optimizado)": ("#1D4ED8", "-", 2.6),
    }

    for _, row in df_bench.iterrows():
        name = row["model"]
        fpr, tpr, _ = roc_curve(y_test, test_probas[name], pos_label=1)
        color, ls, lw = styles.get(name, ("#334155", "-", 2.0))
        ax.plot(fpr, tpr, label=f"{name} (AUC = {row['roc_auc']:.4f})", color=color, linestyle=ls, linewidth=lw)

    ax.plot([0, 1], [0, 1], ":", color="#64748B", label="Azar (AUC = 0.50)")
    ax.set_title("Curvas ROC Comparativas — v1 vs. v2", fontsize=12, fontweight="bold")
    ax.set_xlabel("Tasa de Falsos Positivos (FPR)")
    ax.set_ylabel("Tasa de Verdaderos Positivos (Recall)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.8)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "curva_roc.png", dpi=160)
    plt.close(fig)

    # 4. Gráfica de barras comparativa
    fig, ax = plt.subplots(figsize=(9.5, 4.8), facecolor="white")
    metrics_cols = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    x = np.arange(len(metrics_cols))
    width = 0.19
    palette = ["#94A3B8", "#F59E0B", "#10B981", "#1D4ED8"]

    for idx, (_, row) in enumerate(df_bench.iterrows()):
        vals = [row[m] for m in metrics_cols]
        bars = ax.bar(x + (idx - 1.5) * width, vals, width, label=row["model"], color=palette[idx % len(palette)])
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Puntuación (0 - 1)")
    ax.set_title("Benchmark de Modelos: Evolución v1 -> v2", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "comparativa_modelos.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    print(f"[+] Reportes y gráficas HD actualizados en: '{REPORTS_DIR}'")


if __name__ == "__main__":
    generate_evaluation_artifacts()