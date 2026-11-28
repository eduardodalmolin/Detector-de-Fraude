"""Métricas e gráficos."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(y_true, y_score, threshold: float = 0.5) -> dict:
    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    return {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "pr_auc": average_precision_score(y_true, y_score),
        "roc_auc": roc_auc_score(y_true, y_score),
    }


def compute_confusion_metrics(y_true, y_score, threshold: float = 0.5):
    from sklearn.metrics import confusion_matrix

    y_pred = (np.asarray(y_score) >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    return {
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


def find_best_threshold(y_true, y_score):
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)

    if len(thresholds) == 0:
        raise ValueError("Não foi possível calcular thresholds.")

    precision = precision[:-1]
    recall = recall[:-1]

    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-12)

    best_idx = np.argmax(f1_scores)

    return float(thresholds[best_idx]), float(f1_scores[best_idx])

def plot_confusion(y_true, y_score, title, path, threshold: float = 0.5):
    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=["Normal", "Fraude"], cmap="Blues", ax=ax, colorbar=False
    )
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)



def plot_pr_curves(y_true, scores: dict, path):
    fig, ax = plt.subplots(figsize=(8, 6))

    fraud_rate = np.mean(y_true)

    for name, s in scores.items():
        precision, recall, _ = precision_recall_curve(y_true, s)
        ap = average_precision_score(y_true, s)

        ax.plot(
            recall,
            precision,
            linewidth=2,
            label=f"{name} (AP = {ap:.4f})",
        )

    ax.axhline(
        y=fraud_rate,
        linestyle="--",
        linewidth=1.5,
        color="gray",
        label=f"Referência aleatória ({fraud_rate:.4f})",
    )

    ax.set_xlabel("Recall", fontsize=11)
    ax.set_ylabel("Precision", fontsize=11)
    ax.set_title(
        "Curva Precision-Recall — Conjunto de Teste",
        fontsize=13,
        fontweight="bold",
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.2)
    ax.legend(loc="best", fontsize=9)

    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
