"""Cálculo de métricas e geração de gráficos."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

from cardioia_vision.config import CLASS_NAMES, PATHS


def collect_predictions(
    model: tf.keras.Model, dataset: tf.data.Dataset
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Retorna (probs, preds, labels) ao longo do dataset inteiro."""
    probs_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    for batch_images, batch_labels in dataset:
        probs_list.append(model.predict(batch_images, verbose=0).ravel())
        labels_list.append(batch_labels.numpy())
    probs = np.concatenate(probs_list)
    labels = np.concatenate(labels_list)
    preds = (probs >= 0.5).astype(np.int32)
    return probs, preds, labels


def summarize(labels: np.ndarray, preds: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary", pos_label=1
    )
    accuracy = float((preds == labels).mean())
    auc = float(roc_auc_score(labels, probs))
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": auc,
    }


def print_report(labels: np.ndarray, preds: np.ndarray) -> None:
    print(classification_report(labels, preds, target_names=list(CLASS_NAMES), digits=4))


def plot_confusion(
    labels: np.ndarray, preds: np.ndarray, title: str, save_as: str | None = None
) -> None:
    matrix = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(4, 3.5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=ax,
    )
    ax.set_xlabel("Predito")
    ax.set_ylabel("Real")
    ax.set_title(title)
    fig.tight_layout()
    if save_as:
        path = PATHS.figures / save_as
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
    plt.show()


def plot_roc(
    labels: np.ndarray, probs: np.ndarray, title: str, save_as: str | None = None
) -> None:
    fpr, tpr, _ = roc_curve(labels, probs)
    auc = roc_auc_score(labels, probs)
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("Falso positivo")
    ax.set_ylabel("Verdadeiro positivo")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    if save_as:
        path = PATHS.figures / save_as
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
    plt.show()


def plot_history(history: tf.keras.callbacks.History, title: str, save_as: str | None = None) -> None:
    h = history.history
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    axes[0].plot(h["loss"], label="treino")
    axes[0].plot(h["val_loss"], label="val")
    axes[0].set_title(f"{title} — perda")
    axes[0].legend()
    axes[1].plot(h["accuracy"], label="treino")
    axes[1].plot(h["val_accuracy"], label="val")
    axes[1].set_title(f"{title} — acurácia")
    axes[1].legend()
    fig.tight_layout()
    if save_as:
        path = PATHS.figures / save_as
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
    plt.show()
