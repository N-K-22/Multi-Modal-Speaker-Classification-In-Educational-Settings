"""Metrics used by every script (HF Trainer, custom multimodal trainer, ablation study).

Convention: label 0 = TEACHER, label 1 = STUDENT. For binary-only metrics (AUROC, AUPRC,
TN/FP/FN/TP) STUDENT (1) is the positive class (sklearn convention)."""
import os
import sys
import warnings

import matplotlib
if os.environ.get("DISPLAY") is None and sys.platform.startswith("linux"):
    matplotlib.use("Agg")  # headless servers
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             classification_report, cohen_kappa_score, confusion_matrix,
                             ConfusionMatrixDisplay, log_loss, matthews_corrcoef,
                             precision_recall_fscore_support, roc_auc_score)

CLASS_NAMES = ("teacher", "student")


def _softmax(x):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def compute_full_metrics(y_true, y_pred, y_prob=None, labels=(0, 1), names=CLASS_NAMES):
    """Every metric we report in the paper. y_prob: (N,2) class probabilities (optional)."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    labels = list(labels)
    nan = float("nan")
    out = {"n": int(len(y_true))}
    if len(y_true) == 0:
        return out
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out["accuracy"] = float(accuracy_score(y_true, y_pred))
        out["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
        for avg in ("macro", "weighted"):
            p, r, f, _ = precision_recall_fscore_support(
                y_true, y_pred, labels=labels, average=avg, zero_division=0)
            out[f"precision_{avg}"], out[f"recall_{avg}"], out[f"f1_{avg}"] = float(p), float(r), float(f)
        p, r, f, s = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average=None, zero_division=0)
        for i, name in enumerate(names):
            out[f"precision_{name}"], out[f"recall_{name}"] = float(p[i]), float(r[i])
            out[f"f1_{name}"], out[f"support_{name}"] = float(f[i]), int(s[i])
        out["mcc"] = float(matthews_corrcoef(y_true, y_pred))
        try:
            out["cohen_kappa"] = float(cohen_kappa_score(y_true, y_pred, labels=labels))
        except Exception:
            out["cohen_kappa"] = nan
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=labels).ravel()
        out.update(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))
        out["specificity"] = float(tn / (tn + fp)) if (tn + fp) else nan
        out.update(roc_auc=nan, pr_auc=nan, log_loss=nan)
        if y_prob is not None:
            y_prob = np.asarray(y_prob, dtype=np.float64)
            if y_prob.ndim == 1:
                y_prob = np.stack([1 - y_prob, y_prob], axis=1)
            if len(np.unique(y_true)) == 2:
                try:
                    out["roc_auc"] = float(roc_auc_score(y_true, y_prob[:, 1]))
                    out["pr_auc"] = float(average_precision_score(y_true, y_prob[:, 1]))
                except Exception:
                    pass
            try:
                out["log_loss"] = float(log_loss(y_true, y_prob, labels=labels))
            except Exception:
                pass
    return out


def hf_compute_metrics(eval_pred):
    """compute_metrics for the HuggingFace Trainer (no plotting, returns every scalar metric)."""
    logits, labels = eval_pred[0], eval_pred[1]
    if isinstance(logits, (tuple, list)):
        logits = logits[0]
    logits = np.asarray(logits)
    full = compute_full_metrics(labels, logits.argmax(-1), _softmax(logits))
    return {k: v for k, v in full.items() if isinstance(v, (int, float))}


# Kept for backwards compatibility with the old finetuning scripts.
compute_metrics = hf_compute_metrics


def display_matrix(true, pred, save_path=None, show=False):
    """Confusion matrix figure + TN/FP/FN/TP printout (always 2x2, even if a class is missing)."""
    cm = confusion_matrix(true, pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4, 3))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Teacher", "Student"]).plot(
        cmap="Blues", xticks_rotation="horizontal", ax=ax)
    ax.set_title("Confusion Matrix for Speaker Classification")
    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=200)
    if show:
        plt.show()
    plt.close(fig)
    tn, fp, fn, tp = cm.ravel()
    print("Positive class = STUDENT(1); negative class = TEACHER(0)")
    print(f"True Negatives (TN): {tn}\nFalse Positives (FP): {fp}\n"
          f"False Negatives (FN): {fn}\nTrue Positives (TP): {tp}")
    print(classification_report(true, pred, labels=[0, 1], target_names=["Teacher", "Student"],
                                zero_division=0))
