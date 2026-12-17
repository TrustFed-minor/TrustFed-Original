"""Select a decision rule on public validation data and freeze it for testing."""

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


@torch.no_grad()
def evaluate(model, dataset, threshold=None):
    model.eval()
    x, y = dataset[:]
    logits = torch.cat([model(batch) for batch in x.split(1024)])
    probs = logits.sigmoid().numpy()
    labels = y.numpy().astype(int)
    both = len(np.unique(labels)) == 2
    if threshold is None:
        threshold = 0.5
        if both:
            p, r, candidates = precision_recall_curve(labels, probs)
            f1 = 2 * p * r / np.maximum(p + r, 1e-12)
            threshold = float(candidates[f1[:-1].argmax()])
    pred = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
    return dict(
        threshold=threshold,
        loss=torch.nn.functional.binary_cross_entropy_with_logits(logits, y).item(),
        accuracy=float(accuracy_score(labels, pred)),
        precision=float(precision_score(labels, pred, zero_division=0)),
        recall=float(recall_score(labels, pred, zero_division=0)),
        f1=float(f1_score(labels, pred, zero_division=0)),
        auc_roc=float(roc_auc_score(labels, probs)) if both else None,
        average_precision=float(average_precision_score(labels, probs)) if labels.any() else None,
        mcc=float(matthews_corrcoef(labels, pred)),
        fpr=float(fp / max(1, fp + tn)),
        tp=int(tp),
        fp=int(fp),
        tn=int(tn),
        fn=int(fn),
    )
