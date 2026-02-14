import numpy as np
from scamshield.core.data_synth import make_dataset
from scamshield.core.modeling import predict_risk

def evaluate_model(n: int = 600, seed: int = 99):
    texts, y = make_dataset(n=n, seed=seed)
    y = y.astype(int)

    probs = []
    preds = []
    for t in texts:
        p, _ = predict_risk(t)
        probs.append(p)
        preds.append(1 if p >= 0.5 else 0)

    preds = np.array(preds, dtype=int)

    tp = int(((preds == 1) & (y == 1)).sum())
    tn = int(((preds == 0) & (y == 0)).sum())
    fp = int(((preds == 1) & (y == 0)).sum())
    fn = int(((preds == 0) & (y == 1)).sum())

    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    acc = (tp + tn) / (tp + tn + fp + fn + 1e-9)

    return {
        "acc": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "note": "Eval is on synthetic holdout. Feedback training improves real-world behavior over time.",
    }
