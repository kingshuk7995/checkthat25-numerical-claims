import argparse
import json

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score

LABELS = ["True", "False", "Conflicting"]


def norm(x):
    x = str(x).strip()
    return (
        "Conflicting"
        if x.lower() in {"conflicting", "half true/false"}
        else x.capitalize()
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--pred", required=True)
    a = ap.parse_args()
    gold = [norm(g["label"]) for g in json.load(open(a.gold, encoding="utf-8"))]
    p = pd.read_csv(a.pred).sort_values("index")
    assert len(p) == len(gold), f"expected {len(gold)} rows, got {len(p)}"
    assert list(p["index"]) == list(range(len(gold))), "index must be 0..N-1"
    pred = [norm(v) for v in p["verdict"]]
    bad = sorted(set(pred) - set(LABELS))
    assert not bad, f"unknown labels: {bad}"
    print(classification_report(gold, pred, labels=LABELS, digits=4, zero_division=0))
    print("Confusion matrix (rows = gold, cols = predicted):", LABELS)
    print(confusion_matrix(gold, pred, labels=LABELS))
    print(f"Macro-F1: {f1_score(gold, pred, labels=LABELS, average='macro'):.4f}")
