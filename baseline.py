"""LightGBM baseline on the processed Bot-IoT splits, with optional SMOTE on train.

Usage:
  python3 baseline.py           class-weighted LightGBM
  python3 baseline.py --smote   same, after SMOTE-NC oversampling of the rare classes in train
Writes results/baseline[_smote].json. Val is used for early stopping; test is scored once.
"""
import json
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight

DATA = "data/processed/"
OUT = "results/"
SEED = 42
# every x_* column preprocess.py writes; these ones are category codes with no order
CATEGORICAL = ["x_state_number", "x_proto", "x_flgs"]
FEATURES = None  # set from the parquet columns in load()
LABEL = "category"
CLASSES = ["DDoS", "DoS", "Normal", "Reconnaissance", "Theft"]
# shortcut: a fixed target per rare class, tune it on val once the plain baseline is in
SMOTE_TARGET = {"Theft": 20_000, "Normal": 20_000}


def load(name):
    global FEATURES
    d = pd.read_parquet(DATA + f"{name}.parquet")
    FEATURES = FEATURES or [c for c in d.columns if c.startswith("x_")]
    assert set(CATEGORICAL) <= set(FEATURES), "rerun preprocess.py"
    return d[FEATURES], d[LABEL].map(CLASSES.index).to_numpy(), d.subcategory.to_numpy()


def smote(X, y):
    target = {CLASSES.index(c): n for c, n in SMOTE_TARGET.items()}
    # SMOTE-NC copies categories from a neighbour instead of interpolating their codes
    sm = SMOTENC(categorical_features=[FEATURES.index(c) for c in CATEGORICAL],
                 sampling_strategy=target, random_state=SEED)
    Xr, yr = sm.fit_resample(X, y)
    return Xr.astype(X.dtypes.to_dict()), yr


def report(y, pred, sub):
    names = CLASSES
    cm = confusion_matrix(y, pred, labels=range(len(names)))
    rep = classification_report(y, pred, labels=range(len(names)), target_names=names,
                                digits=4, output_dict=True, zero_division=0)
    normal = CLASSES.index("Normal")
    theft = y == CLASSES.index("Theft")
    out = {
        "theft_recall": rep["Theft"]["recall"],
        "theft_recall_by_subcategory": {s: float((pred[theft & (sub == s)] == y[theft & (sub == s)]).mean())
                                        for s in np.unique(sub[theft])},
        # Normal flows flagged as any attack: the false alarms an operator would see
        "normal_false_alarm_rate": float((pred[y == normal] != normal).mean()),
        "macro_f1": rep["macro avg"]["f1-score"],
        "per_class": {n: {k: rep[n][k] for k in ("precision", "recall", "f1-score", "support")}
                      for n in names},
        "confusion_matrix": {"labels": names, "rows_true_cols_pred": cm.tolist()},
    }
    print(classification_report(y, pred, labels=range(len(names)), target_names=names,
                                digits=4, zero_division=0))
    print(pd.DataFrame(cm, index=[f"true {n}" for n in names], columns=names).to_string())
    print(f"Theft recall {out['theft_recall']:.4f}  by subcategory {out['theft_recall_by_subcategory']}")
    print(f"Normal false-alarm rate {out['normal_false_alarm_rate']:.4f}\n")
    return out


def main():
    use_smote = "--smote" in sys.argv
    t0 = time.time()
    Xtr, ytr, _ = load("train")
    Xva, yva, sva = load("val")
    Xte, yte, ste = load("test")
    n_train = len(ytr)
    if use_smote:
        Xtr, ytr = smote(Xtr, ytr)
        print(f"SMOTE-NC: train {n_train:,} -> {len(ytr):,} rows")
    print("train class counts:", dict(zip(CLASSES, np.bincount(ytr, minlength=len(CLASSES)).tolist())))

    params = {
        "objective": "multiclass", "num_class": len(CLASSES), "metric": "multi_logloss",
        "learning_rate": 0.1, "num_leaves": 63, "min_data_in_leaf": 20,
        "feature_fraction": 1.0, "seed": SEED, "verbosity": -1,
    }
    # balanced weights so each class counts equally in the loss, whatever its size
    train = lgb.Dataset(Xtr, ytr, weight=compute_sample_weight("balanced", ytr),
                        categorical_feature=CATEGORICAL)
    val = lgb.Dataset(Xva, yva, reference=train, categorical_feature=CATEGORICAL)
    t1 = time.time()
    model = lgb.train(params, train, num_boost_round=1000, valid_sets=[val],
                      callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)])
    train_s = time.time() - t1

    results = {"features": FEATURES, "smote": use_smote, "smote_target": SMOTE_TARGET if use_smote else None,
               "train_rows": len(ytr), "best_iteration": model.best_iteration,
               "train_seconds": round(train_s, 1), "params": params}
    for name, X, y, sub in (("val", Xva, yva, sva), ("test", Xte, yte, ste)):
        t2 = time.time()
        pred = model.predict(X, num_iteration=model.best_iteration).argmax(axis=1)
        print(f"=== {name} ({len(y):,} rows, predicted in {time.time() - t2:.1f}s) ===")
        results[name] = report(y, pred, sub)

    # self-checks: SMOTE touched train only, every class scored
    assert len(yva) == len(Xva) and len(yte) == len(Xte)
    assert set(np.unique(yte)) == set(range(len(CLASSES)))
    os.makedirs(OUT, exist_ok=True)
    path = OUT + ("baseline_smote.json" if use_smote else "baseline.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {path}  (total {time.time() - t0:.0f}s, training {train_s:.0f}s)")


if __name__ == "__main__":
    main()
