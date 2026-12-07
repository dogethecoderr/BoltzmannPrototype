"""Bot-IoT preprocessing: merge, split, scale, binarize.

Input  (see README "Data"):
  data/raw/UNSW_2018_IoT_Botnet_Full5pc_{1..4}.csv   5% extract, with header
  data/raw/full_extract/{theft,normal}_full.csv      rare classes from the full dataset, no header
Output:
  data/processed/{train,val,test}.parquet   scaled features, binary features, labels
  data/processed/params.json                scaling + binarization settings (fit on train only)
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RAW = "data/raw/"
OUT = "data/processed/"
SEED = 42

# UNSW 10-best minus seq, N_IN_Conn_P_SrcIP, N_IN_Conn_P_DstIP: all three encode
# file/row order rather than traffic behaviour (N_IN_Conn = same-IP count per fixed
# 100-row block of the 5% file), so they would leak which capture session a row came from.
NUMERIC = ["stddev", "min", "mean", "max", "srate", "drate",
           # per-flow counts/sizes present in both files (match on overlapping rows)
           "pkts", "bytes", "dur", "sum", "spkts", "dpkts", "sbytes", "dbytes", "rate"]
# heavy-tailed (e.g. bytes max 7e7, rate max 1e6): log1p before scaling
LOG = ["srate", "drate", "pkts", "bytes", "dur", "sum", "spkts", "dpkts", "sbytes", "dbytes", "rate"]
CATEG = ["proto", "flgs"]  # text categories; codes are fit on train (see fit_params)
KEY = ["stime", "saddr", "sport", "daddr", "dport"]
LABELS = ["category", "subcategory"]

# Column layout of the header-less full-dataset CSVs (35 cols). Verified: the 6 shared
# numeric features match the 5% extract exactly on overlapping Theft rows.
FULL_COLS = ("pkSeqID stime flgs proto saddr sport daddr dport pkts bytes state ltime seq dur "
             "mean stddev smac dmac sum min max soui doui sco dco spkts dpkts sbytes dbytes "
             "rate srate drate attack category subcategory").split()

# state text -> state_number, as used in the 5% extract (checked one-to-one there).
STATE_NUMBER = {"RST": 1, "CON": 2, "REQ": 3, "INT": 4, "URP": 5, "FIN": 6,
                "ACC": 7, "NRS": 8, "ECO": 9, "TST": 10, "MAS": 11}

COLS = KEY + ["state"] + CATEG + NUMERIC + LABELS
STR = {"saddr": str, "sport": str, "daddr": str, "dport": str}


def load():
    five = pd.concat([pd.read_csv(f, usecols=COLS + ["state_number"], dtype=STR)
                      for f in sorted(glob.glob(RAW + "UNSW_2018_IoT_Botnet_Full5pc_*.csv"))],
                     ignore_index=True)
    assert len(five) == 3_668_522, len(five)
    assert (five.state.map(STATE_NUMBER) == five.state_number).all(), "state mapping drifted"
    five = five.drop(columns="state_number").assign(source="5pc")

    full = pd.concat([pd.read_csv(RAW + f"full_extract/{n}_full.csv", header=None,
                                  names=FULL_COLS, usecols=COLS, dtype=STR)
                      for n in ("theft", "normal")], ignore_index=True).assign(source="full")
    assert (full.category == "Theft").sum() == 1587

    # Rows in both files: the 5% extract renumbered pkSeqID and prints stime at different
    # precision, so match on endpoints + feature values that are identical in both files.
    # Missing ports are "-1" in the 5% file and blank in the full file.
    def key(d):
        k = d[KEY[1:]].fillna("-1").agg("|".join, axis=1)
        for c in ("mean", "stddev", "max"):
            k += "|" + d[c].round(6).astype(str)
        return k

    rare = five.category.isin(full.category.unique())  # only these can overlap
    dup = pd.Series(False, index=five.index)
    dup[rare] = key(five[rare]).isin(set(key(full))).values
    print(f"5% rows also in full extract (dropped): {dup.sum()} "
          f"{five[dup].category.value_counts().to_dict()}")
    df = pd.concat([five[~dup], full], ignore_index=True)
    df["state_number"] = df.state.map(STATE_NUMBER)
    assert df.state_number.notna().all(), df.state[df.state_number.isna()].unique()
    return df[NUMERIC + ["state_number"] + CATEG + LABELS + ["source"]]


def split(df):
    # Stratify on subcategory so Data_Exfiltration (118 rows) lands in every split.
    train, rest = train_test_split(df, test_size=0.30, stratify=df.subcategory, random_state=SEED)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest.subcategory, random_state=SEED)
    return {"train": train, "val": val, "test": test}


def fit_params(train):
    x = train[NUMERIC].copy()
    x[LOG] = np.log1p(x[LOG])
    return {
        "numeric": NUMERIC,
        "log1p": LOG,
        "min": x.min().to_dict(),
        "max": x.max().to_dict(),
        # bit = value > train median, computed on raw values
        "threshold": train[NUMERIC].median().to_dict(),
        "states": sorted(train.state_number.unique().tolist()),
        **{c: sorted(train[c].unique().tolist()) for c in CATEG},
    }


def transform(d, p):
    x = d[NUMERIC].copy()
    x[LOG] = np.log1p(x[LOG])
    lo, hi = pd.Series(p["min"]), pd.Series(p["max"])
    # [-1, 1] to match the GAN decoder's tanh output; val/test may fall slightly outside.
    scaled = (2 * (x - lo) / (hi - lo).replace(0, 1) - 1).add_prefix("x_")
    scaled["x_state_number"] = d.state_number
    for c in CATEG:  # integer code per category seen in train, -1 if unseen
        scaled[f"x_{c}"] = pd.Categorical(d[c], categories=p[c]).codes.astype("int16")
    bits = (d[NUMERIC] > pd.Series(p["threshold"])).astype("int8").add_prefix("b_")
    for s in p["states"]:
        bits[f"b_state_{s}"] = (d.state_number == s).astype("int8")
    for c in CATEG:
        for i, v in enumerate(p[c]):
            bits[f"b_{c}_{i}"] = (d[c] == v).astype("int8")
    return pd.concat([scaled, bits, d[LABELS + ["source"]]], axis=1).reset_index(drop=True)


def main():
    df = load()
    parts = split(df)
    p = fit_params(parts["train"])
    os.makedirs(OUT, exist_ok=True)
    for name, d in parts.items():
        t = transform(d, p)
        t.to_parquet(OUT + f"{name}.parquet", index=False)
        print(f"{name}: {len(t):,} rows  {t.category.value_counts().to_dict()}")
    with open(OUT + "params.json", "w") as f:
        json.dump(p, f, indent=2)

    # self-checks
    n = {k: len(v) for k, v in parts.items()}
    assert sum(n.values()) == len(df)
    assert not set(parts["train"].index) & (set(parts["val"].index) | set(parts["test"].index))
    for k, v in parts.items():
        assert (v.subcategory == "Data_Exfiltration").sum() > 0, k
    tr = transform(parts["train"], p)
    xcols = [f"x_{c}" for c in NUMERIC]
    assert tr[xcols].min().min() >= -1 and tr[xcols].max().max() <= 1
    bitrate = tr.filter(like="b_").mean()
    print("binary features (fraction of 1s in train):\n" + bitrate.round(3).to_string())
    print(f"RBM visible units: {bitrate.size}")


if __name__ == "__main__":
    main()
