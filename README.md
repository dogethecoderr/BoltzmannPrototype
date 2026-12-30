# BoltzmannPrototype

Data pipeline and baseline for testing whether a Boltzmann machine, trained classically or with quantum annealing, helps detect rare attacks in IoT network traffic. The planned design uses a Restricted Boltzmann Machine (RBM) to supply the input of a GAN, which generates extra Theft flows for training a LightGBM classifier.

## Status (December 2026)

| Part | State |
|---|---|
| Data sourcing and rare-class extraction | Done |
| Preprocessing (`preprocess.py`) | Done |
| LightGBM baseline, with and without SMOTE (`baseline.py`) | Done |
| RBM | Input features ready; no training code in this repo |
| GAN, adversarial tests, quantum comparison | Designed, not started |

### Work completed

**Data.** The 5% extract has only 79 Theft flows, so all 1,587 were pulled from the full dataset along with 7,192 Normal flows. The 556 flows present in both sources are kept once. The merged set has 3,676,745 flows.

**Preprocessing.** Splits 70/15/15, stratified by subcategory. All scaling, thresholds and category codes are fit on train only. Row-order columns (`seq`, `N_IN_Conn_*`) are dropped because they reveal position in the file, not behaviour. Each flow is written in two forms:
- `x_*`: 15 numeric features scaled to [-1, 1], plus integer codes for state, protocol and flags
- `b_*`: 45 on/off features for the RBM

**Baseline.** Class-weighted LightGBM predicting `category`. Test-set results:

| Run | Theft precision | Theft recall | Normal false alarms | Macro F1 |
|---|---|---|---|---|
| 6 numeric features + state | 11.5% | 95.8% | 0.93% | 0.769 |
| 15 numeric features + state, protocol, flags | 72.3% | 98.7% | 0.93% | 0.963 |
| Same, with SMOTE | 73.4% | 99.6% | 0.93% | 0.965 |

- With the first feature set, about 1,750 Reconnaissance flows in test were labelled Theft. The added features cut that to 88.
- `rate` and `bytes` do most of the work separating Theft from Reconnaissance.
- SMOTE changes little, so Theft recall leaves little room for generated data to improve. Robustness is the more useful test for the RBM and GAN.

The first row comes from commit `250b29c`; the other two are in `results/`.

**RBM preparation.** The 45 `b_*` columns are the RBM's visible units: 15 numeric (1 if above the train median), 11 state, 7 protocol and 12 flags. Background notes on how an RBM works and how it fits this project are in [rbm-explained.md](https://github.com/dogethecoderr/pytorch-rbm/blob/master/rbm-explained.md), in a fork of [GabrielBianconi/pytorch-rbm](https://github.com/GabrielBianconi/pytorch-rbm). The `rbm.py` there is the original author's code and has not been run on this data.

### Known limits

- Every Theft and Normal flow comes from the full files and every other flow from the 5% files, so a model could partly learn the source. Shared rows match closely, but that check covers only Theft and Normal.
- Val and test hold 238 Theft flows each, so one flow moves recall by about 0.4 points. Theft recall is 95.0% on val against 98.7% on test.
- The feature sets were compared on test as well as val, so the test figures are slightly optimistic.
- One median cut per numeric feature gives the RBM coarse input.

### Next steps

1. Train a classical RBM on the `b_*` columns, with both contrastive divergence (CD) and persistent CD, and check whether its samples include Theft-like patterns.
2. Feed RBM samples to a GAN and add the generated Theft flows to train only.
3. Test robustness on Theft flows altered to evade a separate stand-in model, and on a real attack type left out of training.
4. Compare quantum-annealed and classical RBM training against the same baselines. Give every model the same extra data, and report Theft recall and false alarms rather than accuracy.

## Data

This project uses the **Bot-IoT** dataset from UNSW Canberra. The data is not stored in this repo: it is large (~1.5 GB) and owned by UNSW, so download it from the official source. Everything under `data/` is git-ignored.

### 1. Create the folders

```bash
mkdir -p data/raw data/processed
```

### 2. Download

Source: [Bot-IoT dataset on UNSW SharePoint](https://unsw-my.sharepoint.com/personal/z5131399_ad_unsw_edu_au/_layouts/15/onedrive.aspx?id=%2Fpersonal%2Fz5131399%5Fad%5Funsw%5Fedu%5Fau%2FDocuments%2FBot%2DIoT%5FDataset%2FDataset&viewid=604d81f1%2D64a9%2D4a09%2D8464%2D3c45ff9ba8fe&ga=1) (browser only; command-line download is blocked).

Put these directly in `data/raw/`:

| Files | Folder on SharePoint | Why |
|---|---|---|
| `UNSW_2018_IoT_Botnet_Full5pc_1.csv` … `_4.csv` | 5% → All features | Main dataset (3,668,522 flows) |
| `UNSW_2018_IoT_Botnet_Final_10_best_Training.csv`, `_Testing.csv` | 5% → 10-best features | Reference 10-feature subset |

The 5% extract has only 79 Theft flows. To get all 1,587, also download these from **Entire Dataset** into `data/raw/to_be_sorted/`:

| Files | Why |
|---|---|
| `UNSW_2018_IoT_Botnet_Dataset_1.csv`, `_2.csv` | All Theft flows are in file 2 (IDs 1,828,322–1,830,096); file 1 adds Normal flows |
| `UNSW_2018_IoT_Botnet_Dataset_Feature_Names.csv` | Column names (the full files have no header row) |

### 3. Extract the rare classes from the full files

```bash
cd data/raw && mkdir -p full_extract
find to_be_sorted -name 'UNSW_2018_IoT_Botnet_Dataset_*.csv' -print0 | sort -zV | xargs -0 awk -F',' \
  '{c=$(NF-1); gsub(/"/,"",c)} c=="Theft"{print > "full_extract/theft_full.csv"} c=="Normal"{print > "full_extract/normal_full.csv"}'
```

After this, `to_be_sorted/` can be deleted.

### 4. Check

| Check | Expected |
|---|---|
| 5% extract rows | 3,668,522 (DDoS 1,926,624 · DoS 1,650,260 · Reconnaissance 91,082 · Normal 477 · Theft 79) |
| `full_extract/theft_full.csv` | 1,587 rows (Keylogging 1,469 · Data_Exfiltration 118) |
| `full_extract/normal_full.csv` | 6,934 rows from files 1 + 2 (our copy has 7,192 because it also used files 5, 46–50 and 74) |

### 5. Preprocess

```bash
pip install -r requirements.txt
python3 preprocess.py   # ~1 min; writes data/processed/{train,val,test}.parquet + params.json
```

### 6. Baseline

```bash
python3 baseline.py           # class-weighted LightGBM, ~1 min; writes results/baseline.json
python3 baseline.py --smote   # same after SMOTE-NC on train (Theft, Normal -> 20k rows); results/baseline_smote.json
```

Predicts `category`. Uses val for early stopping and reports per-class metrics, Theft recall by subcategory and the Normal false-alarm rate on val and test.

### Known differences between the files

- The full files have 35 columns and the 5% files have 46. Only per-flow columns found in both are used: `stddev min mean max srate drate pkts bytes dur sum spkts dpkts sbytes dbytes rate`, plus `state`, `proto` and `flgs` as categories. They match on the 556 rows found in both files, apart from `bytes`/`sbytes` in 4 rows and tiny `dur` differences in 3. The 5%-only aggregate columns (`TnBP*`, `TnP_*`, `AR_P_*`, `Pkts_P_*`) are computed over rows of the 5% file and cannot be rebuilt for full-file rows, so they are dropped. `state_number` is rebuilt from `state`. `N_IN_Conn_P_SrcIP` / `N_IN_Conn_P_DstIP` are not used: they are counts per fixed 100-row block of the 5% file, i.e. row-order artifacts (as is `seq`, also dropped).
- `pkSeqID` values in the 5% extract were renumbered and `stime` precision differs, so overlapping rows are matched on IPs, ports and feature values. Missing ports are `-1` in the 5% file and blank in the full files.
- The 79 Theft and 477 Normal flows in the 5% extract are all in the full extract; `preprocess.py` drops the 5% copies.

### Citation

N. Koroniotis, N. Moustafa, E. Sitnikova, B. Turnbull, "Towards the development of realistic botnet dataset in the Internet of Things for network forensic analytics: Bot-IoT dataset," *Future Generation Computer Systems*, vol. 100, pp. 779–796, 2019.
