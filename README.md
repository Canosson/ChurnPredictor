# Duolingo Learner Disengagement Prediction

LSTM trained on rolling 3-day behavioral sequences to flag learners likely to disengage — validated on 115,222 real Duolingo users.

## What it does

Predicts whether a learner will return to Duolingo within 3 days, using their last 3 active days of behavioral data as input. The model outputs a risk score that can drive precision re-engagement campaigns.

**Primary model:** LSTM — 2-layer recurrent neural network  
**AUC:** 0.699 · **Precision:** 81.8% (+11pp vs. no-model baseline) · **Recall:** 64.5%

## Quick start

```bash
# Install dependencies
uv sync

# Train everything and print results table
python -m src.train_v2

# Run the interactive presentation
python presentation.py   # → http://127.0.0.1:8050

# Explore data and leakage audit
jupyter notebook notebooks/01_eda.ipynb
```

## Dataset

Harvard Dataverse — Duolingo Half-Life Regression dataset (1.2 GB, not included).

```bash
curl -L "https://dataverse.harvard.edu/api/access/datafile/3091087" \
  | gunzip > data/raw/settles.acl16.learning_traces.13m.csv
```

DOI: `10.7910/DVN/N8XJME` · 12.8M records · 115K users · 12-day window (Feb–Mar 2013)

## Pipeline

```
load_raw()                      # src/data_loader.py
    ↓
build_daily_features(df)        # src/features.py    → 11 features per user per day
    ↓
build_rolling_windows(daily)    # src/windows.py     → 59,825 windows (3 days × 11 features)
    ↓
window_split(X, y, dates)       # src/train_test_split.py → temporal 80/20
    ↓
train_logistic / train_rf       # src/baselines.py
train_v2()                      # src/train_v2.py    → models/lstm_v2.pt
    ↓
metrics table printed inline
```

## Features (11 per active day)

| # | Feature | Description |
|---|---|---|
| 1 | `daily_sessions` | Word-level records that day |
| 2 | `mean_p_recall` | Mean recall rate |
| 3 | `unique_words_practiced` | Distinct words seen |
| 4 | `mean_delta` | Mean seconds since last seeing each word |
| 5 | `accuracy_trend` | Delta mean_p_recall vs. 3 active days ago |
| 6 | `session_gap_days` | Days since previous active day |
| 7 | `history_correct_ratio` | sum(correct) / sum(seen) |
| 8 | `struggling_word_count` | Words where p_recall < 0.5 |
| 9 | `streak_length` | Consecutive calendar days active |
| 10 | `days_since_first_session` | Lifecycle stage |
| 11 | `total_active_days_so_far` | Cumulative active days |

## Results

Test set: 11,965 windows · 70.5% return rate · window-level temporal split

| Model | Recall | Precision | F1 | AUC |
|---|---|---|---|---|
| Majority-class baseline | 1.000 | 0.705 | 0.827 | 0.500 |
| Logistic Regression | 0.567 | 0.832 | 0.674 | 0.694 |
| Random Forest | **0.831** | 0.761 | **0.795** | 0.691 |
| **LSTM (primary)** | 0.645 | **0.818** | 0.721 | **0.699** |

AUC is the honest metric at 70.5% base rate — F1 is misleading (majority-class scores 0.827). LSTM leads on AUC and precision; Random Forest leads on recall.

## Known limitations

- **Dataset scope:** 12-day observation window cannot define true churn. "7-day silence in 12 days" is closer to "skipped a week." A production churn model needs months of history.
- **Methodology note:** An earlier pipeline version had label leakage from sequence-length padding (~83% of apparent AUC). This version uses rolling windows, future-only labels, and a temporal train/test split to eliminate that bias.
- **No session reconstruction:** Sessions are approximated at daily granularity (not 30-minute windows).

## Project structure

```
src/
  data_loader.py      # load raw CSV
  features.py         # build 11 daily features
  windows.py          # rolling 3-day windows + censoring filter
  train_test_split.py # temporal window split
  baselines.py        # logistic regression + random forest
  model.py            # ChurnLSTM architecture
  train_v2.py         # full training loop (primary entry point)
  train.py            # deprecated v1 pipeline
  labels.py           # deprecated v1 label engineering
  evaluate.py         # deprecated v1 evaluation

notebooks/
  01_eda.ipynb        # EDA + leakage audit (section 10)

models/               # saved artifacts (git-ignored, reproducible)
  lstm_v2.pt
  scaler_v2.pkl

presentation.py       # 7-slide Dash presentation
```

## Load saved model

```python
from src.train_v2 import load_scaler
from src.model import ChurnLSTM
import torch

model = ChurnLSTM()
model.load_state_dict(torch.load("models/lstm_v2.pt", weights_only=True))
model.eval()
scaler = load_scaler()
# X_new shape: (n, 3, 11) — apply scaler before inference
X_scaled = scaler.transform(X_new.reshape(n, -1)).reshape(n, 3, 11)
```
