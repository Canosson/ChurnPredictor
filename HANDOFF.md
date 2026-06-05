# HANDOFF — Duolingo Learner Churn Prediction

**Date:** 2026-06-04
**Status:** All phases complete (1–7 + v2 pipeline). Leakage audit completed. v2 rolling-window LSTM trained and validated.

---

## What This Project Does

Predicts which Duolingo learners are about to disengage using an LSTM trained on
rolling 3-day behavioral sequences. The project went through two pipeline generations:

- **v1 (churn framing):** 5-day fixed windows, 7-day churn label — found to have 83%
  label leakage from sequence-length padding. Documented as an intentional finding.
- **v2 (next-session framing):** Rolling 3-day windows, 3-day return horizon, censoring
  filter, window-level temporal split. Clean labels, LSTM beats baselines on AUC.

Full spec in `PROJECT.md`. Leakage analysis interactive in `notebooks/01_eda.ipynb` §10.

---

## Current State

### Done

| Phase | Description | Key files |
|---|---|---|
| 1 | Folder structure, dependencies, `.gitignore` | `pyproject.toml`, `.gitignore` |
| 2 | Data loader, EDA notebook | `src/data_loader.py`, `notebooks/01_eda.ipynb` |
| 3 | Label engineering, feature engineering, pipeline smoke test | `src/labels.py`, `src/features.py` |

| 4 | Stratified train/test split (time-based abandoned — see below) | `src/train_test_split.py` |
| 5 | Logistic Regression + Random Forest baselines | `src/baselines.py` |
| 6 | LSTM architecture + training loop | `src/model.py`, `src/train.py` |
| 7 | Side-by-side metrics table | `src/evaluate.py` |
| v2 | Rolling-window task, censoring fix, improved LSTM | `src/windows.py`, `src/train_v2.py` |
| v2 | Leakage audit visualised in notebook | `notebooks/01_eda.ipynb` §10 |

---

## Critical Design Change from PROJECT.md

**The original 21-day churn window does not work with this dataset.**

The Duolingo Half-Life Regression dataset spans only **12 days**
(2013-02-28 → 2013-03-12). A 21-day lookback window is larger than the entire
dataset, making the label vacuous (0.0% churn by construction).

A four-voice council was run. The consensus recommendation, adopted here:

| Parameter | PROJECT.md original | Adopted value | Reason |
|---|---|---|---|
| Churn threshold | 21 days | **7 days** | Largest viable window; gives 30% positive class at user level |
| LSTM window | 14 timesteps | **5 timesteps** | Dataset max is 12 days; 5 leaves room for the label horizon |
| Min active days | filter < 14 | **filter < 3** | Most users have 1–5 active days in the 12-day window |

---

## Key Numbers (from full dataset run)

| Metric | Value |
|---|---|
| Total records | 12,854,226 |
| Unique users | 115,222 |
| Dataset span | 12 days |
| Churn rate (all users, 7d threshold) | 30.2% |
| Users eligible for sequencing (≥ 3 active days) | 32,067 |
| **Churn rate in training sequences** | **7.0%** |
| **Class imbalance in training data** | **~13:1** |

> The gap between 30% and 7% is not a bug. Users who churned early (1–2 active
> days) are filtered out by `MIN_ACTIVE_DAYS=3`. The model predicts churn among
> already-engaged users. This is the right framing given the dataset.

---

## Pipeline

**v1 (churn, deprecated — leaky labels):**
```
load_raw() → generate_labels() → build_daily_features() → build_sequences()
    → time_split() → baselines + train() → run_evaluation()
```

**v2 (next-session, current — use this):**
```
load_raw()                       # src/data_loader.py
    ↓
build_daily_features(df)         # src/features.py   → (user_id, date, 8 features)
    ↓
build_rolling_windows(daily)     # src/windows.py    → X (59825, 3, 11), y, anchor_dates
                                 #   censored windows dropped (horizon > dataset_end)
    ↓
window_split(X, y, anchor_dates) # src/train_test_split.py → temporal 80/20
    ↓
_normalise(X_train, X_test)      # src/train_v2.py   → saves models/scaler_v2.pkl
    ↓
train_logistic / train_random_forest                 # src/baselines.py
train_v2()                       # src/train_v2.py   → models/lstm_v2.pt
    ↓
metrics table printed inline
```

---

## The 11 Features (per user per active day)

Original 8 (v1 + v2):

| # | Feature | Description |
|---|---|---|
| 1 | `daily_sessions` | Word-level records that day |
| 2 | `mean_p_recall` | Mean recall rate |
| 3 | `unique_words_practiced` | Distinct words seen |
| 4 | `mean_delta` | Mean seconds since last seeing each word |
| 5 | `accuracy_trend` | Delta of `mean_p_recall` vs 3 active days ago |
| 6 | `session_gap_days` | Days since previous active day |
| 7 | `history_correct_ratio` | `sum(history_correct) / sum(history_seen)` |
| 8 | `struggling_word_count` | Words where `p_recall < 0.5` |

Added in v2 (trajectory features — give the LSTM real sequential signal):

| # | Feature | Description |
|---|---|---|
| 9  | `streak_length` | Consecutive calendar days active ending at this day (resets on any gap > 1d) |
| 10 | `days_since_first_session` | Calendar days from user's very first active day (lifecycle stage) |
| 11 | `total_active_days_so_far` | Cumulative count of active days up to and including this row |

---

## Model Results

### v1 — Churn framing (inflated by leakage, for reference only)

| Model | Recall | Precision | F1 | AUC |
|---|---|---|---|---|
| Logistic Regression | 0.864 | 0.234 | 0.368 | 0.884 |
| Random Forest | 0.235 | 0.378 | 0.290 | 0.878 |
| LSTM (deprecated) | 0.734 | 0.136 | 0.230 | 0.738 |

~83% of AUC came from sequence-length leakage, not behavioral signal. Do not cite these.

### v2 — Next-session prediction (honest, use these)

Test set: 11,965 windows, 70.5% return rate, window-level temporal split, **11 features**.

| Model | Recall | Precision | F1 | AUC |
|---|---|---|---|---|
| Majority-class baseline | 1.000 | 0.705 | 0.827 | 0.500 |
| Logistic Regression | 0.567 | 0.832 | 0.674 | 0.694 |
| Random Forest | **0.831** | 0.761 | **0.795** | 0.691 |
| **LSTM (primary)** | 0.645 | **0.818** | 0.721 | **0.699** |

**Primary model: LSTM.** Project goal is an RNN-based sequence model; AUC is the
selection metric (threshold-independent). LSTM leads on AUC (0.699) and precision —
better for ranked interventions (+11pp precision lift over majority-class baseline).
RF leads on recall if raw flag rate is the priority. Note: F1 is misleading here —
majority-class classifier scores F1=0.827 at 70.5% base rate; AUC is the honest metric.

Run via: `python -m src.train_v2`

---

## Leakage Audit (post-build, 2026-06-04)

A four-voice council stress-tested the methodology. The core finding:

### The Label/Feature Overlap Problem

The churn label is defined from a user's **last** active day; the features are built
from the user's **first 5** active days. These windows overlap for churned users
(who often stopped within those first 5 days), creating a structural leakage path.

More concretely: users with fewer than 5 real active days get **left-padded with zero
rows** in the sequence. Users with only 3 active days (heavy padding) are far more
likely to be churned than users with 5+ active days. The model can partially read
the label from the padding pattern alone.

### Leakage Quantification

A single-feature test was run: train LogReg on **one feature only** — the count of
non-padded (real) rows per user sequence:

| Model | AUC |
|---|---|
| 1 feature: non-padded row count | **0.731** |
| 8 features: full LogReg | 0.884 |
| Majority-class baseline | 0.500 |

The trivial count feature recovers **83% of the full model's discriminative power**
(0.731 / 0.884). Churn-by-count breakdown:

| Real rows in sequence | Churn rate |
|---|---|
| 3 (max padding) | **13.7%** |
| 4 | 6.6% |
| 5 (no padding) | **1.0%** |

A 14× churn-rate gradient from a single count. The remaining +0.153 AUC gap represents
genuine behavioral signal from the 8 features, but ~83% of the model's power is from
leakage, not prediction.

### The Abandoned Time-Based Split

`src/train_test_split.py` originally sorted users by first-active date and put the
newest 20% in test. That produced **0.0% churn in the test set** — users who started
late in the 12-day window mechanically cannot have a positive churn label (they haven't
had 7 days to go silent yet). This was the falsifying signal: the label is a function
of calendar position, not behavior.

The project switched to stratified random split, which hides this problem by mixing
cohorts. The 0%-churn time-split result is the more honest evaluation; the stratified
metrics should be read as upper bounds.

### What This Means

- The dataset (12 calendar days) cannot support a true churn task. "Churn" defined as
  "7-day silence within a 12-day window" is closer to "skipped a week" than disengagement.
- Reported AUCs overstate generalization by ~0.15 due to the padding leakage.
- The LSTM underperforming LR is **not** explained by thin sequences alone — the LSTM
  (val loss 1.073→1.065, early-stopped epoch 16) essentially didn't converge, suggesting
  the leaky signal is more easily captured linearly.
- The project is valid as a **learning exercise and engineering sandbox**, not as a
  deployable churn model.

### If You Want Real Churn Prediction

Use a dataset with months of activity history and a real retention/subscription signal
(e.g., Kaggle Telco Churn, or Duolingo data from a research partnership with a longer
window). This codebase is structurally reusable — swap the data loader and label
generator.

---

## Class Imbalance Handling

**v1 (churn):** 13:1 imbalance → `pos_weight=13.0` hardcoded. This was one cause of
the LSTM's flat training loss.

**v2 (next-session):** Near-balanced (0.35:1 neg:pos). `pos_weight` computed dynamically
from training labels: `neg_count / pos_count ≈ 0.33`. The LSTM trains properly as
a result. Saved artifacts: `models/lstm_v2.pt` + `models/scaler_v2.pkl`.

---

## How to Resume

```bash
source .venv/bin/activate

# v2 pipeline — train everything and print results table (primary)
python -m src.train_v2

# v1 pipeline — deprecated churn framing, for reference only
python -m src.evaluate

# Leakage audit with charts (notebook section 10)
jupyter notebook notebooks/01_eda.ipynb
```

**Load saved v2 model for inference:**
```python
from src.train_v2 import load_scaler
from src.model import ChurnLSTM
import torch

model = ChurnLSTM()
model.load_state_dict(torch.load("models/lstm_v2.pt", weights_only=True))
model.eval()
scaler = load_scaler()  # loads models/scaler_v2.pkl
# apply scaler before inference: X_new = scaler.transform(X_new.reshape(n, -1)).reshape(n, 3, 11)
```

**Run the interactive presentation:**
```bash
python presentation.py   # → http://127.0.0.1:8050
# 7 slides · navigate with ← → arrow keys
# Cover → About → The Question → The Challenge → Integrity → Results → Opportunity
```

---

## Dataset

- **Location:** `data/raw/settles.acl16.learning_traces.13m.csv` (1.2 GB, git-ignored)
- **Source:** Harvard Dataverse, DOI `10.7910/DVN/N8XJME`
- **Re-download:** `curl -L "https://dataverse.harvard.edu/api/access/datafile/3091087" | gunzip > data/raw/settles.acl16.learning_traces.13m.csv`

---

## Known Limitations

1. **Label leakage (critical):** ~83% of the model's discriminative power comes from
   how many active days a user has, not their behavioral patterns. The churn label is
   partially circular with the zero-padding in the feature sequences. AUC figures are
   inflated by ~0.15. See *Leakage Audit* above.
2. **12-day window cannot define churn:** A 7-day silence in a 12-day observation window
   is not disengagement — it's "skipped a week." A proper churn task requires months of
   history. The time-based split returning 0% test churn is the clearest evidence of this.
3. **Dataset scope:** The Half-Life Regression dataset was built for spaced-repetition
   research. It is reusable for next-day recall prediction (its intended task), not churn.
4. **LSTM v1 did not converge:** Val loss 1.073→1.065 over 16 epochs — caused by
   hardcoded `pos_weight=13`, high LR, and no input normalisation. Fixed in v2:
   dynamic pos_weight (0.33), LR 5e-4, gradient clipping, StandardScaler. LSTM
   trains properly and leads on AUC (0.699).
5. **No session reconstruction:** Timestamps are word-event level. Sessions are
   approximated by grouping by date (daily granularity), not by 30-minute proximity
   windows. Intra-day session count is captured via `daily_sessions`.
