# Duolingo Learner Churn Prediction
## LSTM-Based Sequential Modeling of Language Learning Dropout

---

## Project Goal

Predict which Duolingo learners are about to give up — before they actually do.

Using sequential behavioral data (accuracy trends, session gaps, vocabulary struggle signals),
an LSTM model flags at-risk users in advance so the platform can intervene with targeted
retention actions (streak freezes, easier lessons, motivational nudges).

---

## Dataset

**Name:** Duolingo Half-Life Regression Dataset
**Download:** `git clone https://github.com/duolingo/halflife-regression`
**Scale:** ~13 million student learning traces
**License:** Research use

### Raw Columns

| Column | Description |
|---|---|
| `user_id` | Anonymized learner ID |
| `timestamp` | UNIX timestamp of the practice session |
| `delta` | Seconds since last practice of this word |
| `p_recall` | Proportion of correct recalls in this session |
| `history_seen` | Cumulative times user has seen this word |
| `history_correct` | Cumulative correct answers for this word |
| `session_seen` | Times word appeared in this session |
| `session_correct` | Correct answers for this word in this session |
| `lexeme_string` | The word being practiced |
| `learning_language` | Language being learned |
| `ui_language` | User's native language (interface) |

---

## Churn Label Definition

> A user is **churned = 1** if no practice session is recorded for **21+ days**
> after their last observed session within the dataset window.

### Label Engineering Logic

```python
for each user:
    last_session = max(timestamp)
    if (dataset_end_date - last_session) > 21 days AND no activity in final window:
        churn = 1
    else:
        churn = 0
```

**Critical:** Cut off label generation at least 21 days before the last timestamp
in the dataset to avoid end-of-data false positives (users who look churned
simply because the dataset ends).

---

## Data Pipeline

### Step 1 — Load & Parse
- Load `data/settles.acl16.learning_traces.13m.csv`
- Parse `timestamp` from UNIX to datetime
- Sort by `user_id`, `timestamp`

### Step 2 — Daily Aggregation
Aggregate raw word-level records into **daily user sessions**:

```
group by: user_id, date
```

### Step 3 — Feature Engineering (per day per user)

| Feature | Derivation |
|---|---|
| `daily_sessions` | Count of records that day |
| `mean_p_recall` | Mean recall rate |
| `unique_words_practiced` | Count distinct `lexeme_string` |
| `mean_delta` | Mean gap (seconds) since last seeing each word |
| `accuracy_trend` | Rolling 3-day delta of `mean_p_recall` |
| `session_gap_days` | Days since user's previous active day |
| `history_correct_ratio` | `history_correct / history_seen` (long-term mastery) |
| `struggling_word_count` | Count of words where `p_recall < 0.5` |

### Step 4 — Sliding Window Construction

```
Window size:  14 days (daily timesteps)
Horizon:      21 days (churn prediction target)

X shape: (num_samples, timesteps=14, features=8)
y shape: (num_samples,)   ← binary churn label
```

Each sample = one user's 14-day behavioral sequence.
Label = whether that user churned in the following 21 days.

### Step 5 — Train / Test Split

**Time-based split only** — no random shuffling.

```
Train: all sessions from t_start → t_cutoff
Test:  all sessions from t_cutoff → t_end
```

Typical split: 80% train / 20% test by time.
Do NOT use random user-level split — it leaks future session data into training.

### Step 6 — Normalization

Apply `StandardScaler` fit on train set only. Transform both train and test.

---

## Model Architecture

### LSTM Binary Classifier

```
Input layer:    (batch, timesteps=14, features=8)
LSTM layer:     64 hidden units, return_sequences=False
Dropout:        0.3
Dense layer:    32 units, ReLU activation
Output layer:   1 unit, Sigmoid activation → churn probability ∈ [0, 1]
```

### Loss Function

**Binary Cross-Entropy**

Suitable for binary churn classification. Outputs probability of churn
within the 21-day horizon.

### Class Imbalance Handling

Most users in any window are NOT churned. Use one of:
- `class_weight` dict in `model.fit()` — recommended first approach
- Focal Loss — if class imbalance is severe (>10:1 ratio)

Check imbalance ratio before training and document it.

---

## Evaluation Metrics

| Metric | Role | Rationale |
|---|---|---|
| **Recall (churn class)** | **Primary** | Missing a churner (FN) costs more than a false alarm |
| **F1 Score** | Secondary | Balances precision/recall under class imbalance |
| **ROC-AUC** | Secondary | Threshold-independent ranking quality |
| **Precision** | Supporting | Controls intervention campaign cost |
| Accuracy | Informational only | Misleading under imbalance — do not optimize for this |

---

## Train / Test Comparison Table

| Metric | Train | Test | Interpretation |
|---|---|---|---|
| Loss | Lower | Higher | Generalization gap |
| Recall | High | Moderate–High | Sensitivity to churn detection |
| F1 | High | Moderate | Balanced performance |
| AUC | High | Stable | Ranking quality |

Flag overfitting if: Train Recall > 0.85 AND Test Recall < 0.65.

---

## Baseline Models

Both baselines use the same features, flattened or aggregated — no sequence structure.

| Model | Input Format | Purpose |
|---|---|---|
| Logistic Regression | Flattened 14×8 = 112 features | Simplest possible classifier |
| Random Forest | Per-user aggregated stats (mean, last value, trend) | Strong non-sequential baseline |
| **LSTM** | Full (14, 8) sequence | Sequential model under test |

If Random Forest matches LSTM: discuss whether sequence structure adds value.
This is a valid, interesting finding — not a failure.

---

## Business Output Layer

| Churn Probability | Segment | Recommended Action |
|---|---|---|
| 0.0 – 0.3 | Healthy | No action — do not spam engaged users |
| 0.3 – 0.6 | Slipping | Streak reminder, slightly easier lesson |
| 0.6 – 1.0 | About to quit | Streak freeze offer, difficulty reset, motivational message |

---

## Implementation Order

1. **Data download** — clone halflife-regression repo, locate CSV
2. **EDA** — distribution of session gaps, churn rate, user activity spans
3. **Label engineering** — build churn column, verify class balance
4. **Feature engineering** — daily aggregation + 8 features
5. **Sliding window** — build X and y tensors
6. **Train/test split** — time-based
7. **Baseline models** — LR and RF
8. **LSTM training** — with class weighting
9. **Evaluation** — all metrics on train and test
10. **Business output** — segment users by predicted probability

---

## Known Risks & Mitigations

| Risk | Mitigation |
|---|---|
| End-of-data churn false positives | Exclude last 21 days from label generation |
| Class imbalance | Use `class_weight` or Focal Loss |
| Users with < 14 days of data | Filter out or use zero-padding with masking layer |
| `history_correct / history_seen` division by zero | Add epsilon or fillna(0) |
| Scaler fitted on test data | Fit `StandardScaler` on train only |

---

## Future Enhancements

- Attention mechanism on LSTM hidden states (interpretability: which sessions drove the prediction)
- Per-language-track models (English vs Spanish vs French learners may churn differently)
- Early prediction variant: can you predict churn from day 3 alone?
- Deployment as a daily scoring pipeline

---

*Project spec finalized. Dataset confirmed downloadable. Architecture validated against data structure.*
