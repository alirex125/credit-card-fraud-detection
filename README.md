# Credit Card Fraud Detection

End-to-end, leakage-free machine learning project for detecting fraudulent credit card transactions using **100% native `scikit-learn`** models on an extremely imbalanced dataset (`0.1667%` fraud).

## Project Structure

- `credit_card_fraud_detection.ipynb` — Complete executed Jupyter Notebook (Persian explanations, English code & plots)
- `REPORT.md` — Full project report, analysis, and conclusion (Persian)
- `REPORT.pdf` — Printable RTL Persian PDF version of the report
- `fraud_detection_pipeline.joblib` — Saved preprocessing + tuned model pipeline & optimal threshold
- `requirements.txt` — Python dependencies

> **Note:** The raw dataset (`creditcard.csv`, ~144 MB) exceeds GitHub's 100 MB file limit and is excluded via `.gitignore`. You can download it from [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place `creditcard.csv` in the repository root.

## Key Results

- **Dataset after deduplication:** `283,726` transactions (`1,081` exact duplicates removed), including **`473` fraud cases (`0.1667%`)**.
- **Train / Test split:** Stratified `80/20` (`226,980` train / `56,746` holdout test with `95` fraud cases).
- **Preprocessing:** `RobustScaler` on `Time` and `Amount`, passthrough on PCA features (`V1`–`V28`), wrapped inside a `ColumnTransformer` + `Pipeline` to prevent data leakage.

### 5-Fold Stratified Cross-Validation Benchmark

| Model | PR-AUC (Mean ± Std) | ROC-AUC | F1-Score | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Extra Trees** (`balanced_subsample`) | **`0.8403 ± 0.0342`** | **`0.9832`** | **`0.8499`** | `0.8801` | `0.8228` |
| **Random Forest** (`balanced_subsample`) | `0.8293 ± 0.0295` | `0.9605` | `0.8272` | **`0.9003`** | `0.7699` |
| **HistGradientBoosting** (`balanced`) | `0.7552 ± 0.0242` | `0.9780` | `0.5594` | `0.4248` | `0.8465` |
| **Logistic Regression** (`balanced`) | `0.7544 ± 0.0265` | `0.9815` | `0.1133` | `0.0604` | **`0.9179`** |

### Imbalance Handling (`HistGradientBoosting`)

- `class_weight='balanced'` (full data): **PR-AUC `0.7552`**, **F1 `0.5594`**
- `Undersampling (10:1)` inside training folds only: **PR-AUC `0.7722`**, **ROC-AUC `0.9818`**, **F1 `0.6041`**

### Tuned `HistGradientBoosting` & Holdout Test Evaluation

- **Hyperparameter tuning (`RandomizedSearchCV`, 3-fold CV):** Best CV PR-AUC **`0.8110`** (`class_weight=None`, `learning_rate=0.1`, `max_iter=150`, `max_depth=10`, `max_leaf_nodes=63`, `min_samples_leaf=20`, `l2_regularization=0.1`)
- **Out-of-Fold threshold optimization:** `PR-AUC = 0.7745`, optimal threshold `0.3090` (`F1 = 0.8331`)
- **Holdout Test (`56,746` rows, `95` fraud):**
  - **PR-AUC:** `0.6826` | **ROC-AUC:** `0.9185`
  - **At both `0.5000` and `0.3090`:** `63 / 95` fraud caught (`Recall = 66.32%`), only `7` false alarms (`Precision = 90.00%`, `F1 = 0.7636`)
- **Top features (`Permutation Importance` on PR-AUC):** `V14` (`0.3448`), `V10` (`0.1598`), `V4` (`0.0792`), `V7` (`0.0564`), `V18` (`0.0410`)

## How to Run

```bash
pip install -r requirements.txt
# Place creditcard.csv in this folder, then open:
jupyter notebook credit_card_fraud_detection.ipynb
```

See [REPORT.md](REPORT.md) or [REPORT.pdf](REPORT.pdf) for the detailed Persian report, business analysis of false positives vs. false negatives, limitations, and next steps.
