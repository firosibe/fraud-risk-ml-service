# Fraud Risk ML Service

An end-to-end machine learning and ML engineering service for detecting payment fraud on the **IEEE-CIS Fraud Detection** dataset (590,540 transactions left-joined to 144,233 identity records).

Built with **DuckDB** for point-in-time SQL feature engineering, **scikit-learn + LightGBM** for leak-free modelling and isotonic probability calibration, **MLflow** for experiment tracking, **SHAP** for explainability, **Evidently AI** for temporal drift monitoring, and **FastAPI + Pydantic v2** for real-time inference.

---

## Architecture

1. **Point-in-Time Feature Engineering (`sql/build_features.sql`)**: DuckDB window functions compute trailing 24-hour transaction velocity, trailing 24-hour spend, and expanding historical average spend per cardholder (`RANGE BETWEEN 86400 PRECEDING AND 1 PRECEDING`) to guarantee zero future data leakage.
2. **Leak-Free Modelling & Calibration (`src/train.py`)**: Strict chronological 70% / 15% / 15% train/validation/test split ordered by `TransactionDT`. Compares a Logistic Regression baseline against a LightGBM classifier wrapped in isotonic probability calibration (`CalibratedClassifierCV`).
3. **Cost-Weighted Decision Threshold**: Optimises the decision threshold on the validation set to minimise expected dollar loss (False Negative = full `TransactionAmt`; False Positive = $15 operational/friction cost) rather than raw ROC-AUC.
4. **Drift Monitoring (`src/drift_report.py`)**: Evidently AI `DataDriftPreset` comparing the earliest 20% of transactions against the latest 20%.
5. **Inference Service (`app/main.py`)**: FastAPI service with `/health` and `/predict` endpoints and Pydantic v2 input validation.

---

## Model Performance (Holdout Test Set)

| Model | Validation / Test ROC-AUC | Test PR-AUC | Decision Threshold | Expected Test Dollar Loss |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | 0.7407 (Val) | - | 0.50 | - |
| **LightGBM (Calibrated, Default 0.50)** | 0.7970 (Test) | 0.1769 | 0.50 | $464,529.05 |
| **LightGBM (Calibrated, Cost-Optimised)** | **0.7970 (Test)** | **0.1769** | **0.09** | **$402,088.58** |

Optimising the threshold for expected dollar loss (`0.09` vs `0.50`) reduced holdout dollar loss by **$62,440.47 (-13.4%)**.

### Global Explainability (SHAP)

![SHAP Summary Plot](reports/shap_summary.png)

---

## Error & Slice Analysis

### By Transaction Amount

| amt_bucket | count | fraud_rate | precision | recall | missed_fraud_$ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| <$50 | 29,855 | 0.0421 | 0.1681 | 0.5855 | $14,614.90 |
| $50-$200 | 44,809 | 0.0280 | 0.1627 | 0.4530 | $68,907.10 |
| $200-$500 | 10,340 | 0.0366 | 0.1300 | 0.4683 | $60,729.70 |
| >$500 | 3,577 | 0.0542 | 0.1378 | 0.2835 | $136,412.00 |

### By Identity Coverage

| has_identity | count | fraud_rate | precision | recall | missed_fraud_$ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 0 (Missing) | 69,913 | 0.0189 | 0.1044 | 0.2227 | $245,167.00 |
| 1 (Present) | 18,668 | 0.0944 | 0.1822 | 0.7045 | $35,496.60 |

### Key Takeaways & Limitations
* **High-value transactions (`>$500`)**: Represent just 4.0% of test volume but account for **$136,412** (nearly half of all missed fraud dollars) due to low recall (`28.35%`). A production iteration should use an amount-dependent decision rule (`p * TransactionAmt > fp_cost`) rather than a single global threshold.
* **Missing identity coverage (`has_identity = 0`)**: Model recall is `70.45%` when identity records exist, but drops to `22.27%` when absent - leaving **$245,167** in missed fraud. Adding stronger card/address velocity features and email-domain risk aggregations would specifically target this slice.

---

## Quickstart

```bash
# 1. Install dependencies
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Place IEEE-CIS train_transaction.csv and train_identity.csv in data/raw/

# 3. Run point-in-time feature engineering, training, drift report, and slice analysis
python src/run_sql.py
python src/train.py
python src/drift_report.py
python src/error_analysis.py

# 4. Serve the API locally
uvicorn app.main:app --reload --port 8000