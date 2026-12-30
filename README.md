# Fraud Risk ML Service

An end-to-end machine learning and ML engineering service for detecting payment fraud on the **IEEE-CIS Fraud Detection** dataset (590,540 transactions left-joined to 144,233 identity records).

Built with **DuckDB** for point-in-time SQL feature engineering, **scikit-learn + LightGBM** for leak-free modelling and isotonic probability calibration, **MLflow** for experiment tracking, **SHAP** for explainability, **Evidently AI** for temporal drift monitoring, **FastAPI + Pydantic v2** for real-time inference, and **pytest + GitHub Actions** for automated testing and Docker build verification.

---

## Architecture

1. **Point-in-Time Feature Engineering (`sql/build_features.sql`)**: DuckDB window functions compute trailing 1-hour, 24-hour, and 7-day transaction velocity, trailing 24-hour spend, time since previous transaction, address-level 24-hour velocity, and expanding historical average spend per cardholder (`RANGE BETWEEN ... PRECEDING AND 1 PRECEDING`) alongside selected `C` and `D` signals to prevent future data leakage.
2. **Leak-Free Modelling & Calibration (`src/train.py`)**: Strict chronological 70% / 15% / 15% train/validation/test split ordered by `TransactionDT`. Compares a Logistic Regression baseline against LightGBM wrapped in isotonic probability calibration (`CalibratedClassifierCV` with `FrozenEstimator`).
3. **Amount-Dependent Expected-Value Decision Rule**: Replaces a single global threshold with a dynamic rule that flags a transaction when expected fraud loss exceeds the $15 review/friction cost:
   $$\text{fraud\_probability} \times \text{TransactionAmt} > \$15$$
   (For example, a $1,000 transaction is flagged above 1.5% risk, whereas a $30 transaction requires over 50% risk.)
4. **Drift Monitoring (`src/drift_report.py`)**: Evidently AI `DataDriftPreset` comparing the earliest 20% of transactions against the latest 20%.
5. **Inference Service (`app/main.py`)**: FastAPI service with `/health` and `/predict` endpoints, Pydantic v2 validation, and expected-loss output.
6. **Testing & CI (`tests/`, `.github/workflows/ci.yml`)**: Automated `pytest` checks for API schema validation and SQL future-leakage prevention, plus a GitHub Actions Docker build verification step.

---

## Iteration & Performance Progression (Holdout Test Set)

| Iteration | Validation / Test ROC-AUC | Test PR-AUC | Decision Rule | Expected Test Dollar Loss |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline, 13 features) | 0.7407 (Val) | - | Global 0.50 | - |
| LightGBM v1 (13 features) | 0.7970 (Test) | 0.1769 | Global 0.50 | $464,529.05 |
| LightGBM v1 (13 features) | 0.7970 (Test) | 0.1769 | Global 0.09 (Cost-Opt) | $402,088.58 |
| LightGBM v1 (13 features, re-run) | 0.7969 (Test) | 0.1808 | Dynamic EV (`p * amt > $15`) | $278,467.57 |
| LightGBM v2 (Richer DuckDB + `C`/`D` features) | 0.8891 (Test) | 0.4607 | Global 0.50 | $382,627.12 |
| LightGBM v2 (Richer DuckDB + `C`/`D` features) | 0.8891 (Test) | 0.4607 | Global 0.07 (Cost-Opt) | $280,097.10 |
| **LightGBM v2 (Final)** | **0.8891 (Test)** | **0.4607** | **Dynamic EV (`p * amt > $15`)** | **$200,834.75** |

Combining the richer DuckDB + `C`/`D` features with the dynamic EV rule lifted test ROC-AUC from `0.7970` to `0.8891`, more than doubled PR-AUC (`0.1769` to `0.4607`), and cut total holdout dollar loss by **$263,694.30 (-56.8%)** compared to the initial v1 default baseline (`$464,529.05`). Within v2 alone, switching from a global `0.07` threshold (`$280,097.10`) to the dynamic EV rule saved **$79,262.35 (-28.3%)**.

### Global Explainability (SHAP)

![SHAP Summary Plot](reports/shap_summary.png)

---

## Error & Slice Analysis (v2 Final - Dynamic EV Rule)

### By Transaction Amount

| amt_bucket | count | fraud_rate | precision | recall | missed_fraud_$ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| <$50 | 29,855 | 0.0421 | 0.7472 | 0.2657 | $23,638.30 |
| $50-$200 | 44,809 | 0.0280 | 0.3034 | 0.4553 | $64,807.50 |
| $200-$500 | 10,340 | 0.0366 | 0.1417 | 0.7275 | $28,248.20 |
| >$500 | 3,577 | 0.0542 | 0.0964 | 0.9227 | $12,635.70 |

### By Identity Coverage

| has_identity | count | fraud_rate | precision | recall | missed_fraud_$ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 0 (Missing) | 69,913 | 0.0189 | 0.1003 | 0.3144 | $100,811.00 |
| 1 (Present) | 18,668 | 0.0944 | 0.4751 | 0.5355 | $28,518.70 |

### Key Takeaways & Trade-offs
* **High-value transactions (`>$500`)**: Represent ~4.0% of test volume. Moving from the v1 global threshold to v2 + the dynamic EV rule raised recall from `28.35%` to `92.27%` and reduced missed fraud dollars from `$136,412.00` to `$12,635.70`. The deliberate trade-off is lower precision (`0.0964`), because flagging moderate-risk high-value orders still beats absorbing large chargebacks against a $15 review cost.
* **Low-value transactions (`<$50`)**: Under the dynamic EV rule, low-value transactions require high risk probability before incurring a $15 review, lifting precision to `0.7472` while dropping recall to `0.2657` (missed fraud `$23,638.30`).
* **Missing identity coverage (`has_identity = 0`)**: Missed fraud dropped by more than half compared to v1 (`$245,167.00` down to `$100,811.00`), though this slice still accounts for the bulk of remaining missed fraud dollars because it lacks device/identity signals. Future improvements could incorporate `M` (match) columns, `V` feature groups, and email-domain risk encodings.

---

## Quickstart

```bash
# 1. Install dependencies
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install pytest httpx

# 2. Place IEEE-CIS train_transaction.csv and train_identity.csv in data/raw/

# 3. Run point-in-time feature engineering, training, drift report, and slice analysis
python src/run_sql.py
python src/train.py
python src/drift_report.py
python src/error_analysis.py

# 4. Run unit and leakage tests
python -m pytest tests/ -v

# 5. Serve the API locally
uvicorn app.main:app --reload --port 8000