# Fraud Risk ML Service

![CI](https://github.com/firosibe/fraud-risk-ml-service/actions/workflows/ci.yml/badge.svg?branch=main&event=push)

An end-to-end machine learning and ML engineering service for detecting payment fraud on the **IEEE-CIS Fraud Detection** dataset (590,540 transactions left-joined to 144,233 identity records).

Built with **DuckDB** for point-in-time SQL feature engineering, **scikit-learn + LightGBM** for leak-free modelling and isotonic probability calibration, **MLflow** for experiment tracking, **SHAP** for explainability, **Evidently AI (v0.7+)** for temporal drift and missingness monitoring, **FastAPI + Pydantic v2** for real-time inference, **Docker** for containerisation, and **pytest + GitHub Actions** for automated testing and build checks.

---

## Architecture

1. **Point-in-Time Feature Engineering (`sql/build_features.sql`)**: DuckDB window functions compute trailing 1-hour, 24-hour, and 7-day cardholder velocity, trailing 24-hour spend, seconds since previous transaction, 24-hour address velocity, and expanding historical average spend alongside selected count (`C1, C2, C4-C14`) and time-delta (`D1-D4, D10, D15`) signals.
   - `RANGE` frames use a single arithmetic `ORDER BY TransactionDT` expression ending at `1 PRECEDING` to prevent future and same-second peer leakage.
   - `ROWS` and `LAG` frames use `ORDER BY TransactionDT, TransactionID` for deterministic tie-breaking.
   - `card1` and `addr1` window expressions guard against `NULL` partition keys so missing values are not pooled together.
2. **Leak-Free Modelling & Calibration (`src/train.py`)**: Strict chronological 70% / 15% / 15% train/validation/test split ordered by `TransactionDT` (88,581 holdout test transactions). Compares a Logistic Regression baseline against LightGBM wrapped in isotonic probability calibration (`CalibratedClassifierCV` with `FrozenEstimator`, requiring `scikit-learn>=1.6.0`).
3. **Amount-Dependent Expected-Value Decision Rule**: Replaces a single global probability cutoff with a dynamic rule that flags a transaction whenever expected fraud loss exceeds the $15 false-positive (FP) review cost: `fraud_probability * TransactionAmt > $15` (equivalent to `p > 15 / TransactionAmt`). For example, a $1,000 transaction is flagged above 1.5% risk, whereas a $30 transaction requires over 50% risk.
4. **Drift & Missingness Monitoring (`src/drift_report.py`)**: Evidently v0.7+ `DataDriftPreset` paired with `DataSummaryPreset` comparing the earliest 20% of transactions against the latest 20%, with explicit `DataDefinition` typing so binary/categorical codes (`has_identity`) are not evaluated as continuous numbers and null-rate shifts are not silently dropped.
5. **Inference Service (`app/main.py`)**: FastAPI service exposing `/health` and `/predict` with Pydantic v2 schema validation, returning predicted fraud probability, expected dollar loss, effective threshold, and decision flag.
6. **Testing & CI (`tests/`, `.github/workflows/ci.yml`)**: Automated `pytest` checks covering API validation and SQL future-leakage invariance, an Evidently import smoke test (with `pandas<3.0.0`), deprecation-warning checks via `httpx2`, and a Docker image build verification step.

---

## Iteration & Performance Progression (Holdout Test Set)

| Iteration | ROC-AUC | PR-AUC | Decision Rule | Total Holdout Dollar Loss |
| :--- | :---: | :---: | :--- | :---: |
| Logistic Regression (Baseline, 13 features) | 0.7407 (Val) | - | Global 0.50 | - |
| LightGBM v1 (13 features) | 0.7970 (Test) | 0.1769 | Global 0.50 | $464,529.05 |
| LightGBM v1 (13 features) | 0.7970 (Test) | 0.1769 | Global 0.09 (Cost-Opt) | $402,088.58 |
| LightGBM v1 (13 features, re-run) | 0.7969 (Test) | 0.1808 | Dynamic EV (`p * amt > $15`) | $278,467.57 |
| LightGBM v2 (Latest DuckDB + `C`/`D` features) | 0.8867 (Test) | 0.4592 | Global 0.50 | $384,082.48 |
| LightGBM v2 (Latest DuckDB + `C`/`D` features) | 0.8867 (Test) | 0.4592 | Global 0.06 (Cost-Opt) | $298,204.15 |
| **LightGBM v2 (Final)** | **0.8867 (Test)** | **0.4592** | **Dynamic EV (`p * amt > $15`)** | **$211,418.46** |

*Total dollar loss equals missed-fraud dollars (`FN$`) plus false-alert review cost (`FP count * $15.00`). Compared to the initial v1 default baseline (`$464,529.05`), the final v2 dynamic EV model cuts total holdout loss by **$253,110.59 (-54.49%)**, by **$190,670.12 (-47.42%)** vs. v1 at 0.09 (`$402,088.58`), and by **$86,785.69 (-29.10%)** vs. v2 at the global 0.06 cutoff (`$298,204.15`).*

### Global Explainability (SHAP)

![SHAP Summary Plot](reports/shap_summary.png)

---

## Error, Cost & Slice Analysis (v2 Final - Dynamic EV Rule)

### Loss Reconciliation

Both slice tables cover all **88,581** holdout transactions and assume a uniform **$15.00** operational/friction cost per false positive:

- **v2 Final (Dynamic EV):** `$139,688.46` missed fraud (`FN$`, 66.07%) + `$71,730.00` review cost (`4,782` FPs at `$15.00`, 33.93%) = **`$211,418.46`** total loss.
- **v1 Cost-Opt (0.09):** `$280,663.70` missed fraud (`FN$`) + `$121,424.88` review cost (`8,095` implied FPs at `$15.00`) = **`$402,088.58`** total loss.

### By Transaction Amount

| amt_bucket   | count      | fraud_rate   | precision   | recall     | missed_fraud_$   | fp_count   | fp_cost_$      | total_loss_$    |
|:-------------|:-----------|:-------------|:------------|:-----------|:-----------------|:-----------|:---------------|:----------------|
| <$50         | 29,855     | 0.0421       | 0.7290      | 0.2761     | $23,407.39       | 129        | $1,935.00      | $25,342.39      |
| $50-$200     | 44,809     | 0.0280       | 0.3064      | 0.4601     | $64,499.01       | 1,306      | $19,590.00     | $84,089.01      |
| $200-$500    | 10,340     | 0.0366       | 0.1312      | 0.7196     | $30,653.78       | 1,801      | $27,015.00     | $57,668.78      |
| >$500        | 3,577      | 0.0542       | 0.0996      | 0.8814     | $21,128.28       | 1,546      | $23,190.00     | $44,318.28      |
| **TOTAL**    | **88,581** | **0.0348**   | **0.2223**  | **0.4434** | **$139,688.46**  | **4,782**  | **$71,730.00** | **$211,418.46** |

### By Identity Coverage

| has_identity   | count      | fraud_rate   | precision   | recall     | missed_fraud_$   | fp_count   | fp_cost_$      | total_loss_$    |
|:---------------|:-----------|:-------------|:------------|:-----------|:-----------------|:-----------|:---------------|:----------------|
| 0              | 69,913     | 0.0189       | 0.0990      | 0.3068     | $111,027.38      | 3,687      | $55,305.00     | $166,332.38     |
| 1              | 18,668     | 0.0944       | 0.4677      | 0.5457     | $28,661.08       | 1,095      | $16,425.00     | $45,086.08      |
| **TOTAL**      | **88,581** | **0.0348**   | **0.2223**  | **0.4434** | **$139,688.46**  | **4,782**  | **$71,730.00** | **$211,418.46** |

### Key Takeaways & Trade-offs
- **High-value tail (`>$500`):** Just 4.04% of holdout volume. Moving from v1 (global 0.09) to v2 (dynamic EV) raised recall from `28.35%` to `88.14%` and cut missed fraud from `$136,412.00` to `$21,128.28` (-84.51%). The trade-off is low precision (`0.0996`), so false-alert review spend (`$23,190.00`) exceeds remaining missed fraud on this slice.
- **Mid-value bulk (`$50-$200`):** Accounts for 50.59% of test volume and `$84,089.01` in total loss (`$64,499.01` missed fraud + `$19,590.00` review cost), making it the largest total-loss bucket.
- **Low-value slice (`<$50`):** Requires high risk scores before incurring a $15 review, lifting precision to `0.7290` while keeping recall at `0.2761`.
- **Missing identity (`has_identity = 0`):** Represents 78.93% of test traffic (`1.89%` fraud rate vs. `9.44%` when identity is present). Missed fraud changed from `$245,167.00` (v1) to `$111,027.38` (-54.71%), though this slice still drives 79.48% of remaining missed-fraud loss.

---

## Drift Monitoring

Generated locally via `src/drift_report.py` to `reports/evidently_drift_report.html` (comparing the earliest 20% vs. latest 20% of `TransactionDT` across v2 numeric and categorical features plus missing-value summaries).

---

## Methodology Notes & Limitations

- **Decision rule formulation:** The service implements `p * TransactionAmt > $15` (`p > 15 / TransactionAmt`). Under an exact Bayes-optimal rule where an FN costs `TransactionAmt` and an FP costs `$15`, the cutoff is `p > 15 / (TransactionAmt + 15)` (nearly identical at high amounts and slightly stricter at small amounts).
- **Calibration vs. threshold tuning:** Isotonic calibration and the comparison global cutoff (`0.06`) are fitted on the same validation split; final reported holdout loss is out-of-sample, and the dynamic EV rule tunes no threshold parameter.
- **Baseline comparability:** The Logistic Regression baseline logs validation ROC-AUC (`0.7407`) only, without holdout PR-AUC or dollar-loss evaluation.
- **Feature encoding & next steps:** `card1` and `addr1` are currently imputed and scaled as numeric features rather than categorically encoded. Incorporating `M` (match) columns, `V` feature groups, and out-of-fold email-domain risk encodings would further target the missing-identity slice.
- **Test scope & runtime versions:** `tests/test_sql_leakage.py` currently validates an inline copy of the window SQL rather than executing `sql/build_features.sql` directly. Local training ran on Python 3.14, while Docker and CI run Python 3.12.
- **Dependency guardrails:** `pandas` is pinned to `<3.0.0` due to an upstream Evidently import incompatibility with `pandas 3.1.0`, `scikit-learn` is pinned to `>=1.6.0` for `FrozenEstimator`, and `httpx2` is included in `requirements-dev.txt` to resolve `StarletteDeprecationWarning` in `TestClient`.

---

## Quickstart

```bash
# 1. Install dependencies
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dev.txt

# 2. Place IEEE-CIS train_transaction.csv and train_identity.csv in data/raw/

# 3. Run point-in-time feature engineering, training, drift report, and slice analysis
python src/run_sql.py
python src/train.py
python src/drift_report.py
python src/error_analysis.py

# 4. Run unit and leakage tests (with deprecation warning checks)
python -m pytest tests/ -v -W "error::DeprecationWarning:fastapi.testclient" -W "error:Using.*httpx.*starlette\.testclient"

# 5. Serve the API locally
uvicorn app.main:app --reload --port 8000

# 6. Or build and run via Docker
docker build -t fraud-risk-ml-service .
docker run -p 8000:8000 fraud-risk-ml-service
```

Check `http://127.0.0.1:8000/health` or `http://127.0.0.1:8000/docs` once the server is running.
