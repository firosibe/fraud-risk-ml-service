import json
import joblib
import mlflow
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from lightgbm import LGBMClassifier

DATA_PATH = Path("data/processed/features.parquet")
MODEL_DIR = Path("models")
REPORTS_DIR = Path("reports")
FALSE_POSITIVE_COST = 15.0

NUM_FEATURES = [
    "TransactionAmt", "card1", "addr1", "has_identity",
    "card1_tx_count_1h", "card1_tx_count_24h", "card1_spend_24h",
    "card1_tx_count_7d", "card1_secs_since_last_tx", "addr1_tx_count_24h",
    "card1_hist_avg_amt", "amt_to_hist_avg_ratio",
    "C1", "C2", "C4", "C5", "C6", "C7", "C8", "C9", "C10", "C11", "C12", "C13", "C14",
    "D1", "D2", "D3", "D4", "D10", "D15"
]
CAT_FEATURES = ["ProductCD", "card4", "card6", "P_emaildomain", "DeviceType"]

def expected_dollar_loss(y_true, y_prob, amounts, threshold, fp_cost=FALSE_POSITIVE_COST):
    preds = (y_prob >= threshold).astype(int)
    fn_loss = amounts[(y_true == 1) & (preds == 0)].sum()
    fp_loss = ((y_true == 0) & (preds == 1)).sum() * fp_cost
    return float(fn_loss + fp_loss)

def expected_dollar_loss_dynamic(y_true, y_prob, amounts, fp_cost=FALSE_POSITIVE_COST):
    preds = ((y_prob * amounts) > fp_cost).astype(int)
    fn_loss = amounts[(y_true == 1) & (preds == 0)].sum()
    fp_loss = ((y_true == 0) & (preds == 1)).sum() * fp_cost
    return float(fn_loss + fp_loss)

def find_optimal_threshold(y_true, y_prob, amounts):
    thresholds = np.linspace(0.01, 0.90, 90)
    losses = [expected_dollar_loss(y_true, y_prob, amounts, t) for t in thresholds]
    best_idx = int(np.argmin(losses))
    return float(thresholds[best_idx]), float(losses[best_idx])

def build_preprocessor():
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=50, sparse_output=False))
    ])
    return ColumnTransformer([
        ("num", num_pipe, NUM_FEATURES),
        ("cat", cat_pipe, CAT_FEATURES)
    ])

def main():
    MODEL_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    df = pd.read_parquet(DATA_PATH).sort_values("TransactionDT").reset_index(drop=True)
    n = len(df)
    train_end, val_end = int(n * 0.70), int(n * 0.85)

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    X_train, y_train = train_df[NUM_FEATURES + CAT_FEATURES], train_df["isFraud"]
    X_val, y_val = val_df[NUM_FEATURES + CAT_FEATURES], val_df["isFraud"]
    X_test, y_test = test_df[NUM_FEATURES + CAT_FEATURES], test_df["isFraud"]

    mlflow.set_experiment("fraud-risk-ml-service")

    with mlflow.start_run(run_name="lgbm_v2_rich_features_dynamic"):
        lgbm_pipe = Pipeline([
            ("prep", build_preprocessor()),
            ("clf", LGBMClassifier(
                n_estimators=500,
                learning_rate=0.05,
                num_leaves=63,
                subsample_for_bin=100000,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            ))
        ])
        lgbm_pipe.fit(X_train, y_train)

        calibrated_model = CalibratedClassifierCV(FrozenEstimator(lgbm_pipe), method="isotonic")
        calibrated_model.fit(X_val, y_val)

        val_cal_probs = calibrated_model.predict_proba(X_val)[:, 1]
        best_thresh, _ = find_optimal_threshold(y_val.values, val_cal_probs, val_df["TransactionAmt"].values)

        test_probs = calibrated_model.predict_proba(X_test)[:, 1]
        test_amts = test_df["TransactionAmt"].values
        test_auc = roc_auc_score(y_test, test_probs)
        test_pr = average_precision_score(y_test, test_probs)
        test_brier = brier_score_loss(y_test, test_probs)

        naive_loss = expected_dollar_loss(y_test.values, test_probs, test_amts, 0.50)
        global_opt_loss = expected_dollar_loss(y_test.values, test_probs, test_amts, best_thresh)
        dynamic_loss = expected_dollar_loss_dynamic(y_test.values, test_probs, test_amts, FALSE_POSITIVE_COST)

        mlflow.log_params({"best_global_threshold": best_thresh, "fp_cost": FALSE_POSITIVE_COST, "decision_rule": "dynamic_ev"})
        mlflow.log_metrics({
            "test_roc_auc": test_auc,
            "test_pr_auc": test_pr,
            "test_brier": test_brier,
            "test_dollar_loss_050": naive_loss,
            "test_dollar_loss_global_opt": global_opt_loss,
            "test_dollar_loss_dynamic": dynamic_loss,
        })

        print(f"LightGBM v2 Test ROC-AUC: {test_auc:.4f} | PR-AUC: {test_pr:.4f}")
        print(f"Loss @ 0.50 threshold:       ${naive_loss:,.2f}")
        print(f"Loss @ {best_thresh:.2f} global threshold: ${global_opt_loss:,.2f}")
        print(f"Loss @ Dynamic EV rule:      ${dynamic_loss:,.2f}")

        sample_X = X_test.sample(2000, random_state=42)
        prep = lgbm_pipe.named_steps["prep"]
        clf = lgbm_pipe.named_steps["clf"]
        X_trans = prep.transform(sample_X)
        feature_names = prep.get_feature_names_out()

        explainer = shap.TreeExplainer(clf)
        shap_values = explainer.shap_values(X_trans)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]

        plt.figure(figsize=(10, 6))
        shap.summary_plot(shap_values, X_trans, feature_names=feature_names, show=False, max_display=15)
        plt.tight_layout()
        shap_path = REPORTS_DIR / "shap_summary.png"
        plt.savefig(shap_path, dpi=150)
        plt.close()
        mlflow.log_artifact(str(shap_path))

        joblib.dump(calibrated_model, MODEL_DIR / "fraud_model.joblib")
        with open(MODEL_DIR / "metadata.json", "w") as f:
            json.dump({
                "decision_rule": "expected_value",
                "fp_cost": FALSE_POSITIVE_COST,
                "global_threshold": best_thresh,
                "features": NUM_FEATURES + CAT_FEATURES
            }, f, indent=2)

        test_out = test_df.copy()
        test_out["pred_prob"] = test_probs
        test_out["pred_label"] = ((test_probs * test_amts) > FALSE_POSITIVE_COST).astype(int)
        test_out.to_parquet("data/processed/test_predictions.parquet", index=False)

if __name__ == "__main__":
    main()
