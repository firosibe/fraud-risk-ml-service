import pandas as pd
from pathlib import Path
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset, DataSummaryPreset

DATA_PATH = Path("data/processed/features.parquet")
REPORT_PATH = Path("reports/evidently_drift_report.html")

NUM_COLS = [
    "TransactionAmt", "card1_tx_count_1h", "card1_tx_count_24h",
    "card1_spend_24h", "card1_tx_count_7d", "card1_secs_since_last_tx",
    "addr1_tx_count_24h", "amt_to_hist_avg_ratio", "C1", "C13", "D1", "D15"
]
CAT_COLS = ["ProductCD", "DeviceType", "has_identity"]

def main():
    df = pd.read_parquet(DATA_PATH).sort_values("TransactionDT").reset_index(drop=True)
    n = len(df)
    early_df = df.iloc[: int(n * 0.20)][NUM_COLS + CAT_COLS].copy()
    late_df = df.iloc[int(n * 0.80) :][NUM_COLS + CAT_COLS].copy()

    empty_cols = [c for c in NUM_COLS + CAT_COLS if early_df[c].isna().all() or late_df[c].isna().all()]
    if empty_cols:
        print(f"Dropping all-null columns: {empty_cols}")
        num_cols = [c for c in NUM_COLS if c not in empty_cols]
        cat_cols = [c for c in CAT_COLS if c not in empty_cols]
    else:
        num_cols, cat_cols = NUM_COLS, CAT_COLS

    definition = DataDefinition(numerical_columns=num_cols, categorical_columns=cat_cols)
    early_ds = Dataset.from_pandas(early_df[num_cols + cat_cols], data_definition=definition)
    late_ds = Dataset.from_pandas(late_df[num_cols + cat_cols], data_definition=definition)

    report = Report([DataDriftPreset(drift_share=0.5), DataSummaryPreset()])
    snapshot = report.run(current_data=late_ds, reference_data=early_ds)
    snapshot.save_html(str(REPORT_PATH))

    payload = snapshot.dict()
    print(f"Saved v2 drift report to {REPORT_PATH}")
    print("Top-level snapshot dict keys:", list(payload.keys()))

if __name__ == "__main__":
    main()
