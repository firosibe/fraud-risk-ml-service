import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/processed/features.parquet")
REPORT_PATH = Path("reports/evidently_drift_report.html")

MONITORED_COLS = [
    "TransactionAmt", "card1_tx_count_24h", "card1_spend_24h",
    "amt_to_hist_avg_ratio", "ProductCD", "DeviceType", "has_identity"
]

def main():
    df = pd.read_parquet(DATA_PATH).sort_values("TransactionDT").reset_index(drop=True)
    n = len(df)
    early_window = df.iloc[: int(n * 0.20)][MONITORED_COLS]
    late_window = df.iloc[int(n * 0.80) :][MONITORED_COLS]

    try:
        # Evidently v0.7+ API
        from evidently import Report
        from evidently.presets import DataDriftPreset

        report = Report([DataDriftPreset()])
        result = report.run(late_window, early_window)
        result.save_html(str(REPORT_PATH))
    except ImportError:
        # Evidently v0.4 - v0.6 API
        from evidently.report import Report
        from evidently.metric_preset import DataDriftPreset

        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=early_window, current_data=late_window)
        report.save_html(str(REPORT_PATH))

    print(f"Saved Evidently drift report to {REPORT_PATH}")

if __name__ == "__main__":
    main()
