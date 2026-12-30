import pandas as pd
from sklearn.metrics import precision_score, recall_score

df = pd.read_parquet("data/processed/test_predictions.parquet")

df["amt_bucket"] = pd.cut(
    df["TransactionAmt"],
    bins=[0, 50, 200, 500, 100000],
    labels=["<$50", "$50-$200", "$200-$500", ">$500"]
)

def slice_report(group_col):
    rows = []
    for val, g in df.groupby(group_col, observed=False):
        if len(g) == 0:
            continue
        fn_dollars = g[(g["isFraud"] == 1) & (g["pred_label"] == 0)]["TransactionAmt"].sum()
        rows.append({
            group_col: str(val),
            "count": len(g),
            "fraud_rate": round(g["isFraud"].mean(), 4),
            "precision": round(precision_score(g["isFraud"], g["pred_label"], zero_division=0), 4),
            "recall": round(recall_score(g["isFraud"], g["pred_label"], zero_division=0), 4),
            "missed_fraud_$": round(fn_dollars, 2),
        })
    return pd.DataFrame(rows)

print("\n--- Slice by Transaction Amount ---")
print(slice_report("amt_bucket").to_markdown(index=False))

print("\n--- Slice by Identity Coverage ---")
print(slice_report("has_identity").to_markdown(index=False))
