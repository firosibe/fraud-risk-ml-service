WITH joined AS (
    SELECT
        t.TransactionID,
        t.isFraud,
        t.TransactionDT,
        t.TransactionAmt,
        t.ProductCD,
        t.card1,
        t.card4,
        t.card6,
        t.addr1,
        t.P_emaildomain,
        i.DeviceType,
        CASE WHEN i.TransactionID IS NOT NULL THEN 1 ELSE 0 END AS has_identity
    FROM read_csv_auto('data/raw/train_transaction.csv') t
    LEFT JOIN read_csv_auto('data/raw/train_identity.csv') i
        ON t.TransactionID = i.TransactionID
)
SELECT
    *,
    COUNT(*) OVER (
        PARTITION BY card1
        ORDER BY TransactionDT
        RANGE BETWEEN 86400 PRECEDING AND 1 PRECEDING
    ) AS card1_tx_count_24h,

    COALESCE(SUM(TransactionAmt) OVER (
        PARTITION BY card1
        ORDER BY TransactionDT
        RANGE BETWEEN 86400 PRECEDING AND 1 PRECEDING
    ), 0.0) AS card1_spend_24h,

    COALESCE(AVG(TransactionAmt) OVER (
        PARTITION BY card1
        ORDER BY TransactionDT
        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
    ), TransactionAmt) AS card1_hist_avg_amt,

    TransactionAmt / NULLIF(
        COALESCE(AVG(TransactionAmt) OVER (
            PARTITION BY card1
            ORDER BY TransactionDT
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ), TransactionAmt), 0
    ) AS amt_to_hist_avg_ratio

FROM joined
ORDER BY TransactionDT ASC;
