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
        t.C1, t.C2, t.C4, t.C5, t.C6, t.C7, t.C8, t.C9, t.C10, t.C11, t.C12, t.C13, t.C14,
        t.D1, t.D2, t.D3, t.D4, t.D10, t.D15,
        i.DeviceType,
        CASE WHEN i.TransactionID IS NOT NULL THEN 1 ELSE 0 END AS has_identity
    FROM read_csv_auto('data/raw/train_transaction.csv') t
    LEFT JOIN read_csv_auto('data/raw/train_identity.csv') i
        ON t.TransactionID = i.TransactionID
)
SELECT
    *,
    -- 1-hour cardholder velocity
    COUNT(*) OVER (
        PARTITION BY card1
        ORDER BY TransactionDT
        RANGE BETWEEN 3600 PRECEDING AND 1 PRECEDING
    ) AS card1_tx_count_1h,

    -- 24-hour cardholder velocity & spend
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

    -- 7-day cardholder velocity
    COUNT(*) OVER (
        PARTITION BY card1
        ORDER BY TransactionDT
        RANGE BETWEEN 604800 PRECEDING AND 1 PRECEDING
    ) AS card1_tx_count_7d,

    -- Seconds since cardholder's previous transaction
    COALESCE(
        TransactionDT - LAG(TransactionDT) OVER (
            PARTITION BY card1
            ORDER BY TransactionDT
        ), -1
    ) AS card1_secs_since_last_tx,

    -- 24-hour address velocity (helps when identity records are missing)
    COUNT(*) OVER (
        PARTITION BY addr1
        ORDER BY TransactionDT
        RANGE BETWEEN 86400 PRECEDING AND 1 PRECEDING
    ) AS addr1_tx_count_24h,

    -- Expanding historical average spend
    COALESCE(AVG(TransactionAmt) OVER (
        PARTITION BY card1
        ORDER BY TransactionDT
        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
    ), TransactionAmt) AS card1_hist_avg_amt,

    -- Ratio of current amount to historical average
    TransactionAmt / NULLIF(
        COALESCE(AVG(TransactionAmt) OVER (
            PARTITION BY card1
            ORDER BY TransactionDT
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ), TransactionAmt), 0
    ) AS amt_to_hist_avg_ratio

FROM joined
ORDER BY TransactionDT ASC;
