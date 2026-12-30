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
    -- 1-hour cardholder velocity (RANGE takes a single arithmetic ORDER BY key)
    CASE WHEN card1 IS NULL THEN NULL ELSE
        COUNT(*) OVER (
            PARTITION BY card1
            ORDER BY TransactionDT
            RANGE BETWEEN 3600 PRECEDING AND 1 PRECEDING
        )
    END AS card1_tx_count_1h,

    -- 24-hour cardholder velocity & spend
    CASE WHEN card1 IS NULL THEN NULL ELSE
        COUNT(*) OVER (
            PARTITION BY card1
            ORDER BY TransactionDT
            RANGE BETWEEN 86400 PRECEDING AND 1 PRECEDING
        )
    END AS card1_tx_count_24h,

    CASE WHEN card1 IS NULL THEN NULL ELSE
        COALESCE(SUM(TransactionAmt) OVER (
            PARTITION BY card1
            ORDER BY TransactionDT
            RANGE BETWEEN 86400 PRECEDING AND 1 PRECEDING
        ), 0.0)
    END AS card1_spend_24h,

    -- 7-day cardholder velocity
    CASE WHEN card1 IS NULL THEN NULL ELSE
        COUNT(*) OVER (
            PARTITION BY card1
            ORDER BY TransactionDT
            RANGE BETWEEN 604800 PRECEDING AND 1 PRECEDING
        )
    END AS card1_tx_count_7d,

    -- Seconds since cardholder's previous transaction (deterministic tie-breaker)
    CASE WHEN card1 IS NULL THEN -1 ELSE
        COALESCE(
            TransactionDT - LAG(TransactionDT) OVER (
                PARTITION BY card1
                ORDER BY TransactionDT, TransactionID
            ), -1
        )
    END AS card1_secs_since_last_tx,

    -- 24-hour address velocity (NULL addr1 guarded so missing keys are not pooled)
    CASE WHEN addr1 IS NULL THEN NULL ELSE
        COUNT(*) OVER (
            PARTITION BY addr1
            ORDER BY TransactionDT
            RANGE BETWEEN 86400 PRECEDING AND 1 PRECEDING
        )
    END AS addr1_tx_count_24h,

    -- Expanding historical average spend (deterministic tie-breaker)
    CASE WHEN card1 IS NULL THEN TransactionAmt ELSE
        COALESCE(AVG(TransactionAmt) OVER (
            PARTITION BY card1
            ORDER BY TransactionDT, TransactionID
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ), TransactionAmt)
    END AS card1_hist_avg_amt,

    -- Ratio of current amount to historical average
    TransactionAmt / NULLIF(
        CASE WHEN card1 IS NULL THEN TransactionAmt ELSE
            COALESCE(AVG(TransactionAmt) OVER (
                PARTITION BY card1
                ORDER BY TransactionDT, TransactionID
                ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
            ), TransactionAmt)
        END, 0
    ) AS amt_to_hist_avg_ratio

FROM joined
ORDER BY TransactionDT ASC, TransactionID ASC;
