import duckdb
import pandas as pd

def run_velocity_query(df: pd.DataFrame) -> pd.DataFrame:
    con = duckdb.connect()
    con.register("tx", df)
    query = """
        SELECT
            TransactionID,
            COUNT(*) OVER (
                PARTITION BY card1
                ORDER BY TransactionDT
                RANGE BETWEEN 86400 PRECEDING AND 1 PRECEDING
            ) AS card1_tx_count_24h,
            COALESCE(SUM(TransactionAmt) OVER (
                PARTITION BY card1
                ORDER BY TransactionDT
                RANGE BETWEEN 86400 PRECEDING AND 1 PRECEDING
            ), 0.0) AS card1_spend_24h
        FROM tx
        ORDER BY TransactionDT ASC
    """
    return con.execute(query).df()

def test_no_future_leakage():
    base = pd.DataFrame({
        "TransactionID": [1, 2],
        "card1": [1001, 1001],
        "TransactionDT": [1000, 5000],
        "TransactionAmt": [50.0, 120.0],
    })
    with_future = pd.concat([
        base,
        pd.DataFrame({
            "TransactionID": [3],
            "card1": [1001],
            "TransactionDT": [9000],
            "TransactionAmt": [999.0],
        })
    ], ignore_index=True)

    res_base = run_velocity_query(base)
    res_future = run_velocity_query(with_future).iloc[:2]

    pd.testing.assert_frame_equal(res_base, res_future)
