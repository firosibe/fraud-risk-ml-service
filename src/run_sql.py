import duckdb
from pathlib import Path

def main():
    sql_path = Path("sql/build_features.sql")
    output_path = Path("data/processed/features.parquet")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    query = sql_path.read_text(encoding="utf-8-sig").strip().rstrip(";")
    print("Running DuckDB point-in-time feature engineering...")

    con = duckdb.connect()
    con.execute(f"COPY ({query}) TO '{output_path}' (FORMAT PARQUET)")
    con.close()

    print(f"Saved engineered features to {output_path}")

if __name__ == "__main__":
    main()
