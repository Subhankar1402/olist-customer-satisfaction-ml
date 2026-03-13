from __future__ import annotations

import argparse
from pathlib import Path

import duckdb


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_SQL_DIR = PROJECT_ROOT / "sql"
DEFAULT_DB_PATH = PROJECT_ROOT / "olist.duckdb"

RAW_TABLE_FILES = {
    "orders": "olist_orders_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "products": "olist_products_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
}

SQL_PIPELINE = [
    ("order_item_features", "create_order_features.sql"),
    ("product_features", "product_features.sql"),
    ("payment_features", "payment_features.sql"),
    ("delivery_features", "delivery_features.sql"),
    ("master_dataset", "master_dataset.sql"),
]


def _sql_path(path: Path) -> str:
    return path.resolve().as_posix().replace("'", "''")


def _load_sql(sql_dir: Path, filename: str) -> str:
    sql_path = sql_dir / filename
    if not sql_path.exists():
        raise FileNotFoundError(f"SQL file not found: {sql_path}")
    return sql_path.read_text(encoding="utf-8")


def register_raw_views(connection: duckdb.DuckDBPyConnection, data_dir: Path) -> None:
    for table_name, filename in RAW_TABLE_FILES.items():
        csv_path = data_dir / filename
        if not csv_path.exists():
            raise FileNotFoundError(f"Raw dataset not found: {csv_path}")

        connection.execute(
            f"""
            CREATE OR REPLACE VIEW {table_name} AS
            SELECT *
            FROM read_csv_auto('{_sql_path(csv_path)}', HEADER = TRUE);
            """
        )


def run_sql_pipeline(
    connection: duckdb.DuckDBPyConnection,
    sql_dir: Path,
) -> None:
    for target_table, sql_filename in SQL_PIPELINE:
        query = _load_sql(sql_dir, sql_filename).strip().rstrip(";")
        connection.execute(f"CREATE OR REPLACE TABLE {target_table} AS {query}")


def export_master_dataset(
    connection: duckdb.DuckDBPyConnection,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    connection.execute(
        f"""
        COPY master_dataset
        TO '{_sql_path(output_path)}'
        (FORMAT CSV, HEADER TRUE);
        """
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the SQL feature engineering pipeline with DuckDB."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing the raw Olist CSV files.",
    )
    parser.add_argument(
        "--sql-dir",
        type=Path,
        default=DEFAULT_SQL_DIR,
        help="Directory containing the SQL scripts.",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=DEFAULT_DB_PATH,
        help="DuckDB database file to create or reuse.",
    )
    parser.add_argument(
        "--export-csv",
        type=Path,
        help="Optional path to export the final master_dataset table as CSV.",
    )
    parser.add_argument(
        "--preview-rows",
        type=int,
        default=5,
        help="Number of rows to preview after the pipeline finishes.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    args.db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect(str(args.db_path))

    try:
        register_raw_views(connection, args.data_dir)
        run_sql_pipeline(connection, args.sql_dir)

        if args.export_csv:
            export_master_dataset(connection, args.export_csv)

        row_count = connection.execute(
            "SELECT COUNT(*) AS row_count FROM master_dataset"
        ).fetchone()[0]
        preview = connection.execute(
            f"SELECT * FROM master_dataset LIMIT {args.preview_rows}"
        ).fetchdf()

        print(f"Built master_dataset with {row_count} rows.")
        if args.export_csv:
            print(f"Exported CSV to {args.export_csv.resolve()}")
        print(preview.to_string(index=False))
    finally:
        connection.close()


if __name__ == "__main__":
    main()
