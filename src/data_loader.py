"""Data loading, normalization, and relational SQLite database ingestion.

Splits the flat raw Telco Customer Churn dataset into normalized relational tables
(customers, subscriptions, transactions) and provides database query helpers.
"""

import sqlite3
from pathlib import Path
from typing import Optional, Union

import pandas as pd

from src.config import (
    DB_PATH,
    RAW_CSV_FALLBACK_PATH,
    RAW_CSV_PATH,
    SQL_DIR,
)


def get_raw_csv_path() -> Path:
    """Return the active raw CSV path, with fallback if necessary.

    Returns:
        Path: Path to the raw Telco customer churn CSV.

    Raises:
        FileNotFoundError: If neither primary nor fallback CSV exists.
    """
    if RAW_CSV_PATH.exists():
        return RAW_CSV_PATH
    if RAW_CSV_FALLBACK_PATH.exists():
        return RAW_CSV_FALLBACK_PATH
    raise FileNotFoundError(
        f"Raw data file not found at {RAW_CSV_PATH} or {RAW_CSV_FALLBACK_PATH}."
    )


def load_raw_data() -> pd.DataFrame:
    """Load the raw Telco churn CSV as a pandas DataFrame.

    Returns:
        pd.DataFrame: Unmodified raw dataset.
    """
    csv_path = get_raw_csv_path()
    # Read TotalCharges strictly as string/object to preserve blank strings as raw
    df = pd.read_csv(csv_path, dtype={"TotalCharges": str})
    return df


def get_db_connection(db_path: Optional[Union[str, Path]] = None) -> sqlite3.Connection:
    """Create and return a SQLite database connection with foreign keys enabled.

    Args:
        db_path: Path to SQLite database file. Defaults to DB_PATH in config.

    Returns:
        sqlite3.Connection: Connected database instance.
    """
    target_path = Path(db_path) if db_path else DB_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target_path))
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_database_schema(conn: sqlite3.Connection) -> None:
    """Execute schema DDL script (01_schema.sql) on the database.

    Args:
        conn: Active sqlite3 connection.
    """
    schema_file = SQL_DIR / "01_schema.sql"
    if not schema_file.exists():
        raise FileNotFoundError(f"Schema file not found at {schema_file}")

    with open(schema_file, "r", encoding="utf-8") as f:
        schema_sql = f.read()

    with conn:
        conn.executescript(schema_sql)


def build_sqlite_database(
    db_path: Optional[Union[str, Path]] = None, verbose: bool = True
) -> None:
    """Load raw CSV data, normalize into relational tables, and populate SQLite database.

    Tables generated:
    1. customers: Demographic profile (customer_id, gender, senior_citizen, partner, dependents)
    2. subscriptions: Contract & product services (customer_id, tenure_months, phone_service, etc.)
    3. transactions: Payment & charge summary (customer_id, paperless_billing, payment_method, etc.)

    Args:
        db_path: Destination SQLite file path. Defaults to DB_PATH.
        verbose: Whether to print loading progress.
    """
    df_raw = load_raw_data()
    conn = get_db_connection(db_path)

    if verbose:
        print(f"Loaded raw dataset with {len(df_raw):,} records and {df_raw.shape[1]} columns.")
        print("Initializing relational schema...")

    init_database_schema(conn)

    # 1. Normalize Demographics -> customers
    df_customers = pd.DataFrame(
        {
            "customer_id": df_raw["customerID"],
            "gender": df_raw["gender"],
            "senior_citizen": df_raw["SeniorCitizen"].astype(int),
            "partner": df_raw["Partner"],
            "dependents": df_raw["Dependents"],
        }
    )

    # 2. Normalize Services & Contracts -> subscriptions
    df_subscriptions = pd.DataFrame(
        {
            "customer_id": df_raw["customerID"],
            "tenure_months": df_raw["tenure"].astype(int),
            "phone_service": df_raw["PhoneService"],
            "multiple_lines": df_raw["MultipleLines"],
            "internet_service": df_raw["InternetService"],
            "online_security": df_raw["OnlineSecurity"],
            "online_backup": df_raw["OnlineBackup"],
            "device_protection": df_raw["DeviceProtection"],
            "tech_support": df_raw["TechSupport"],
            "streaming_tv": df_raw["StreamingTV"],
            "streaming_movies": df_raw["StreamingMovies"],
            "contract_type": df_raw["Contract"],
            "churn": df_raw["Churn"],
        }
    )

    # 3. Normalize Billing & Charges -> transactions
    df_transactions = pd.DataFrame(
        {
            "customer_id": df_raw["customerID"],
            "paperless_billing": df_raw["PaperlessBilling"],
            "payment_method": df_raw["PaymentMethod"],
            "monthly_charges": df_raw["MonthlyCharges"].astype(float),
            "total_charges": df_raw["TotalCharges"],  # Raw strings preserved
        }
    )

    # Ingest into SQLite
    with conn:
        df_customers.to_sql("customers", conn, if_exists="append", index=False)
        df_subscriptions.to_sql("subscriptions", conn, if_exists="append", index=False)
        df_transactions.to_sql("transactions", conn, if_exists="append", index=False)

    if verbose:
        c_count = conn.execute("SELECT COUNT(*) FROM customers;").fetchone()[0]
        s_count = conn.execute("SELECT COUNT(*) FROM subscriptions;").fetchone()[0]
        t_count = conn.execute("SELECT COUNT(*) FROM transactions;").fetchone()[0]
        print(f"Ingested {c_count:,} records into 'customers' table.")
        print(f"Ingested {s_count:,} records into 'subscriptions' table.")
        print(f"Ingested {t_count:,} records into 'transactions' table.")
        print(f"Database successfully created at: {db_path or DB_PATH}")

    conn.close()


def query_database(query: str, params: tuple = (), db_path: Optional[Union[str, Path]] = None) -> pd.DataFrame:
    """Execute a read-only SQL query on the SQLite database and return results as a DataFrame.

    Args:
        query: SQL SELECT query string.
        params: Parameter tuple for parameterized query.
        db_path: Path to database file. Defaults to DB_PATH.

    Returns:
        pd.DataFrame: Query result dataset.
    """
    conn = get_db_connection(db_path)
    try:
        df_result = pd.read_sql_query(query, conn, params=params)
    finally:
        conn.close()
    return df_result


def get_unified_customer_data(db_path: Optional[Union[str, Path]] = None) -> pd.DataFrame:
    """Rejoin normalized tables into a unified analytical customer DataFrame.

    Args:
        db_path: Path to database file. Defaults to DB_PATH.

    Returns:
        pd.DataFrame: Unified customer records across demographics, subscriptions, and transactions.
    """
    query = """
    SELECT
        c.customer_id,
        c.gender,
        c.senior_citizen,
        c.partner,
        c.dependents,
        s.tenure_months,
        s.phone_service,
        s.multiple_lines,
        s.internet_service,
        s.online_security,
        s.online_backup,
        s.device_protection,
        s.tech_support,
        s.streaming_tv,
        s.streaming_movies,
        s.contract_type,
        s.churn,
        t.paperless_billing,
        t.payment_method,
        t.monthly_charges,
        t.total_charges
    FROM customers c
    JOIN subscriptions s ON c.customer_id = s.customer_id
    JOIN transactions t ON c.customer_id = t.customer_id;
    """
    return query_database(query, db_path=db_path)


if __name__ == "__main__":
    build_sqlite_database()

