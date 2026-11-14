"""Builds the SQLite database from the CSV files (run once)."""
import sqlite3
import pandas as pd
from .config import DATA_DIR, DB_PATH, TABLES

# Indexes make lookups by ID instant, even on the 600k-row documents table.
INDEXES = [
    ("claims", "claim_id"), ("claims", "customer_id"), ("claims", "policy_id"),
    ("policies", "policy_id"), ("policies", "customer_id"),
    ("customers", "customer_id"),
    ("claim_documents", "claim_id"),
    ("hospitals", "hospital_id"),
    ("customer_interactions", "customer_id"), ("customer_interactions", "claim_id"),
]


def build_database(force: bool = False) -> None:
    if DB_PATH.exists() and not force:
        print(f"{DB_PATH.name} already exists. Use --force to rebuild.")
        return
    DB_PATH.unlink(missing_ok=True)
    con = sqlite3.connect(DB_PATH)
    for table, filename in TABLES.items():
        df = pd.read_csv(DATA_DIR / filename)
        df.to_sql(table, con, index=False)
        print(f"loaded {table:<24} {len(df):>8,} rows")
    for table, col in INDEXES:
        con.execute(f"CREATE INDEX idx_{table}_{col} ON {table}({col})")
    con.commit()
    con.close()
    print("database ready:", DB_PATH)


def get_connection() -> sqlite3.Connection:
    """Read-only connection: the assistant can never modify data."""
    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con
