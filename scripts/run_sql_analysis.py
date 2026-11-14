"""Execute all analytical SQL queries in sql/03_churn_analysis.sql against the database.

Formats and prints the results of each query along with its analytical purpose
and executive business interpretation.
"""

import argparse
import re
import sys
from pathlib import Path

# Add project root to sys.path so src imports work cleanly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from src.config import DB_PATH, SQL_DIR
from src.data_loader import get_db_connection


def parse_sql_script(sql_path: Path):
    """Parse sql/03_churn_analysis.sql into distinct query blocks.

    Each block contains:
    - number (int)
    - title (str)
    - purpose (str)
    - sql (str)
    - interpretation (str)

    Args:
        sql_path: Path to SQL script.

    Returns:
        list of dicts containing parsed query blocks.
    """
    with open(sql_path, "r", encoding="utf-8") as f:
        text = f.read()

    sections = re.split(r"--\s*QUERY\s+(\d+):", text)
    queries = []

    for i in range(1, len(sections), 2):
        q_num = int(sections[i])
        q_body = sections[i + 1]
        title_line = q_body.strip().splitlines()[0].strip()

        # Extract purpose
        purpose_match = re.search(
            r"--\s*Purpose:\s*(.*?)(?=\n--|\nSELECT)", q_body, re.DOTALL | re.IGNORECASE
        )
        purpose = " ".join(purpose_match.group(1).split()) if purpose_match else ""

        # Extract SQL query
        sql_match = re.search(r"(SELECT[\s\S]*?;)", q_body, re.IGNORECASE)
        sql_text = sql_match.group(1).strip() if sql_match else ""

        # Extract Interpretation
        interp_match = re.search(r"/\*\s*([\s\S]*?)\*/", q_body)
        interp = interp_match.group(1).strip() if interp_match else ""

        if sql_text:
            queries.append(
                {
                    "number": q_num,
                    "title": title_line,
                    "purpose": purpose,
                    "sql": sql_text,
                    "interpretation": interp,
                }
            )

    return queries


def run_sql_analysis(db_path: Path = DB_PATH, sql_path: Path = None):
    """Execute all parsed SQL queries and print formatted reports.

    Args:
        db_path: Path to SQLite database file.
        sql_path: Path to SQL script. Defaults to sql/03_churn_analysis.sql.
    """
    if sql_path is None:
        sql_path = SQL_DIR / "03_churn_analysis.sql"

    if not db_path.exists():
        print(f"Error: Database file not found at {db_path}", file=sys.stderr)
        print(
            "Please run `python -m src.data_loader` first to create the database.",
            file=sys.stderr,
        )
        sys.exit(1)

    if not sql_path.exists():
        print(f"Error: SQL script not found at {sql_path}", file=sys.stderr)
        sys.exit(1)

    queries = parse_sql_script(sql_path)
    if not queries:
        print(f"Error: Failed to parse queries from {sql_path}", file=sys.stderr)
        sys.exit(1)

    print("=" * 80)
    print("CUSTOMER CHURN INTELLIGENCE & RETENTION SYSTEM")
    print("RELATIONAL SQL DIAGNOSTIC CHURN ANALYSIS REPORT")
    print(f"Target Database: {db_path}")
    print(f"Total Analytical Queries: {len(queries)}")
    print("=" * 80)
    print()

    conn = get_db_connection(db_path)

    try:
        for q in queries:
            print("-" * 80)
            print(f"QUERY {q['number']}: {q['title']}")
            if q["purpose"]:
                print(f"Objective: {q['purpose']}")
            print("-" * 80)

            # Execute query
            df = pd.read_sql_query(q["sql"], conn)

            print("\n[QUERY RESULTS]")
            print(df.to_string(index=False))
            print()

            if q["interpretation"]:
                print("[EXECUTIVE BUSINESS INTERPRETATION]")
                for line in q["interpretation"].splitlines():
                    clean_line = line.strip()
                    if clean_line:
                        print(f"  {clean_line}")
                print()

            print("=" * 80)
            print()

    finally:
        conn.close()

    print("SUCCESS: All 8 diagnostic SQL queries executed and reported.")


def main():
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(
        description="Run SQL churn diagnostic analysis against relational SQLite database."
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=DB_PATH,
        help="Path to SQLite database (default: data/processed/churn.db)",
    )
    parser.add_argument(
        "--sql-file",
        type=Path,
        default=SQL_DIR / "03_churn_analysis.sql",
        help="Path to churn analysis SQL file",
    )
    args = parser.parse_args()
    run_sql_analysis(db_path=args.db_path, sql_path=args.sql_file)


if __name__ == "__main__":
    main()
