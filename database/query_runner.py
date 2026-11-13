"""Run named analytical SQL queries against the validated SQLite table."""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import pandas as pd

from config import DATABASE_DIR

QUERY_FILE = DATABASE_DIR / "queries.sql"
_QUERY_MARKER = re.compile(r"^\s*--\s*query:\s*([a-z][a-z0-9_]*)\s*$", re.MULTILINE)


def run_analysis_queries(
    connection: sqlite3.Connection,
    query_file: str | Path = QUERY_FILE,
) -> dict[str, pd.DataFrame]:
    """Return one DataFrame per named SELECT query in ``queries.sql``."""
    sql_text = Path(query_file).read_text(encoding="utf-8")
    markers = list(_QUERY_MARKER.finditer(sql_text))
    if not markers:
        raise ValueError(f"No named queries found in {query_file}.")

    results: dict[str, pd.DataFrame] = {}
    for index, marker in enumerate(markers):
        name = marker.group(1)
        end = markers[index + 1].start() if index + 1 < len(markers) else len(sql_text)
        statement = sql_text[marker.end():end].strip()
        if not statement:
            raise ValueError(f"Query '{name}' is empty.")
        if name in results:
            raise ValueError(f"Duplicate query name: {name}.")
        cursor = connection.execute(statement)
        results[name] = pd.DataFrame.from_records(
            cursor.fetchall(), columns=[column[0] for column in cursor.description or ()]
        )
    return results
