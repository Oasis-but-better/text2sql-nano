"""Schema utilities for the Chinook SQLite database."""
import pathlib
import sqlite3

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_DB = REPO_ROOT / "data" / "chinook.sqlite"


def _connect(db_path: pathlib.Path | str | None = None) -> sqlite3.Connection:
    path = pathlib.Path(db_path) if db_path else DEFAULT_DB
    return sqlite3.connect(path)


def get_ddl(db_path=None) -> str:
    """Return full CREATE TABLE statements from sqlite_master."""
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL ORDER BY name"
        ).fetchall()
        return "\n\n".join(r[0] for r in rows)
    finally:
        conn.close()


def get_schema_prompt(db_path=None) -> str:
    """Return compact human-readable schema suitable for LLM prompt embedding.

    Format per table:
        TableName: col(TYPE), col(TYPE), ...
        FK: col -> OtherTable.col
    """
    conn = _connect(db_path)
    try:
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        ).fetchall()

        lines = []
        for (table,) in tables:
            cols = conn.execute(f'PRAGMA table_info("{table}")').fetchall()
            col_parts = [f"{c[1]}({c[2]})" for c in cols]
            lines.append(f"{table}: {', '.join(col_parts)}")

            fks = conn.execute(f'PRAGMA foreign_key_list("{table}")').fetchall()
            for fk in fks:
                # fk: (id, seq, table, from, to, ...)
                lines.append(f"  FK: {fk[3]} -> {fk[2]}.{fk[4]}")

        return "\n".join(lines)
    finally:
        conn.close()


if __name__ == "__main__":
    print("=== DDL ===")
    print(get_ddl())
    print("\n=== SCHEMA PROMPT ===")
    print(get_schema_prompt())
