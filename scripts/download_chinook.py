"""Download Chinook SQLite database to data/chinook.sqlite."""
import pathlib
import urllib.request
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEST = REPO_ROOT / "data" / "chinook.sqlite"

URLS = [
    "https://github.com/lerocha/chinook-database/raw/master/ChinookDatabase/DataSources/Chinook_Sqlite.sqlite",
    "https://raw.githubusercontent.com/lerocha/chinook-database/master/ChinookDatabase/DataSources/Chinook_Sqlite.sqlite",
]

SQLITE_MAGIC = b"SQLite format 3"


def is_valid_sqlite(path: pathlib.Path) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(15) == SQLITE_MAGIC
    except OSError:
        return False


def download() -> None:
    if DEST.exists() and is_valid_sqlite(DEST):
        print(f"Already valid: {DEST} ({DEST.stat().st_size} bytes)")
        return

    DEST.parent.mkdir(parents=True, exist_ok=True)

    for url in URLS:
        print(f"Trying: {url}")
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                data = resp.read()
            if data[:15] == SQLITE_MAGIC:
                DEST.write_bytes(data)
                print(f"Saved: {DEST} ({len(data)} bytes)")
                return
            else:
                print(f"  Not valid SQLite, skipping.")
        except Exception as e:
            print(f"  Failed: {e}")

    print("ERROR: all URLs failed", file=sys.stderr)
    sys.exit(1)


if __name__ == "__main__":
    download()
