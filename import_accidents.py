"""
One-time dataset importer for AcciRisk.
Loads dataset/US_Accidents_March23_sampled_500k.csv into the `accidents` table
defined in database.sql, handling missing values and duplicate source IDs safely.
"""

import argparse
import math
import os
from pathlib import Path
from typing import Any, Optional

import mysql.connector
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CSV = BASE_DIR / "dataset" / "US_Accidents_March23_sampled_500k.csv"
CHUNK_SIZE = 25000

CSV_COLUMNS = [
    "ID",
    "Severity",
    "Start_Time",
    "Start_Lat",
    "Start_Lng",
    "Distance(mi)",
    "Street",
    "City",
    "County",
    "State",
    "Temperature(F)",
    "Humidity(%)",
    "Visibility(mi)",
    "Weather_Condition",
    "Sunrise_Sunset",
    "Crossing",
    "Junction",
    "Traffic_Signal",
]

INSERT_SQL = """
INSERT IGNORE INTO accidents (
    source_id, severity, start_time, start_lat, start_lng, distance_mi,
    street, city, county, state, temperature_f, humidity_pct,
    visibility_mi, weather_condition, sunrise_sunset,
    crossing, junction, traffic_signal
) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
"""


def load_env() -> None:
    """Load key=value pairs from .env if present (without overriding existing env vars)."""
    env_path = BASE_DIR / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#") and "=" in line:
            key, val = line.split("=", 1)
            os.environ.setdefault(key.strip(), val.strip())


def require_env(name: str) -> str:
    """Return a non-empty environment variable or fail with a clear message."""
    val = os.getenv(name, "").strip()
    if not val:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return val


def clean_str(val: Any, max_len: int) -> Optional[str]:
    """Convert missing values to None and trim strings to column width."""
    if val is None or pd.isna(val):
        return None
    text = str(val).strip()
    return text[:max_len] if text else None


def clean_float(val: Any) -> Optional[float]:
    """Convert NaN/empty values to None for nullable numeric columns."""
    if val is None or pd.isna(val):
        return None
    num = float(val)
    return None if math.isnan(num) or math.isinf(num) else num


def clean_datetime(val: Any) -> Optional[str]:
    """Return pre-formatted timestamp string or None if missing/NaT."""
    if val is None or pd.isna(val):
        return None
    text = str(val).strip()
    return text[:19] if len(text) >= 19 else None


def clean_bool(val: Any) -> int:
    """Convert road feature flags to MySQL TINYINT(1) (0 or 1)."""
    if val is None or pd.isna(val):
        return 0
    if isinstance(val, str):
        return 1 if val.strip().lower() in ("1", "true", "yes") else 0
    return 1 if bool(val) else 0


def parse_row(rec: tuple) -> Optional[tuple]:
    """Transform a CSV tuple into an `accidents` table row, or None if invalid."""
    source_id = clean_str(rec[0], 32)
    severity = clean_float(rec[1])
    lat = clean_float(rec[3])
    lng = clean_float(rec[4])
    state = clean_str(rec[9], 10)

    if not source_id or severity is None or lat is None or lng is None or not state:
        return None

    return (
        source_id,
        int(severity),
        clean_datetime(rec[2]),
        round(lat, 6),
        round(lng, 6),
        clean_float(rec[5]),
        clean_str(rec[6], 255),
        clean_str(rec[7], 120),
        clean_str(rec[8], 120),
        state.upper(),
        clean_float(rec[10]),
        clean_float(rec[11]),
        clean_float(rec[12]),
        clean_str(rec[13], 120),
        clean_str(rec[14], 20),
        clean_bool(rec[15]),
        clean_bool(rec[16]),
        clean_bool(rec[17]),
    )


def import_csv(csv_path: Path, dry_run: bool = False) -> None:
    """Stream the CSV in chunks and insert rows into MySQL using INSERT IGNORE."""
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    load_env()
    conn = None
    cur = None

    if not dry_run:
        db_user = os.getenv("IMPORT_DB_USER", "").strip() or require_env("DB_USER")
        db_password = os.getenv("IMPORT_DB_PASSWORD", "").strip() or require_env("DB_PASSWORD")
        conn = mysql.connector.connect(
            host=os.getenv("DB_HOST", "127.0.0.1").strip() or "127.0.0.1",
            port=int(os.getenv("DB_PORT", "3306")),
            user=db_user,
            password=db_password,
            database=require_env("DB_NAME"),
        )
        cur = conn.cursor()

    scanned = 0
    inserted = 0
    skipped_invalid = 0
    skipped_duplicate = 0

    try:
        for chunk in pd.read_csv(csv_path, usecols=CSV_COLUMNS, chunksize=CHUNK_SIZE, low_memory=False):
            parsed_times = pd.to_datetime(chunk["Start_Time"], format="mixed", errors="coerce")
            chunk["Start_Time"] = parsed_times.dt.strftime("%Y-%m-%d %H:%M:%S").where(parsed_times.notna(), None)
            rows = []
            for rec in chunk[CSV_COLUMNS].itertuples(index=False, name=None):
                scanned += 1
                parsed = parse_row(rec)
                if parsed is None:
                    skipped_invalid += 1
                else:
                    rows.append(parsed)

            if not dry_run and rows:
                cur.executemany(INSERT_SQL, rows)
                conn.commit()
                inserted += cur.rowcount
                skipped_duplicate += len(rows) - cur.rowcount
            elif dry_run:
                inserted += len(rows)

            print(
                f"Processed {scanned:,} rows | Valid/Inserted: {inserted:,} | "
                f"Invalid skipped: {skipped_invalid:,} | Duplicates skipped: {skipped_duplicate:,}",
                flush=True,
            )

        if not dry_run:
            cur.execute("SELECT COUNT(*) FROM accidents")
            total_in_db = cur.fetchone()[0]
            print(f"\nImport complete. Total rows in `accidents` table: {total_in_db:,}")
        else:
            print(f"\nDry run complete. Valid rows ready to import: {inserted:,}")
    finally:
        if cur is not None:
            cur.close()
        if conn is not None:
            conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Import 500k US Accidents CSV into MySQL.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="Path to sampled CSV file.")
    parser.add_argument("--dry-run", action="store_true", help="Parse and validate CSV without writing to MySQL.")
    args = parser.parse_args()
    import_csv(args.csv, dry_run=args.dry_run)
