"""
Stage 2A: Create a clean 500,000-row sampled CSV (all 46 columns) from
C:\\Users\\Vashishta Krishna Ba\\Downloads\\US_Accidents_March23.csv
and save it to dataset/US_Accidents_March23_sampled_500k.csv.
"""

from pathlib import Path
import pandas as pd

SOURCE_CSV = Path(r"C:\Users\Vashishta Krishna Ba\Downloads\US_Accidents_March23.csv")
OUTPUT_CSV = Path(__file__).resolve().parent / "dataset" / "US_Accidents_March23_sampled_500k.csv"

CHUNK_SAMPLE_FRACTION = 0.075
TARGET_ROWS = 500000
RANDOM_SEED = 42


def create_sampled_500k():
    """Stream the 3 GB CSV in chunks and write an exact 500,000-row sample."""
    if not SOURCE_CSV.exists():
        raise FileNotFoundError(f"Source dataset not found: {SOURCE_CSV}")

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    sampled_chunks = []
    total_read = 0

    print(f"Sampling 500,000 rows from: {SOURCE_CSV}")
    for chunk_index, chunk in enumerate(
        pd.read_csv(SOURCE_CSV, chunksize=250000, low_memory=False),
        start=1,
    ):
        total_read += len(chunk)
        sample = chunk.sample(frac=CHUNK_SAMPLE_FRACTION, random_state=RANDOM_SEED + chunk_index)
        sampled_chunks.append(sample)
        print(f"  Chunk {chunk_index}: scanned {total_read:,} rows...")

    df = pd.concat(sampled_chunks, ignore_index=True)
    if len(df) > TARGET_ROWS:
        df = df.sample(n=TARGET_ROWS, random_state=RANDOM_SEED).reset_index(drop=True)

    df.to_csv(OUTPUT_CSV, index=False)

    print("\nSaved 500k sampled dataset:", OUTPUT_CSV)
    print(f"Rows: {len(df):,} | Columns: {df.shape[1]}")
    print("\nSeverity distribution:")
    print(df["Severity"].value_counts().sort_index().to_string())

    years = pd.to_datetime(df["Start_Time"], format="mixed", errors="coerce").dt.year
    print("\nRecords by year:")
    print(years.value_counts().sort_index().to_string())


if __name__ == "__main__":
    create_sampled_500k()
