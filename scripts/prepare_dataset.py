
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "data/raw/gestures-dataset"
OUTPUT_PATH = PROJECT_ROOT / "data/processed/gestures.csv"

COLUMNS = [
    "timestamp_ms",
    "timestamp_2",
    "timestamp_3",
    "accel_x",
    "accel_y",
    "accel_z"
]


def load_recording(path: Path) -> pd.DataFrame:
    """Load one gesture recording and attach its metadata."""

    participant = path.parent.parent.name
    gesture = path.parent.name
    attempt = path.stem

    df = pd.read_csv(
        path,
        sep=r"\s+",
        header=None
    )

    if df.shape[1] != len(COLUMNS):
        raise ValueError(f"Unexpected column count: {path}")

    df.columns = COLUMNS

    df["participant"] = participant
    df["gesture"] = gesture
    df["attempt"] = attempt

    df["sequence_id"] = (
        f"{participant}_{gesture}_{attempt}"
    )

    df["sample_index"] = range(len(df))

    df["elapsed_ms"] = (
        df["timestamp_ms"] - df["timestamp_ms"].iloc[0]
    )

    return df


def prepare_dataset():
    """Combine individual gesture recordings into one CSV."""

    files = sorted(RAW_DIR.glob("U[0-9][0-9]/[0-9][0-9]/[0-9][0-9].txt"))

    if not files:
        raise FileNotFoundError("No gesture recordings found")

    recordings = []

    for path in files:
        try:
            recording = load_recording(path)
            recordings.append(recording)

        except (ValueError, pd.errors.ParserError,
                IndexError) as error:
            print(f"Skipped {path}: {error}")

    if not recordings:
        raise ValueError("No valid recordings loaded")

    dataset = pd.concat(recordings, ignore_index=True)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    dataset.to_csv(OUTPUT_PATH, index=False)

    print(f"Files discovered: {len(files)}")
    print(f"Files loaded: {len(recordings)}")
    print(f"Total samples: {len(dataset)}")
    print(f"Unique sequences: {dataset['sequence_id'].nunique()}")
    print(f"Participants: {dataset['participant'].nunique()}")
    print(f"Gesture classes: {dataset['gesture'].nunique()}")
    print(f"Output: {OUTPUT_PATH}")


if __name__ == "__main__":
    prepare_dataset()
