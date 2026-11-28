
import argparse
from pathlib import Path

import numpy as np

from src.inference import MotionEngine


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():

    parser = argparse.ArgumentParser(
        description="Classify a recorded gesture"
    )

    parser.add_argument(
        "recording",
        type=Path
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.80
    )

    args = parser.parse_args()

    recording = np.loadtxt(
        args.recording,
        ndmin=2
    )

    timestamps = recording[:, 2]

    acceleration = recording[:, 3:6]

    engine = MotionEngine(
        PROJECT_ROOT / "models",
        confidence_threshold=args.threshold
    )

    prediction = engine.predict(
        timestamps,
        acceleration
    )

    print(f"Recording: {args.recording}")
    print(f"Gesture: {prediction.gesture_id}")
    print(f"Confidence: {prediction.confidence:.2%}")
    print(f"Accepted: {prediction.accepted}")
    print(f"Preprocessing: {prediction.preprocessing_ms:.3f} ms")
    print(f"Inference: {prediction.inference_ms:.3f} ms")
    print(f"Total: {prediction.total_ms:.3f} ms")


if __name__ == "__main__":
    main()
