
import numpy as np


class GesturePreprocessor:

    def __init__(
        self,
        mean,
        std,
        target_length=32
    ):
        self.mean = np.asarray(
            mean, dtype=np.float32
        ).reshape(3, 1)

        self.std = np.asarray(
            std, dtype=np.float32
        ).reshape(3, 1)

        self.target_length = int(target_length)

        if self.target_length < 2:
            raise ValueError("Invalid target length")

        if not np.isfinite(self.mean).all():
            raise ValueError("Invalid normalization mean")

        if not np.isfinite(self.std).all() or np.any(self.std <= 0):
            raise ValueError("Invalid normalization standard deviation")

    def validate(self, timestamps, acceleration):

        if timestamps.ndim != 1:
            raise ValueError("Timestamps must be one-dimensional")

        if acceleration.ndim != 2:
            raise ValueError("Acceleration must be two-dimensional")

        if acceleration.shape[1] != 3:
            raise ValueError("Expected three accelerometer axes")

        if len(timestamps) != len(acceleration):
            raise ValueError("Timestamp and acceleration lengths differ")

        if len(timestamps) < 2:
            raise ValueError("At least two samples are required")

        if not np.isfinite(timestamps).all():
            raise ValueError("Invalid timestamps")

        if not np.isfinite(acceleration).all():
            raise ValueError("Invalid acceleration values")

        if not np.all(timestamps[1:] > timestamps[:-1]):
            raise ValueError("Timestamps must be strictly increasing")

    def transform(self, timestamps, acceleration):

        timestamps = np.asarray(timestamps)

        acceleration = np.asarray(
            acceleration, dtype=np.float64
        )

        self.validate(timestamps, acceleration)

        elapsed = (
            timestamps - timestamps[0]
        ).astype(np.float64)

        target_times = np.linspace(
            elapsed[0],
            elapsed[-1],
            self.target_length
        )

        resampled = np.stack([
            np.interp(
                target_times,
                elapsed,
                acceleration[:, axis]
            )
            for axis in range(3)
        ]).astype(np.float32)

        normalized = (
            resampled - self.mean
        ) / self.std

        return normalized
