
import numpy as np
import pytest

from src.preprocessing import GesturePreprocessor


@pytest.fixture
def preprocessor():
    return GesturePreprocessor(
        mean=np.zeros(3),
        std=np.ones(3),
        target_length=32
    )


def test_output_shape(preprocessor):

    timestamps = np.arange(20)

    acceleration = np.ones((20, 3))

    result = preprocessor.transform(
        timestamps,
        acceleration
    )

    assert result.shape == (3, 32)


def test_constant_signal(preprocessor):

    timestamps = np.arange(10)

    acceleration = np.full((10, 3), 5.0)

    result = preprocessor.transform(
        timestamps,
        acceleration
    )

    np.testing.assert_allclose(result, 5.0)


def test_interpolation(preprocessor):

    timestamps = np.array([0, 10])

    acceleration = np.array([
        [0, 0, 0],
        [10, 20, 30]
    ])

    result = preprocessor.transform(
        timestamps,
        acceleration
    )

    np.testing.assert_allclose(
        result[0],
        np.linspace(0, 10, 32),
        rtol=1e-6
    )


def test_invalid_timestamps(preprocessor):

    timestamps = np.array([0, 2, 1])

    acceleration = np.ones((3, 3))

    with pytest.raises(ValueError):

        preprocessor.transform(
            timestamps,
            acceleration
        )


def test_invalid_channels(preprocessor):

    timestamps = np.arange(10)

    acceleration = np.ones((10, 2))

    with pytest.raises(ValueError):

        preprocessor.transform(
            timestamps,
            acceleration
        )


def test_missing_values(preprocessor):

    timestamps = np.arange(10)

    acceleration = np.ones((10, 3))

    acceleration[0, 0] = np.nan

    with pytest.raises(ValueError):

        preprocessor.transform(
            timestamps,
            acceleration
        )


def test_normalization():

    preprocessor = GesturePreprocessor(
        mean=[1, 2, 3],
        std=[2, 2, 2],
        target_length=32
    )

    timestamps = np.arange(10)

    acceleration = np.tile(
        [3, 4, 5],
        (10, 1)
    )

    result = preprocessor.transform(
        timestamps,
        acceleration
    )

    np.testing.assert_allclose(result, 1.0)
