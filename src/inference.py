
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .models import MotionCNN
from .preprocessing import GesturePreprocessor


@dataclass(frozen=True)
class GesturePrediction:
    gesture_id: str
    confidence: float
    accepted: bool
    preprocessing_ms: float
    inference_ms: float
    total_ms: float


class MotionEngine:

    def __init__(
        self,
        model_dir,
        confidence_threshold=0.80
    ):
        self.model_dir = Path(model_dir)

        if not 0 <= confidence_threshold <= 1:
            raise ValueError("Threshold must be between 0 and 1")

        self.confidence_threshold = confidence_threshold

        checkpoint = torch.load(
            self.model_dir / "cnn.pt",
            map_location="cpu",
            weights_only=True
        )

        self.model = MotionCNN(
            num_classes=checkpoint["num_classes"]
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.eval()

        with np.load(
            self.model_dir / "preprocessing.npz"
        ) as config:

            self.preprocessor = GesturePreprocessor(
                mean=config["cnn_mean"],
                std=config["cnn_std"],
                target_length=config["target_length"].item()
            )

        if self.preprocessor.target_length != checkpoint["input_length"]:
            raise ValueError("Model and preprocessing configuration differ")

    def predict(self, timestamps, acceleration):

        start = perf_counter()

        features = self.preprocessor.transform(
            timestamps,
            acceleration
        )

        inputs = torch.from_numpy(features).unsqueeze(0)

        preprocessing_end = perf_counter()

        with torch.inference_mode():

            logits = self.model(inputs)

            probabilities = torch.softmax(
                logits,
                dim=1
            )

            confidence, prediction = probabilities.max(
                dim=1
            )

        inference_end = perf_counter()

        confidence = confidence.item()
        gesture_id = f"{prediction.item() + 1:02d}"

        return GesturePrediction(
            gesture_id=gesture_id,
            confidence=confidence,
            accepted=confidence >= self.confidence_threshold,
            preprocessing_ms=(
                preprocessing_end - start
            ) * 1000,
            inference_ms=(
                inference_end - preprocessing_end
            ) * 1000,
            total_ms=(
                inference_end - start
            ) * 1000
        )
