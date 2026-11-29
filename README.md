
# Motion Intelligence

A lightweight gesture recognition system built with PyTorch that classifies human movements using smartwatch accelerometer data.

This project explores signal processing, temporal feature learning, and model optimization for potential applications in human-computer interaction, wearable devices, robotics, and embedded systems.

## Highlights

- **96.76%** classification accuracy on a held-out participant
- **98.17%** mean validation accuracy with enhanced feature engineering
- **0.191 ms** median CPU model inference time
- **20** recognizable gesture classes
- **24,660** trainable parameters
- Approximately **103 KiB** original CNN model size

**Technologies:** Python, PyTorch, NumPy, pandas, scikit-learn, Matplotlib, pytest

## Dataset

This project uses the [FBK SmartWatch Gestures Dataset](https://tev.fbk.eu/resources/smartwatch).

| Characteristic | Value |
|---|---:|
| Gesture recordings | 3,251 |
| Sensor measurements | 64,070 |
| Gesture classes | 20 |
| Participants | 8 |
| Input channels | X, Y, Z acceleration |
| Median sampling frequency | 9.09 Hz |

![Gesture classes](assets/gesture_classes.png)

*Illustrations of the 20 gesture classes, ranging from simple directional movements to complex motion patterns.*

### Preprocessing

- Consolidated individual recordings into a single CSV.
- Investigated class balance, outliers, and data quality.
- Interpolated variable-length recordings to 32 time steps.
- Standardized inputs using training data statistics only.
- Extracted 27 statistical features for baseline models.

Recordings were split by participant to evaluate generalization to unfamiliar users.

| Split | Participants | Recordings |
|---|---|---:|
| Training | U01–U06 | 2,450 |
| Validation | U07 | 400 |
| Testing | U08 | 401 |

## Model Architecture

The primary model is a 1D convolutional neural network that receives a 3 × 32 tensor of ordered acceleration measurements.

![CNN architecture](assets/cnn_architecture.png)

Convolutional layers learn local movement patterns, pooling layers reduce feature dimensionality, and fully connected layers classify the learned representations into 20 gesture classes.

## Model Performance

Three approaches were evaluated to compare statistical and temporal feature learning.

![Model performance comparison](assets/model_comparison.png)

| Model | Validation Accuracy | Test Accuracy | Test Macro F1 |
|---|---:|---:|---:|
| Random Forest | 26.50% | 48.63% | 0.4472 |
| MLP | 29.00% | 44.14% | 0.3802 |
| **1D CNN** | **95.25%** | **96.76%** | **0.9669** |

The CNN correctly classified 388 of 401 held-out recordings and improved validation accuracy by 66.25 percentage points over the statistical MLP.

The results demonstrate the value of preserving the order of movement rather than relying exclusively on summary statistics, although both the architecture and input representation changed.

## Feature Engineering Experiments

Nine CNN configurations were trained to investigate temporal dimensionality, input channel selection, and engineered acceleration features.

![CNN feature experiments](assets/cnn_feature_experiments.png)

### Key Findings

- **Dimensionality reduction:** Reducing the input from 32 to 16 time steps cut input size by 50%, with only a 1.25 percentage-point decrease in validation accuracy.
- **Channel ablation:** Removing the Y-axis caused the largest accuracy decrease, demonstrating the importance of directional information.
- **Statistical feature selection:** Correlation filtering improved Random Forest validation accuracy from 26.50% to 30.50%.
- **Feature engineering:** Adding acceleration magnitude improved CNN validation accuracy and consistency.

### Acceleration Magnitude

An additional input channel was calculated before normalization:

$$
a_m = \sqrt{a_x^2 + a_y^2 + a_z^2}
$$

![Magnitude comparison](assets/magnitude_comparison.png)

| Metric | Original CNN | Enhanced CNN |
|---|---:|---:|
| Mean validation accuracy | 95.92% | **98.17%** |
| Accuracy standard deviation | 1.76 pp | **0.38 pp** |
| Trainable parameters | 24,660 | 24,820 |
| Median CPU inference | 0.272 ms | 0.283 ms |

Across three random seeds, adding magnitude improved mean validation accuracy by 2.25 percentage points with only 160 additional parameters.

The enhanced CNN has not yet been evaluated on the held-out test participant.

## Inference Engine

The project includes a reusable Python inference pipeline using the original CNN.

```text
Accelerometer Recording
        ↓
Input Validation
        ↓
Temporal Interpolation
        ↓
Channel Normalization
        ↓
CNN Inference
        ↓
Gesture Prediction + Confidence
```

The original CNN achieves a median CPU model inference time of 0.191 ms, excluding sensor acquisition and preprocessing.

## Getting Started

### Installation

```bash
git clone https://github.com/justinr1266/motion-intelligence.git
cd motion-intelligence

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

### Prepare the Dataset

Download the [SmartWatch Gestures Dataset](https://tev.fbk.eu/resources/smartwatch) and extract it into `data/raw/gestures-dataset/`.

```bash
python scripts/prepare_dataset.py
```

### Reproduce the Experiments

```bash
jupyter lab
```

Run the notebooks in numerical order to reproduce preprocessing, training, evaluation, and feature engineering experiments.

### Replay a Gesture

```bash
python -m scripts.replay_gesture data/raw/gestures-dataset/U07/01/01.txt
```

### Run Tests

```bash
python -m pytest -v
```

## Repository Structure

```text
motion-intelligence/
├── assets/          # Research visualizations
├── data/            # Local datasets
├── models/          # Model artifacts and preprocessing
├── notebooks/       # Research and experiments
├── scripts/         # Dataset preparation and replay
├── src/             # Models and inference pipeline
├── tests/           # Automated tests
├── requirements.txt
└── README.md
```

## Limitations

- Evaluation is limited to eight participants and pre-segmented gestures.
- Cross-device generalization has not been established.
- Resampling removes explicit gesture duration from the model input.
- The enhanced CNN requires further independent evaluation.

## Future Development

- [ ] Live smartphone and wearable sensor streaming
- [ ] Continuous gesture detection
- [ ] Idle and unknown gesture recognition
- [ ] Cross-device generalization
- [ ] Model optimization for embedded deployment
- [ ] Reusable motion recognition SDK

## Academic Context

Developed as Portfolio Project 2 for INFO 4604 at the University of Colorado Boulder, with ongoing development toward a lightweight motion recognition system.

## Dataset Attribution

- [FBK Technologies of Vision — SmartWatch Gestures Dataset](https://tev.fbk.eu/resources/smartwatch)
- Costante et al. (2014). *Personalizing a Smartwatch-based Gesture Interface With Transfer Learning.* EUSIPCO.
- Di Leo et al. (2025). *Sensors*, 25, 3831. [DOI: 10.3390/s25123831](https://doi.org/10.3390/s25123831)

The dataset is provided for research and academic use. Refer to the publisher's terms before redistributing data or using derived artifacts outside that scope.
