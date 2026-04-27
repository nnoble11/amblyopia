# Amblyopia Perturbation Research

A hierarchical CNN (VentralStreamCNN) trained on STL-10 with three biologically inspired perturbations (Reduced Contrast Gain, Gaussian Noise, Weight Sharpening) applied across cortical-stage layers (LGN, V1, V2, V4, IT). Includes analyses of activation entropy, linear SVM separability, Fisher criterion, RSA, and classification accuracy.

## Directory Structure

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── models/
│   └── ventral_stream_cnn.py
├── perturbations/
│   ├── __init__.py
│   ├── contrast_gain.py
│   ├── noise_injection.py
│   └── weight_sharpening.py
├── analysis/
│   ├── __init__.py
│   ├── entropy.py
│   ├── separability.py
│   ├── rsa.py
│   └── accuracy.py
├── data/
│   └── stl10_loader.py
├── train.py
├── run_perturbations.py
└── run_analysis.py
```

## Installation

```
pip install -r requirements.txt
```

## Usage

```
python train.py
python run_perturbations.py
python run_analysis.py
```

## Citation

TODO: add citation.
