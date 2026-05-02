# Pneumonia Detection from Chest X-rays with Explainable AI

> Binary pneumonia classifier on the NIH ChestX-ray14 dataset, trained with PyTorch + ResNet transfer learning, with Grad-CAM visual explanations and an interactive Streamlit demo.

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/swayamnavle/pneumonia-detection/blob/main/notebooks/colab_train.ipynb)

![Demo](docs/images/demo.png)

## Overview

This project trains a binary classifier that distinguishes chest X-rays containing radiographic signs of pneumonia from those that don't, using transfer learning from an ImageNet-pretrained ResNet. To make the model's decisions inspectable, every prediction is paired with a **Grad-CAM** heatmap that highlights the image regions the network attended to. Interpretability is non-negotiable in medical AI — a model that can't explain itself shouldn't be deployed near a patient, even in a research setting.

## Key Features

- ResNet-50 transfer learning on 112,120 chest X-rays
- **Patient-level data splits** via `GroupShuffleSplit` (no patient appears in two splits)
- **Grad-CAM heatmaps** for per-image visual explanations
- **Interactive Streamlit demo** with side-by-side X-ray and heatmap
- Reproducible training pipeline that runs on **both Apple Silicon (MPS) and Colab (CUDA)**
- Configurable backbone (`resnet50`, `resnet18`, `mobilenet_v3_small`)

## Results

> Numbers below are placeholders until you complete a full Colab training run.

| Metric         | Value      |
|----------------|------------|
| ROC-AUC (test) | _TBD_      |
| F1             | _TBD_      |
| Precision      | _TBD_      |
| Recall         | _TBD_      |

## Quickstart

### Run on Colab (one-click)

Click the **Open in Colab** badge above. Follow the first-time-setup section once to persist the dataset in your Google Drive, then re-run only the "every session" section on subsequent visits.

### Run locally on Mac

```bash
git clone https://github.com/swayamnavle/pneumonia-detection.git
cd pneumonia-detection

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Download the trained checkpoint from the GitHub Releases page
# and place it at models/best_model.pth, then:
streamlit run app/streamlit_app.py
```

## Installation

### Mac (development + Streamlit demo)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Colab (training)

Open `notebooks/colab_train.ipynb` in Colab — all install steps are inside the notebook.

## Dataset

- **Name:** NIH ChestX-ray14
- **Source:** https://www.kaggle.com/datasets/nih-chest-xrays/data
- **Paper:** Wang et al., 2017 — https://arxiv.org/abs/1705.02315
- **License:** Free for research and commercial use (NIH public release)
- **Note:** The dataset is **not** included in this repo. See [`data/README.md`](data/README.md) for setup instructions.

## Pretrained Weights

Download the trained checkpoint from the [Releases page](../../releases) and place it at `models/best_model.pth`. The Streamlit app and `src/evaluate.py` will pick it up automatically.

## Usage

```bash
# Sanity-check the dataset
python verify_data.py

# Train (defaults: resnet50 on Colab/CUDA, resnet18 on Mac/MPS)
python -m src.train

# Quick smoke test on Mac (subset)
python -m src.train --subset 2000 --epochs 2 --model resnet18

# Evaluate the best checkpoint on the held-out test set
python -m src.evaluate

# Launch the demo
streamlit run app/streamlit_app.py
```

## Project Structure

```
pneumonia-detection/
├── README.md
├── LICENSE                           # MIT
├── .gitignore
├── requirements.txt
├── config.py                         # paths, hyperparameters, device autodetect
├── verify_data.py                    # standalone data sanity check
├── data/
│   └── README.md                     # dataset setup instructions
├── src/
│   ├── __init__.py
│   ├── dataset.py                    # patient-level splits + WeightedRandomSampler
│   ├── model.py                      # ResNet / MobileNet builder + freezing
│   ├── train.py                      # training loop with logging + best-model saving
│   ├── evaluate.py                   # test-set metrics + Grad-CAM samples
│   ├── gradcam.py                    # heatmap generation + overlay
│   └── utils.py                      # seeding, logging, plots
├── app/
│   └── streamlit_app.py              # interactive demo
├── notebooks/
│   ├── exploration.ipynb             # EDA on the NIH metadata
│   └── colab_train.ipynb             # Drive-backed Colab training
├── models/                           # checkpoints (gitignored)
├── outputs/                          # plots, predictions, logs (gitignored)
└── docs/
    └── images/                       # screenshots / demo GIF
```

## Methodology

- **Patient-level split** — Splitting by image instead of by patient leaks information: the same patient's frontal/lateral views, taken minutes apart, end up in both train and test, inflating metrics. We use `GroupShuffleSplit` on `Patient ID` with a 70 / 15 / 15 train / val / test ratio.
- **Class imbalance** — Pneumonia is rare in NIH (~1.3% prevalence). We use a `WeightedRandomSampler` so each batch sees roughly balanced classes, and a `BCEWithLogitsLoss` with `pos_weight = N_neg / N_pos` so the loss itself can't ignore the minority class.
- **Transfer learning** — ImageNet-pretrained ResNet, with everything except `layer3`, `layer4`, and the final FC frozen. This converges fast and avoids overfitting on a domain very different from natural images.
- **Grad-CAM** — Targets the last convolutional block (`model.layer4[-1]` for ResNet) and renders heatmaps on top of the original X-ray with a jet colormap at α = 0.4.
- **Evaluation** — ROC-AUC is the primary metric (threshold-independent and well-suited to imbalanced data). F1, precision, recall, and a confusion matrix are reported at the chosen operating threshold.

## Limitations & Disclaimer

- ⚠️  **Not for clinical use, not FDA-approved, not a medical device.** Educational/research demo only.
- The NIH labels were extracted from radiology report text via NLP — they are **noisy**, with documented label-error rates of 10–30% for some findings.
- The dataset is **single-institution** (NIH Clinical Center). Performance on outside data (different scanner, different population) is expected to drop substantially.
- The model classifies the *radiographic appearance* of pneumonia. Many real pneumonia cases are diagnosed clinically without classic radiographic findings.
- Predictions and Grad-CAM heatmaps must be interpreted by qualified clinicians.

## Roadmap

- [ ] Train on combined MIMIC-CXR + CheXpert (~600k images)
- [ ] Quantitative Grad-CAM evaluation via IoU with RSNA bounding boxes
- [ ] Lung segmentation preprocessing
- [ ] WhatsApp chatbot deployment
- [ ] DICOM input support

## Citation

If you use this project, please cite:

```bibtex
@software{pneumonia_detection_xai,
  title  = {Pneumonia Detection from Chest X-rays with Explainable AI},
  author = {Swayam Navle},
  year   = {2026},
  url    = {https://github.com/swayamnavle/pneumonia-detection}
}
```

And the underlying dataset:

```bibtex
@inproceedings{wang2017chestxray,
  title     = {ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases},
  author    = {Wang, Xiaosong and Peng, Yifan and Lu, Le and Lu, Zhiyong and Bagheri, Mohammadhadi and Summers, Ronald M.},
  booktitle = {CVPR},
  year      = {2017}
}
```

## License

MIT — see [LICENSE](LICENSE).

## Acknowledgments

- **NIH Clinical Center** for releasing ChestX-ray14
- **Stanford ML Group** — CheXNet (Rajpurkar et al., 2017) for the inspiration
- **[jacobgil/pytorch-grad-cam](https://github.com/jacobgil/pytorch-grad-cam)** for the Grad-CAM implementation
