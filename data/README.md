# Dataset Setup

This project uses the **NIH ChestX-ray14** dataset:

- **Source:** https://www.kaggle.com/datasets/nih-chest-xrays/data
- **Size:** 112,120 PNG images, 30,805 patients, 14 disease labels
- **Paper:** Wang et al., 2017 — https://arxiv.org/abs/1705.02315
- **License:** Free for research and commercial use (NIH public release)

The dataset itself is **not** included in this repo (≈45 GB, far too large for Git).

## Expected layout after download

```
data/
├── Data_Entry_2017.csv
├── BBox_List_2017.csv         # optional, only used by future Roadmap items
└── images/
    ├── 00000001_000.png
    ├── 00000001_001.png
    └── ...                    # 112,120 PNGs in total
```

After populating `data/` you can run:

```bash
python verify_data.py
```

to confirm the layout is correct.

## Recommended setup

### Google Colab (recommended for training)

Open `notebooks/colab_train.ipynb`. The first-time-setup section downloads
the dataset directly into your Google Drive at
`/content/drive/MyDrive/datasets/nih-cxr/`. Every subsequent session
symlinks that Drive folder to `data/` — no re-download.

### Local Mac (for development / Streamlit demo)

You don't need the full dataset to develop. To test the pipeline on a
handful of images, drop ~50 PNGs into `data/images/` along with
`Data_Entry_2017.csv` and run:

```bash
python -m src.train --subset 200 --epochs 1 --model resnet18
```

If you do want the full dataset locally, install the Kaggle CLI and run:

```bash
mkdir -p data
kaggle datasets download -d nih-chest-xrays/data -p data/ --unzip
```

(You'll need ~45 GB of free disk and a Kaggle API token at `~/.kaggle/kaggle.json`.)
