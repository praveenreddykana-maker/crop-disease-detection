# Data

This folder is intentionally empty in git — image datasets are too large to commit.

## Expected structure after setup

```
data/
├── train/
│   ├── Pepper__bell___Bacterial_spot/
│   │   ├── img001.jpg
│   │   └── ...
│   ├── Pepper__bell___healthy/
│   ├── Potato___Early_blight/
│   ├── ...
│   └── Tomato_healthy/
├── valid/
│   └── (same class folders, held-out images)
└── test/            (optional, for evaluate.py — a final unbiased check)
    └── (same class folders)
```

Each class is just a folder of images named after that class — `keras.utils.image_dataset_from_directory` (used in `src/train.py`) infers the class list automatically from these folder names, so you don't need to edit any code to match them.

## Getting the data

**Option A — automatic (recommended)**
```bash
pip install kaggle
# place your kaggle.json API token at ~/.kaggle/kaggle.json (see data/download_dataset.py docstring)
python data/download_dataset.py
```
This downloads the [PlantVillage dataset](https://www.kaggle.com/datasets/emmarex/plantdisease) (15 classes — Pepper, Potato, Tomato), extracts it, and splits it 80/20 into `train/` and `valid/`.

**Option B — manual**
1. Download a plant/crop disease dataset from Kaggle yourself (the PlantVillage dataset above, or any other organized as one folder per class).
2. Unzip it.
3. Either run `python data/download_dataset.py --raw_dir /path/to/unzipped/folder` to auto-split it, or arrange the folders into `data/train/` and `data/valid/` yourself.
