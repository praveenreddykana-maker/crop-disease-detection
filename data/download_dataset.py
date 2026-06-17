"""
Downloads the PlantVillage crop disease dataset from Kaggle and arranges it
into data/train/ and data/valid/ folders (80/20 split), ready for
src/train.py to consume with keras.utils.image_dataset_from_directory.

Dataset: "PlantVillage Dataset" by emmarex on Kaggle
https://www.kaggle.com/datasets/emmarex/plantdisease
15 classes covering Pepper, Potato, and Tomato — healthy + diseased leaves.

SETUP (one-time):
1. Create a Kaggle account, go to Account -> Create New API Token.
   This downloads a "kaggle.json" file.
2. Place kaggle.json at ~/.kaggle/kaggle.json (Linux/Mac) or
   C:\\Users\\<you>\\.kaggle\\kaggle.json (Windows).
3. pip install kaggle

USAGE:
    python data/download_dataset.py

If you'd rather use a different Kaggle dataset (e.g. one with more crops),
just download it, unzip it so each disease is its own subfolder of images,
and point --raw_dir at that folder — the rest of the pipeline auto-detects
class names from folder names, so nothing else needs to change.
"""
import argparse
import random
import shutil
import zipfile
from pathlib import Path

KAGGLE_DATASET = "emmarex/plantdisease"


def download_from_kaggle(dest_zip: Path):
    try:
        import kaggle  # noqa: F401
    except ImportError as e:
        raise SystemExit(
            "The 'kaggle' package isn't installed. Run: pip install kaggle"
        ) from e

    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    print(f"Downloading {KAGGLE_DATASET} from Kaggle...")
    api.dataset_download_files(KAGGLE_DATASET, path=str(dest_zip.parent), quiet=False)


def find_class_folders(root: Path):
    """PlantVillage's zip sometimes nests an extra 'PlantVillage' folder.
    Walk down until we find a directory whose children are themselves
    directories full of images — that's our class-folder level."""
    candidates = [root]
    for _ in range(4):
        next_candidates = []
        for c in candidates:
            subdirs = [d for d in c.iterdir() if d.is_dir()]
            if not subdirs:
                continue
            # Heuristic: if most subdirs directly contain image files, we've found it
            sample = subdirs[0]
            images = list(sample.glob("*.jpg")) + list(sample.glob("*.JPG")) + list(sample.glob("*.png"))
            if images:
                return subdirs
            next_candidates.extend(subdirs)
        candidates = next_candidates
    raise RuntimeError("Could not locate class folders inside extracted dataset.")


def split_train_valid(class_folders, train_dir: Path, valid_dir: Path, valid_ratio: float, seed: int):
    random.seed(seed)
    for class_folder in class_folders:
        class_name = class_folder.name
        images = sorted(
            list(class_folder.glob("*.jpg"))
            + list(class_folder.glob("*.JPG"))
            + list(class_folder.glob("*.png"))
            + list(class_folder.glob("*.jpeg"))
        )
        random.shuffle(images)
        n_valid = max(1, int(len(images) * valid_ratio))
        valid_images, train_images = images[:n_valid], images[n_valid:]

        (train_dir / class_name).mkdir(parents=True, exist_ok=True)
        (valid_dir / class_name).mkdir(parents=True, exist_ok=True)

        for img in train_images:
            shutil.copy2(img, train_dir / class_name / img.name)
        for img in valid_images:
            shutil.copy2(img, valid_dir / class_name / img.name)

        print(f"{class_name:55s} train={len(train_images):5d}  valid={len(valid_images):5d}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data", help="Base data directory")
    parser.add_argument("--raw_dir", default=None, help="Skip download; use an already-unzipped dataset folder")
    parser.add_argument("--valid_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    raw_dir = Path(args.raw_dir) if args.raw_dir else data_dir / "raw"
    train_dir = data_dir / "train"
    valid_dir = data_dir / "valid"

    if not args.raw_dir:
        raw_dir.mkdir(parents=True, exist_ok=True)
        zip_path = raw_dir / "plantdisease.zip"
        if not zip_path.exists():
            download_from_kaggle(zip_path)
        print("Extracting...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(raw_dir)

    print("Locating class folders...")
    class_folders = find_class_folders(raw_dir)
    print(f"Found {len(class_folders)} classes.")

    print("Splitting into train/valid...")
    split_train_valid(class_folders, train_dir, valid_dir, args.valid_ratio, args.seed)

    print(f"\nDone. Data ready at: {train_dir} and {valid_dir}")
    print("Next step: python src/train.py")


if __name__ == "__main__":
    main()
