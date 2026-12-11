import shutil
import zipfile
from pathlib import Path

import pandas as pd
import requests

from .config import DATA_DIR, RAW_DIR, DATA_URL


def download_dataset(force=False):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    required_files = [
        RAW_DIR / "features.txt",
        RAW_DIR / "activity_labels.txt",
        RAW_DIR / "train" / "X_train.txt",
        RAW_DIR / "train" / "y_train.txt",
        RAW_DIR / "train" / "subject_train.txt",
        RAW_DIR / "test" / "X_test.txt",
        RAW_DIR / "test" / "y_test.txt",
        RAW_DIR / "test" / "subject_test.txt",
    ]

    if not force and all(path.exists() for path in required_files):
        print("UCI HAR dataset found. Using existing files.")
        return RAW_DIR

    archive = DATA_DIR / "uci_har.zip"

    if not archive.exists() or force:
        print("Downloading official UCI HAR dataset...")

        with requests.get(DATA_URL, stream=True, timeout=90) as response:
            response.raise_for_status()

            with open(archive, "wb") as file:
                for chunk in response.iter_content(1024 * 1024):
                    if chunk:
                        file.write(chunk)

    extraction_dir = DATA_DIR / "_uci_extracted"
    extraction_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(archive, "r") as zip_file:
        zip_file.extractall(extraction_dir)

    nested_zip = next(extraction_dir.rglob("UCI HAR Dataset.zip"), None)

    if nested_zip:
        with zipfile.ZipFile(nested_zip, "r") as zip_file:
            zip_file.extractall(RAW_DIR)

    source_features = next(RAW_DIR.rglob("features.txt"), None)

    if source_features is None:
        source_features = next(extraction_dir.rglob("features.txt"), None)

    if source_features is None:
        raise FileNotFoundError(
            "Could not locate features.txt in the extracted UCI HAR dataset."
        )

    source_dir = source_features.parent

    if source_dir.resolve() != RAW_DIR.resolve():
        for item in source_dir.iterdir():
            destination = RAW_DIR / item.name

            if item.is_dir():
                shutil.copytree(item, destination, dirs_exist_ok=True)
            else:
                shutil.copy2(item, destination)

    missing = [str(path) for path in required_files if not path.exists()]

    if missing:
        raise FileNotFoundError(
            "Some UCI HAR files are still missing:\n" + "\n".join(missing)
        )

    print("UCI HAR dataset is ready.")
    return RAW_DIR


def load_split(split="train"):
    from collections import Counter

    if split not in {"train", "test"}:
        raise ValueError("split must be either 'train' or 'test'")

    if split not in {"train", "test"}:
        raise ValueError("split must be either 'train' or 'test'")

    root = download_dataset()
    folder = root / split

    X = pd.read_csv(
        folder / f"X_{split}.txt",
        sep=r"\s+",
        header=None,
    )

    yids = pd.read_csv(
        folder / f"y_{split}.txt",
        sep=r"\s+",
        header=None,
    )[0]

    subjects = pd.read_csv(
        folder / f"subject_{split}.txt",
        sep=r"\s+",
        header=None,
    )[0]

    labels = pd.read_csv(
        root / "activity_labels.txt",
        sep=r"\s+",
        header=None,
        names=["id", "activity"],
    )

    y = yids.map(dict(zip(labels.id, labels.activity)))

    feature_table = pd.read_csv(
        root / "features.txt",
        sep=r"\s+",
        header=None,
        engine="python",
    )

    feature_names = feature_table.iloc[:, 1].tolist()

    counts = Counter()
    unique_names = []

    for name in feature_names:
        counts[name] += 1

        if counts[name] == 1:
            unique_names.append(name)
        else:
            unique_names.append(f"{name}_{counts[name]}")

    X.columns = unique_names

    return X, y, subjects


def load_data():
    train = load_split("train")
    test = load_split("test")

    return (
        train[0],
        test[0],
        train[1],
        test[1],
        train[2],
        test[2],
    )


if __name__ == "__main__":
    data = load_data()

    print("Train shape:", data[0].shape)
    print("Test shape:", data[1].shape)
    print("Train subjects:", data[4].nunique())
    print("Test subjects:", data[5].nunique())
    print("Activities:", sorted(data[2].dropna().unique()))
