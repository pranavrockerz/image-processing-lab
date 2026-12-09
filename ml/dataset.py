"""
Dataset Loader and Downloader for Fashion-MNIST.

Downloads the Fashion-MNIST dataset (originally published by Zalando Research
and widely hosted on Kaggle & OpenML) into data/fashion_mnist.npz for local,
offline-ready training and interactive exploration.
"""

import gzip
from pathlib import Path
import struct
import urllib.request

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DATASET_PATH = DATA_DIR / "fashion_mnist.npz"

CLASS_NAMES: list[str] = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

_BASE_URLS = [
    "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion",
    "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com",
]

_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


def _download_bytes(filename: str) -> bytes:
    """Download a gzipped IDX file from Zalando's Fashion-MNIST mirrors."""
    last_err: Exception | None = None
    for base in _BASE_URLS:
        url = f"{base}/{filename}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.read()
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed to download {filename} from all mirrors: {last_err}")


def _parse_idx_images(gz_bytes: bytes) -> np.ndarray:
    """Parse gzipped IDX3 uint8 image bytes into shape (N, 28, 28)."""
    raw = gzip.decompress(gz_bytes)
    magic, count, rows, cols = struct.unpack(">IIII", raw[:16])
    if magic != 2051:
        raise ValueError(f"Unexpected IDX image magic number: {magic}")
    arr = np.frombuffer(raw[16:], dtype=np.uint8)
    return arr.reshape(count, rows, cols)


def _parse_idx_labels(gz_bytes: bytes) -> np.ndarray:
    """Parse gzipped IDX1 uint8 label bytes into shape (N,)."""
    raw = gzip.decompress(gz_bytes)
    magic, count = struct.unpack(">II", raw[:8])
    if magic != 2049:
        raise ValueError(f"Unexpected IDX label magic number: {magic}")
    return np.frombuffer(raw[8:], dtype=np.uint8).reshape(count)


def download_and_prepare_dataset(
    dataset_path: Path = DATASET_PATH,
    train_limit: int = 20000,
    test_limit: int = 5000,
    seed: int = 42,
) -> Path:
    """
    Download Fashion-MNIST IDX files and store a stratified subset in .npz format.

    Keeping a stratified 20,000 train / 5,000 test subset balances high accuracy
    with fast local training (< 15s) and compact repository size.
    """
    dataset_path.parent.mkdir(parents=True, exist_ok=True)

    x_train_full = _parse_idx_images(_download_bytes(_FILES["train_images"]))
    y_train_full = _parse_idx_labels(_download_bytes(_FILES["train_labels"]))
    x_test_full = _parse_idx_images(_download_bytes(_FILES["test_images"]))
    y_test_full = _parse_idx_labels(_download_bytes(_FILES["test_labels"]))

    rng = np.random.default_rng(seed)

    def _stratified_sample(x: np.ndarray, y: np.ndarray, limit: int) -> tuple[np.ndarray, np.ndarray]:
        if limit <= 0 or limit >= len(y):
            return x, y
        per_class = limit // len(CLASS_NAMES)
        chosen: list[np.ndarray] = []
        for cls_idx in range(len(CLASS_NAMES)):
            cls_indices = np.where(y == cls_idx)[0]
            picked = rng.choice(cls_indices, size=min(per_class, len(cls_indices)), replace=False)
            chosen.append(picked)
        idx = np.concatenate(chosen)
        rng.shuffle(idx)
        return x[idx], y[idx]

    x_train, y_train = _stratified_sample(x_train_full, y_train_full, train_limit)
    x_test, y_test = _stratified_sample(x_test_full, y_test_full, test_limit)

    np.savez_compressed(
        dataset_path,
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
    )
    return dataset_path


def load_fashion_mnist(
    dataset_path: Path = DATASET_PATH,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load Fashion-MNIST arrays (x_train, y_train, x_test, y_test) from disk.

    Downloads the dataset automatically if data/fashion_mnist.npz is missing.
    """
    if not dataset_path.exists():
        download_and_prepare_dataset(dataset_path=dataset_path)

    with np.load(dataset_path) as data:
        return (
            data["x_train"],
            data["y_train"],
            data["x_test"],
            data["y_test"],
        )


if __name__ == "__main__":
    out_path = download_and_prepare_dataset()
    x_tr, y_tr, x_te, y_te = load_fashion_mnist(out_path)
    print(f"Saved Fashion-MNIST dataset to {out_path}")
    print(f"Train shape: {x_tr.shape}, Test shape: {x_te.shape}, Classes: {len(CLASS_NAMES)}")
