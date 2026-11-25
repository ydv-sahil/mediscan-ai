"""
MediScan AI - dataset downloader.

Downloads the two public datasets used to train the models:

1. Brain Tumor MRI Dataset (Msoud Nickparvar, Kaggle) - 7,023 MRI images, 4 classes
   (glioma, meningioma, pituitary, no tumor). Fetched from its Hugging Face mirror
   so no Kaggle account/API key is needed.
2. ECG Images Dataset of Cardiac Patients (Khan & Hussain, Mendeley Data, 2021,
   DOI 10.17632/gwbz3fsgp8.2) - 928 12-lead ECG images, 4 classes
   (normal, abnormal heartbeat, myocardial infarction, history of MI).

Usage:  python download_data.py            (both)
        python download_data.py brain|ecg   (one)
Data goes to ./data unless MEDISCAN_DATA is set.
"""
import os
import sys
import zipfile
from pathlib import Path

import requests

DATA_DIR = Path(os.environ.get("MEDISCAN_DATA", Path(__file__).parent / "data"))
BRAIN_HF_REPO = "Cayanaaa/BrainTumorDatasets"   # mirror of the Kaggle dataset, official train/test split
BRAIN_CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
ECG_URL = "https://data.mendeley.com/public-api/zip/gwbz3fsgp8/download/2"


def download_brain():
    """Fetch the 2 parquet shards and unpack them to brain_mri/{Training,Testing}/<class>/."""
    import io

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from PIL import Image

    out = DATA_DIR / "brain_mri"
    for split, folder in [("train", "Training"), ("test", "Testing")]:
        print(f"[brain] downloading {split} shard from {BRAIN_HF_REPO}")
        f = hf_hub_download(BRAIN_HF_REPO, f"multiclass/{split}-00000-of-00001.parquet",
                            repo_type="dataset", local_dir=DATA_DIR / "brain_parquet")
        table = pq.read_table(f).to_pylist()
        for i, row in enumerate(table):
            cls = BRAIN_CLASSES[row["label"]]
            dest = out / folder / cls
            dest.mkdir(parents=True, exist_ok=True)
            img = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
            img.save(dest / f"{cls}_{i:05d}.jpg", quality=95)
        print(f"[brain] {folder}: {len(table)} images")
    print("[brain] done")


def download_ecg():
    out = DATA_DIR / "ecg_images"
    out.mkdir(parents=True, exist_ok=True)
    zpath = DATA_DIR / "ecg_images.zip"
    if not zpath.exists():
        print(f"[ecg] downloading Mendeley dataset -> {zpath}")
        with requests.get(ECG_URL, stream=True, timeout=60) as r:
            r.raise_for_status()
            tmp = zpath.with_suffix(".part")
            done = 0
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
                    done += len(chunk)
                    if done % (50 << 20) < (1 << 20):
                        print(f"[ecg]   {done >> 20} MB")
            tmp.rename(zpath)
    print("[ecg] extracting")
    with zipfile.ZipFile(zpath) as z:
        z.extractall(out)
    # the Mendeley archive may contain nested zips
    for inner in list(out.rglob("*.zip")):
        with zipfile.ZipFile(inner) as z:
            z.extractall(inner.parent)
        inner.unlink()
    print("[ecg] done")


if __name__ == "__main__":
    which = sys.argv[1:] or ["brain", "ecg"]
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if "brain" in which:
        download_brain()
    if "ecg" in which:
        download_ecg()
