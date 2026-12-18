"""Folders of the project. Downloaded files and files the project produces never share a folder."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RAW_DATA = ROOT / "data" / "raw"  # downloaded datasets
EMBEDDINGS = ROOT / "data" / "embeddings"  # written by extract.py
PREDICTIONS = ROOT / "data" / "predictions"  # test predictions of every run, written with the result tables
PRETRAINED = ROOT / "model" / "pretrained"  # downloaded weights
CHECKPOINTS = ROOT / "model" / "checkpoints"  # written by finetune.py
CONFIGS = ROOT / "configs"
RESULTS = ROOT / "results"  # results of every run, tracked by git. report.py writes untracked tables and figures here
