"""Download the Paddy Doctor images and store them in the layout of the Kaggle competition.

The Hugging Face copy needs no login. Its card names the competition as the source and states no
licence, so keep the images out of the repository. The split of paddy_split.py belongs to this copy.
"""

import json

import pandas as pd
import pyarrow.parquet as pq
from torch.hub import download_url_to_file

from paths import RAW_DATA

URL = (
    "https://huggingface.co/datasets/anthony2261/paddy-disease-classification/resolve/"
    "774edfc6bf92e9ca0ad29aeb5c1eccf4e9968182/data/"
)
SHARDS = {  # file name -> SHA-256
    "train-00000-of-00002-a929229f3aaf7166.parquet": "b7d85ebcb8b31302dce063b51073fdd61b4c21f269bf9e2db8721131038a9955",
    "train-00001-of-00002-4c2a20b9469e90df.parquet": "7b7a964506db0efe0526223d8863d733a8bc85cbb4ce819414be97636bf8128b",
}


def class_names(schema_metadata: dict[bytes, bytes], column: str) -> list[str]:
    return json.loads(schema_metadata[b"huggingface"])["info"]["features"][column]["names"]


def main() -> None:
    folder = RAW_DATA / "paddy"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, sha256 in SHARDS.items():
        shard = folder / name
        download_url_to_file(URL + name, str(shard), hash_prefix=sha256)
        file = pq.ParquetFile(shard)
        labels, varieties = (class_names(file.schema_arrow.metadata, column) for column in ("label", "variety"))
        for batch in file.iter_batches(batch_size=256):
            for row in batch.to_pylist():
                image_id, label = row["image"]["path"], labels[row["label"]]
                target = folder / "train_images" / label / image_id
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(row["image"]["bytes"])
                rows.append((image_id, label, varieties[row["variety"]], row["age"]))
        shard.unlink()
    table = pd.DataFrame(rows, columns=["image_id", "label", "variety", "age"])
    table.sort_values("image_id").to_csv(folder / "train.csv", index=False)
    print(f"{len(table)} images, {table['label'].nunique()} classes")


if __name__ == "__main__":
    main()
