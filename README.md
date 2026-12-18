# Transfer learning with few labels

This project compares four pretrained image encoders (CLIP, DINOv2, SimCLR and a supervised ResNet-50) when only 1%, 10% or 100% of the training labels are available. It uses linear probes, kNN, zero-shot CLIP and fine-tuning on CIFAR-10, CIFAR-100, Oxford-IIIT Pets and Paddy Doctor. The report is [report/report.pdf](report/report.pdf). The slides are [report/slides.pdf](report/slides.pdf), and the recorded talk is on [Google Drive](https://drive.google.com/file/d/1LR-cqtG7i1jXaTGrv57rXwZ2mDqLKO9B/view).

## Requirements

Linux, an NVIDIA GPU with 12 GB of memory and a driver for CUDA 13, about 20 GB of disk space, git and [uv](https://docs.astral.sh/uv/). uv installs Python 3.11.

## Install

This also fetches the pinned `clip` and `dinov2` packages from GitHub.

```bash
uv sync --locked
```

## Rebuild the tables and figures

`results/` holds the stored runs. This command writes 9 tables to `results/tables/` and 6 figures to `results/figures/`. It needs no GPU, no weights and no dataset.

```bash
uv run src/report.py
```

The LaTeX tables need the packages `booktabs` and `adjustbox`. The figure captions are in [results/figures/README.md](results/figures/README.md).

## Run the experiments again

Download the weights of DINOv2, SimCLR and the supervised ResNet-50, and check them. CLIP downloads and checks its own weights on first use.

```bash
mkdir -p model/pretrained && cd model/pretrained
curl -LO https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth
curl -LO https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth
curl -LO https://download.pytorch.org/models/resnet50-0676ba61.pth
curl -L -o simclr_rn50_1000ep_vissl.torch https://dl.fbaipublicfiles.com/vissl/model_zoo/simclr_rn50_1000ep_simclr_8node_resnet_16_07_20.afe428c7/model_final_checkpoint_phase999.torch
sha256sum -c <<EOF
0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73  dinov2_vitb14_pretrain.pth
b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9  dinov2_vits14_pretrain.pth
0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a  resnet50-0676ba61.pth
851c1ec639a4e20dac39402b78d63e341e702a7900be1794d8ef77ee4283db7d  simclr_rn50_1000ep_vissl.torch
EOF
cd ../..
```

Download Paddy Doctor. CIFAR-10, CIFAR-100 and Oxford-IIIT Pets download themselves to `data/raw/` on first use.

```bash
uv run src/fetch_paddy.py
```

The test predictions are not tracked, and `intervals.py` needs them. On a fresh clone, delete the stored runs that `intervals.py` reads:

```bash
rm -rf results/few_label.csv results/ablation.csv results/finetune
```

To repeat every experiment, delete the other stored runs as well:

```bash
rm -f results/reproduction.csv results/zero_shot.csv results/group_split.csv
```

Run the scripts from the repository root, in this order. `reproduce.py`, `zeroshot.py`, `few_label.py`, `ablation.py`, `group_split.py` and `finetune.py` skip the runs already stored in `results/`. `extract.py` skips the features already in `data/embeddings/`, so on a fresh clone it extracts everything and rewrites `results/extraction/`.

```bash
uv run src/splits.py                         # 1. image counts of every labelled subset
uv run src/extract.py                        # 2. features of every dataset and encoder (GPU)
uv run src/reproduce.py                      # 3. 21 published linear-probe numbers (GPU)
uv run src/zeroshot.py                       # 4. 6 published zero-shot numbers, plus Paddy Doctor (GPU)
uv run src/few_label.py                      # 5. linear probe and kNN with 1%, 10%, 100% labels (GPU)
uv run src/ablation.py                       # 6. change the feature layer or its normalisation (GPU)
OMP_NUM_THREADS=1 uv run src/group_split.py  # 7. Paddy Doctor split by photo, burst or session (GPU)
uv run src/finetune.py                       # 8. fine-tune whole encoders (GPU)
uv run src/intervals.py                      # 9. confidence intervals from the test predictions
uv run src/report.py                         # 10. tables and figures
```

Features go to `data/embeddings/`, test predictions to `data/predictions/`, and the seed-0 fine-tuned weights to `model/checkpoints/`.

On a shared RTX A6000, `finetune.py` takes at most about 18 GPU hours and the other scripts about 14 hours together. Two processes on two GPUs can share the fine-tuning, which then ends in about 9.5 hours:

```bash
CUDA_VISIBLE_DEVICES=0 uv run src/finetune.py --backbones dinov2_vitb14 sup_rn50
CUDA_VISIBLE_DEVICES=1 uv run src/finetune.py --backbones clip_vitb16 scratch_rn50
```

- Two scripts must not write the same CSV at the same time.
- The stored CSVs are older than the last change to the solver. A new run can differ from them by about 0.1 points, and a single run with 1% of the labels on Paddy Doctor by up to 2 points.
- `configs/paddy_split.csv` holds the train and test split of Paddy Doctor. `src/paddy_split.py` builds it again.

## Tests

The tests need a GPU but no dataset and no weights.

```bash
uv run pytest
```

## Sources

- The encoders come from [CLIP](https://github.com/openai/CLIP), [DINOv2](https://github.com/facebookresearch/dinov2), [VISSL](https://github.com/facebookresearch/vissl) (SimCLR) and [torchvision](https://github.com/pytorch/vision) (supervised ResNet-50). Their licences are not recorded in this repository.
- `knn_predict` in `src/classifiers.py` follows `dinov2/eval/knn.py`. The zero-shot prompts in `configs/zeroshot.yaml` come from `data/prompts.md` of the CLIP repository.
- Paddy Doctor comes from a [copy on Hugging Face](https://huggingface.co/datasets/anthony2261/paddy-disease-classification) of the Kaggle competition data. The card of that copy states no licence, so the photos are not part of this repository.
