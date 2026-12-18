# Transfer learning with few labels

This project compares four pretrained image encoders when only 1%, 10% or 100% of the training labels are available. It covers CLIP, DINOv2, SimCLR and a supervised ResNet-50, with linear probes, kNN, zero-shot prompts and fine-tuning. It also repeats 27 published numbers, of which 23 agree within 1 point, and measures how far a random split overstates the results on photos of rice diseases.

## Main results

To write the tables to `results/tables`, run `uv run src/report.py`. Scores are accuracy in percent, mean per-class accuracy on Oxford Pets.

- **Frozen features with 1% of the labels.** The DINOv2 linear probe leads on all four datasets. On CIFAR-100 it scores 80.5, against 62.7 for CLIP, 47.7 for the supervised ResNet-50 and 40.7 for SimCLR.
- **Fine-tuning.** It beats the linear probe in all 18 cells that have both. With all labels on Paddy Doctor, DINOv2 reaches 91.0 (probe 81.7), CLIP 89.8 (78.8) and the supervised ResNet-50 88.0 (77.2).
- **Published numbers.** 23 of 27 agree within 1 point. The three SimCLR Table B.5 cells that differ more agree within 0.9 points with the values that Ericsson et al. (2021) measured for SimCLR and a supervised ResNet-50.
- **Random splits on Paddy Doctor.** The macro F1 of DINOv2 falls from 89.7 with random photos held out to 81.2 with whole bursts and 41.7 with whole sessions.
- **Zero-shot CLIP on Paddy Doctor.** ViT-B/16 scores 7.1%, below the 10% of a random guess.

## Set up

You need Linux, an NVIDIA GPU with 12 GB of memory, about 20 GB of disk space, and [uv](https://docs.astral.sh/uv/).

1. Create the environment:

	```bash
	uv sync --locked
	```

2. Download the weights of DINOv2, SimCLR and the supervised ResNet-50, and check them. CLIP downloads its own weights on first use.

	```bash
	mkdir -p model/pretrained && cd model/pretrained
	curl -LO https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth
	curl -LO https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth
	curl -LO https://download.pytorch.org/models/resnet50-0676ba61.pth
	curl -L -o simclr_rn50_1000ep_vissl.torch https://dl.fbaipublicfiles.com/vissl/model_zoo/simclr_rn50_1000ep_simclr_8node_resnet_16_07_20.afe428c7/model_final_checkpoint_phase999.torch
	sha256sum -c <<-EOF
	0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73  dinov2_vitb14_pretrain.pth
	b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9  dinov2_vits14_pretrain.pth
	0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a  resnet50-0676ba61.pth
	851c1ec639a4e20dac39402b78d63e341e702a7900be1794d8ef77ee4283db7d  simclr_rn50_1000ep_vissl.torch
	EOF
	cd ../..
	```

3. Download Paddy Doctor. CIFAR-10, CIFAR-100 and Oxford-IIIT Pets download themselves on first use.

	```bash
	uv run src/fetch_paddy.py
	```

## Build the tables and figures

The tables and figures are not part of this repository. To build them from the stored results, run one script. It needs no GPU and no dataset.

```bash
uv run src/report.py
```

The tables go to `results/tables` as CSV and LaTeX. The LaTeX tables need the packages `booktabs` and `adjustbox`. The figures go to `results/figures` as PDF and PNG, next to a [caption for each](results/figures/README.md).

## Run the experiments again

Every script skips the runs that are already in `results/`. The test predictions are not part of this repository, and `src/intervals.py` needs them. On a fresh clone, delete the stored runs first:

```bash
rm -r results/few_label.csv results/ablation.csv results/finetune
```

To repeat the other experiments as well, also delete `reproduction.csv`, `zero_shot.csv` and `group_split.csv`. `src/extract.py` skips the features that exist in `data/embeddings`.

Run the scripts in this order:

| Script | What it does | Output in `results/` |
|---|---|---|
| `src/splits.py` | Counts the images of every labelled subset | `label_subsets.csv` |
| `src/extract.py` | Stores the features of every dataset and encoder | `extraction/` |
| `src/reproduce.py` | Repeats 21 published linear-probe numbers | `reproduction.csv`, `reproduction_summary.csv` |
| `src/zeroshot.py` | Repeats 6 published zero-shot numbers of CLIP and tests it on Paddy Doctor | `zero_shot.csv` |
| `src/few_label.py` | Trains linear probes and kNN on 1%, 10% and 100% of the labels | `few_label.csv` |
| `src/ablation.py` | Changes the feature layer or its normalisation | `ablation.csv` |
| `src/group_split.py` | Holds out random photos, bursts or whole sessions of Paddy Doctor | `group_split*.csv` |
| `src/finetune.py` | Fine-tunes whole encoders | `finetune/` |
| `src/intervals.py` | Computes confidence intervals from the stored predictions | `intervals.csv`, `datasets.csv`, `paddy_confusion.csv` |
| `src/report.py` | Writes every table and figure | `tables/`, `figures/` |

On a shared RTX A6000, `finetune.py` takes about 18 GPU hours and the other scripts about 14 hours together. Two processes can share the work of `finetune.py`, which then ends in about 9.5 hours:

```bash
CUDA_VISIBLE_DEVICES=0 uv run src/finetune.py --backbones dinov2_vitb14 sup_rn50
CUDA_VISIBLE_DEVICES=1 uv run src/finetune.py --backbones clip_vitb16 scratch_rn50
```

`configs/paddy_split.csv` holds the train and test split of Paddy Doctor. `src/paddy_split.py` builds it again.

To run the tests, use `uv run pytest`. They need a GPU.

## What the numbers do not show

- **Repeatability.** The stored tables are older than the last change to the solver, which removed the effect of the CPU thread count. A new run can differ from them by about 0.1 points. With 1% of the labels on Paddy Doctor, a single run can move by 2 points.
- **Uncertainty.** At 100% of the labels all seeds train on the same images. The tables then show an interval over the test images instead of the spread over the seeds.
- **Paddy Doctor.** The photos were taken in bursts, so the split keeps each burst on one side. One group of 269 look-alike photos makes up 13% of the test set. The dataset records no capture session, so a pair of variety and age stands in for it.
- **Fairness.** DINOv2 and CLIP saw far more images before this project than SimCLR and the supervised ResNet-50. Their lead does not come from the training method alone.
- **Learning rates.** Fine-tuning chooses its rate on seed 0 only. On Paddy Doctor that choice holds out single photos, not bursts. With whole bursts held out at 10% of the labels, all three encoders chose another rate, and the test accuracy changed by +0.5 to +1.1 points.
- **Times.** The GPUs were shared with other jobs, so every time is an upper bound.

## Sources

- The encoders come from [CLIP](https://github.com/openai/CLIP), [DINOv2](https://github.com/facebookresearch/dinov2), [VISSL](https://github.com/facebookresearch/vissl) (SimCLR) and [torchvision](https://github.com/pytorch/vision) (supervised ResNet-50).
- `knn_predict` in `src/classifiers.py` follows `dinov2/eval/knn.py`. The zero-shot prompts in `configs/zeroshot.yaml` come from `data/prompts.md` of the CLIP repository.
- Paddy Doctor comes from a [copy on Hugging Face](https://huggingface.co/datasets/anthony2261/paddy-disease-classification). The card of that copy states no licence, so the photos are not part of this repository.
