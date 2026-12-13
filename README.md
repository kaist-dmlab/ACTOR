# Training-Free Active Test-Time Adaptation for Vision-Language Models

This repository is the official PyTorch implementation of the following paper. 

> **Training-Free Active Test-Time Adaptation for Vision-Language Models** <br>
> Jihwan Bang, Sumyeong Ahn, Hwanjun Song, Jae-Gil Lee <br> 
> NeurIPS 2026 <br>

ACTOR is a plug-and-play module for *Active VLM-TTA*. A CLIP-based test-time adaptation
method processes the test stream one image at a time. ACTOR:

1. flags uncertain predictions (normalised entropy > `tau_u`);
2. corrects each one by retrieving the two most similar previously labelled test images. The
   correction is accepted only if both images agree on the label and their mean similarity
   is > `tau_r`;
3. otherwise, requests the label from an annotator while the budget (10% of the stream)
   lasts. The label arrives `latency` steps later, and only future samples can use it.

Once the budget is exhausted, the 1-NN label is used if it is among the top-5 classes of
the base model.

ACTOR only post-processes predictions and never changes the state of the base method.
Each runner therefore evaluates a method with and without ACTOR in a single pass, on the
same test stream.

## Installation

```bash
conda create -n actor python=3.7 -y && conda activate actor
pip install -r requirements.txt   # torch 1.12.1 / torchvision 0.13.1 (CUDA 11.3)
```

The CLIP weights (RN50, ViT-B/16) are downloaded automatically to `~/.cache/clip`.

## Data

Follow [docs/DATASETS.md](docs/DATASETS.md) (the CoOp/TDA layout) and put every dataset
under one root, e.g. `$DATA`:

```
$DATA/imagenet  imagenet-adversarial  imagenetv2  imagenet-rendition  imagenet-sketch
      caltech-101  dtd  eurosat  fgvc_aircraft  food-101  oxford_flowers  oxford_pets
      stanford_cars  sun397  ucf101
```

Dataset ids used by the scripts:

| Benchmark | Dataset ids |
|---|---|
| OOD | `I` (ImageNet), `A` (ImageNet-A), `V` (ImageNet-V2), `R` (ImageNet-R), `S` (ImageNet-Sketch) |
| Cross-domain | `fgvc`, `caltech101`, `stanford_cars`, `dtd`, `eurosat`, `oxford_flowers`, `food101`, `oxford_pets`, `sun397`, `ucf101` |

## Running

### Single runs

```bash
# Zero-shot, TDA-dagger and TDA, each with and without ACTOR (one pass)
python run_training_free.py --dataset dtd --backbone RN50 --seed 1 --data-root $DATA --out results

# TPT with and without ACTOR
python run_tpt.py --dataset dtd --backbone RN50 --seed 1 --data-root $DATA --out results

# C-TPT with and without ACTOR
python run_tpt.py --dataset dtd --backbone RN50 --seed 1 --data-root $DATA --out results --ctpt
```

Each run writes `results/<backbone>/<dataset>/<runner>_seed<s>.json` with the accuracies
of the base method and of base + ACTOR, the ACTOR statistics (certain / corrected /
queried / fallback / kept) and the settings used.

Useful options:

| Option | Runner | Description |
|---|---|---|
| `--backbone {RN50,ViT-B/16}` | both | CLIP backbone |
| `--seed` | both | order of the test stream and of the random views |
| `--budget`, `--tau-u`, `--tau-r`, `--min-memory`, `--fallback-topk`, `--latency` | both | ACTOR hyper-parameters |
| `--gpu-aug` | `run_training_free.py` | original view + 63 random crop/flip views generated on the GPU |
| `--ctpt`, `--lambda-term` | `run_tpt.py` | C-TPT and its weight |
| `--ctx-init`, `--lr`, `--n-views` | `run_tpt.py` | TPT initial context, learning rate and number of views |

### Tables 1 and 2

Every cell of Tables 1 and 2 is one (runner, backbone, dataset) run with seeds 1, 2 and 3.
The defaults of the runners are the settings of the tables (see below). The only extra
flag is `--gpu-aug` for the training-free runner with ViT-B/16 on ImageNet (`I`).

```bash
OOD="I A V R S"
CD="fgvc caltech101 stanford_cars dtd eurosat oxford_flowers food101 oxford_pets sun397 ucf101"

for bb in RN50 ViT-B/16; do
  for ds in $OOD $CD; do
    for seed in 1 2 3; do
      extra=""
      if [ "$bb" = "ViT-B/16" ] && [ "$ds" = "I" ]; then extra="--gpu-aug"; fi
      python run_training_free.py --dataset $ds --backbone $bb --seed $seed --data-root $DATA --out results $extra
      python run_tpt.py --dataset $ds --backbone $bb --seed $seed --data-root $DATA --out results
      python run_tpt.py --dataset $ds --backbone $bb --seed $seed --data-root $DATA --out results --ctpt
    done
  done
done
```

The runs are independent, so they can be spread over several GPUs with
`CUDA_VISIBLE_DEVICES`. We ran them with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`.

### Settings

| | |
|---|---|
| ACTOR | `tau_u=0.2` (entropy / log2 C), `tau_r=0.85`, 2 retrieved neighbours, warm-up `N=5`, budget 10% of the stream, latency 1, fallback top-5 |
| Seeds | 1, 2, 3 |
| Views (Zero-shot, TDA-dagger, TDA) | ImageNet-A/V/R/S: original view + 63 AugMix views, averaged over the 10% most confident views; other datasets: one centre-cropped view. ViT-B/16 on ImageNet: original view + 63 GPU crop/flip views (`--gpu-aug`), the original view for Zero-shot |
| Zero-shot / TDA-dagger | unified template `"a photo of {}"` |
| TDA | per-dataset templates and cache hyper-parameters of TDA ([configs/tda](configs/tda)) |
| TPT | one AdamW step (lr 5e-3) on the 10% most confident of 63 AugMix views + the original view; initial context `"a photo of a"` (`"a photo of"` for RN50 on the cross-domain datasets) |
| C-TPT | TPT loss - lambda * ATFD; lambda = 20 on ImageNet and its variants, 50 on the cross-domain datasets |
| ACTOR features | Zero-shot / TDA: CLIP image feature of the (averaged) view; TPT / C-TPT: mean feature of the selected confident views |

Implementation notes:
- The text encoder of TPT / C-TPT runs only up to the longest prompt and uses gradient
  checkpointing for 1000-class prompts. Both save time and memory. CLIP's text transformer
  is causal, so the output is the same as with the full 77-token pass.
- The random views of sample *i* are seeded by (seed, *i*), so results do not depend on the
  number of data-loader workers (`TDA_NUM_WORKERS`, default 16).

## Code structure

```
actor/actor.py           ACTOR (uncertainty gate, retrieval correction, budgeted queries, fallback)
tta/tda.py               TDA positive / negative caches
tta/tpt.py               TPT / C-TPT prompt tuning
tta/common.py            data loading, views, text classifiers
run_training_free.py     Zero-shot / TDA-dagger / TDA (+ ACTOR)
run_tpt.py               TPT / C-TPT (+ ACTOR)
configs/tda/             TDA hyper-parameters per dataset
clip/, datasets/         CLIP and dataset loaders
```

## Acknowledgements

This code is built on [TDA](https://github.com/kdiAAA/TDA) and
[C-TPT](https://github.com/hee-suk-yoon/C-TPT). The training-free pipeline (cache model,
dataset loaders, per-dataset configurations) follows TDA, and the prompt-tuning pipeline
follows C-TPT and [TPT](https://github.com/azshue/TPT). We also use
[CLIP](https://github.com/openai/CLIP) and the dataset code of
[CoOp](https://github.com/KaiyangZhou/CoOp). We thank the authors for releasing their code.
See [LICENSE](LICENSE) for the third-party licences.

## Citation

```bibtex
@inproceedings{bang2026training,
  title     = {Training-Free Active Test-Time Adaptation for Vision-Language Models},
  author    = {Bang, Jihwan and Ahn, Sumyeong and Song, Hwanjun and Lee, Jae-Gil},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```
