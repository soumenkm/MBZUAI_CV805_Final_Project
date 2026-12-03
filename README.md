# What Should a VLM Remember? Memory Replacement under Recurring Domain Shifts

CV805 (Life-long Learning) final project, MBZUAI.

We study test-time adaptation of a frozen CLIP model with a small cache of past test images and their zero-shot labels. When the domains recur and the cache is full, one entry must be removed (the eviction rule). We compare zero-shot CLIP, FIFO, the entropy rule of TDA, an oracle, a true-label reference and our rule, Counterfactual Memory Replacement (CMR), on Office-Home with a stream where every domain appears twice.

## Repository structure

```
MBZUAI_CV805_Final_Project/
├── src/
│   ├── config.py        # config variables only: domains, split fractions, CLIP model name, prompt template
│   ├── data.py          # OfficeHomeDataset: lists the images, splits each domain into visit-1 / visit-2 / held-out, builds the stream
│   ├── models.py        # CacheModel: feature extraction with frozen CLIP, zero-shot scores, cache readout (sum or mean),
│   │                    #   admission, eviction rules (fifo, entropy, oracle, cmr), CMR harm (fast and slow versions)
│   ├── experiments.py   # Experiments: runs every method over the stream, measures held-out accuracy at each segment end,
│   │                    #   saves one json file per run in outputs/runs/
│   ├── analysis.py      # Analysis: reads the saved runs, computes the metrics, saves tables and figures, paired differences
│   └── demo.py          # Demo: a short run of zero-shot, entropy and CMR with sample inputs and outputs
├── data/                # Office-Home images and the saved CLIP features (not in the repo, see below)
├── models/              # CLIP weights (not in the repo, see below)
├── outputs/             # runs, tables, figures and the demo output (created by the code)
├── requirements.txt
└── README.md
```

Each file in `src/` has one class and a `main()` function that runs under `if __name__ == "__main__"`. There is no command line argument: the settings are changed directly in `main()` or in the `__main__` block. All paths are relative to the project root, so **every script must be run from the project root**.

## Installation

Python 3.10 or newer is needed (the code uses `int | None` type hints).

```bash
git clone https://github.com/soumenkm/MBZUAI_CV805_Final_Project.git
cd MBZUAI_CV805_Final_Project
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For a GPU, install the PyTorch build that matches your CUDA version first, following https://pytorch.org/get-started/locally/, and then run `pip install -r requirements.txt`. The code also runs on CPU, but the feature extraction is slow.

Dependencies: `torch`, `torchvision`, `open_clip_torch`, `numpy`, `pandas`, `matplotlib`, `tqdm`, `pillow` (see `requirements.txt`).

## Data

1. Download Office-Home from the official page: https://www.hemanthdv.org/officeHomeDataset.html
2. Unzip it and rename the folder to `OfficeHomeDataset`, so that the layout is:

```
data/OfficeHomeDataset/
├── Art/
│   ├── Alarm_Clock/
│   └── ...            (65 class folders)
├── Clipart/
├── Product/
└── Real World/
```

The folder names must be exactly `Art`, `Clipart`, `Product` and `Real World`, as in `src/config.py`.

## CLIP weights

We use CLIP ViT-B/16 with the OpenAI weights through `open_clip`. `models.py` loads the weights from a local file, so download them once into `models/`:

```bash
huggingface-cli download timm/vit_base_patch16_clip_224.openai open_clip_pytorch_model.bin \
    --local-dir models/vit_base_patch16_clip_224.openai
```

This gives `models/vit_base_patch16_clip_224.openai/open_clip_pytorch_model.bin`. (`huggingface-cli` comes with `huggingface_hub`, which is installed with `open_clip_torch`.)

## How to run

All commands are run from the project root.

**1. Extract the CLIP features (once).** CLIP is frozen, so the image and text features never change. They are extracted once and saved in `data/features_vitb16.pt`. Every later run uses only these saved features.

```bash
python -c "import sys; sys.path.insert(0, 'src'); from data import OfficeHomeDataset; from models import CacheModel; CacheModel().extract_features(OfficeHomeDataset())"
```

Running the demo (step 2) also extracts the features if the file does not exist.

**2. Demo (a few minutes).** Runs zero-shot, entropy and CMR on a short stream and prints the online accuracy and 10 sample predictions.

```bash
python src/demo.py
```

**3. All experiments.** Runs every method on the 3 domain orders (ACPR, RPCA, CRAP) with 3 seeds and 50% of each segment. Each run is saved as `outputs/runs/<method>_<order>_seed<seed>_frac0.5.json`. A run that already exists is skipped, so the script can be stopped and started again.

```bash
python src/experiments.py
```

The method list is the `runs` list in the `__main__` block of `experiments.py`: zero-shot, unbounded (sum and mean readout), FIFO, entropy, oracle, CMR, true labels, and the budget sweep (entropy and CMR with 2 and 5 slots per class).

**4. Tables and figures.**

```bash
python src/analysis.py
```

This saves the tables in `outputs/tables/` (zero-shot statistics and the main results per order) and the figures in `outputs/figures/` (online accuracy over the stream, cache composition, domain examples). It also prints the paired differences between CMR and entropy pooled over the 9 runs.

**5. Check of the fast CMR harm (optional).**

```bash
python src/models.py
```

This compares the fast CMR harm with the slow version that rebuilds every swapped cache, and prints the largest difference and how often both pick the same entry.

## Demo: sample input and output

**Input:** a stream of Office-Home images in the order Art, Clipart, Product, Real World, visited twice, with 10% of each segment (seed 0). Each image is predicted first, and then the cache is updated.

**Output:** the online accuracy of each method, and for the last 10 stream images: the image file, its true class and the class predicted by each method. The output is printed and also saved in `outputs/demo/demo_output.txt`. The format is:

```
Stream: order ACPR, seed 0, frac 0.1, <number of images> images

Online accuracy (%)
  zero_shot  <accuracy>
  entropy    <accuracy>
  cmr        <accuracy>

Sample predictions (input image -> true class | zero_shot | entropy | cmr)
  <domain>/<class>/<image>.jpg -> <true class> | <prediction> | <prediction> | <prediction>
  ...
```

See `outputs/demo/demo_output.txt` for the output of our run.

## Credits

- **OpenCLIP** (https://github.com/mlfoundations/open_clip): we use it to load CLIP ViT-B/16 with the OpenAI weights and its tokenizer, only for the feature extraction in `models.py`. We don't change it.
- **CLIP** (Radford et al., 2021): the frozen model and its weights.
- **Tip-Adapter** (Zhang et al., 2022) and **TDA** (Karmanov et al., 2024): our cache readout follows Tip-Adapter, and our entropy rule follows the admission and eviction of TDA. We wrote our own implementation and don't use their code.
- **Office-Home** (Venkateswara et al., 2017): the dataset.

All other code (the stream, the eviction rules, CMR, the experiments and the analysis) is our own.
