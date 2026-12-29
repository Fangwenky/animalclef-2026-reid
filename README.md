# AnimalCLEF 2026: reproducible animal identity discovery

Code, experiment records, Colab verification benchmark, and a [Chinese paper](paper/main.tex) ([v1 PDF snapshot](paper/animalclef2026_paper.pdf)) for the [AnimalCLEF 2026 Kaggle competition](https://www.kaggle.com/competitions/animal-clef-2026). The task is to group test photographs by individual animal across four species. Three species provide labelled reference images; Texas horned lizards do not. The official metric aggregates Adjusted Rand Index (ARI) across species. The best recorded v1 submission scores **0.30642 public / 0.39072 private ARI**.

## What changed in v2 (P0 + P1 upgrade)

- **Engineering & reproducibility (P0)**:
  - Fixed GPU device selection (`--device auto|cuda|mps|cpu`; auto now selects CUDA before MPS/CPU instead of silently falling back to CPU on NVIDIA GPUs).
  - Pinned Hugging Face commit revisions for `MegaDescriptor-T-224`, `MegaDescriptor-L-384`, and `MiewID-msv3`, added manifest SHA-256 and norm/finiteness checks on feature caches, and eliminated fusion-weight string collisions (`0.501` vs `0.504`).
  - Made local similarity scoring strictly idempotent and non-mutating, upgraded SIFT matching (`experiments/sift_probe.py`, `experiments/build_sift_cache.py`) to order-invariant symmetric mutual RootSIFT + RANSAC homography inliers/coverage with `--split-scope` pool isolation, and added positive-`neighbors` / single-image guards.
  - Separated metric-free deployment configs (`configs/`) from immutable validation reports (`results/`), annotated historical provenance in legacy JSONs, and added `scripts/verify_repo.py` + GitHub Actions CI.
- **Validation & P1 algorithm upgrades (verified offline on synthetic fixtures; real competition gains to be benchmarked on Colab GPU)**:
  - Side-by-side **per-species ARI**, **three-species macro ARI**, and **pooled ARI**, plus pre-/post-anchor merge/split diagnostics, `recall_at_1/5`, `wrong_known_attach_rate`, leak-free multi-seed validation (`--seeds`) with plateau-aggregated `--export-config`, and `--match-test-size`.
  - Added `MegaDescriptor-L-384` support, EXIF orientation handling + aspect-preserving `--preprocess letterbox`, optional foreground crop manifests (`experiments/crop_animals.py`, explicitly no horizontal-flip TTA for asymmetric animal markings), and species-adaptive fusion weights.
  - Added species mean-centering, conservative k-reciprocal Jaccard re-ranking, multi-prototype / top-$m$ reference aggregation (`--attach-agg topm|prototype`), conflict-aware anchored Chinese Whispers clustering (`anchored_cw`) with `--split-conflicts` to address Lynx false merges, and unsupervised threshold-plateau calibration (`simulate-unsupervised`) for zero-label Texas horned lizards.

## Setup

Python 3.12 is recommended. From this directory:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Run offline tests and repository consistency verification before downloading data:

```bash
PYTHONPATH=. .venv/bin/python -m pytest -v
PYTHONPATH=. .venv/bin/python scripts/verify_repo.py
```

## Google Colab GPU verification (recommended for v2 P1 ablations)

Open [colab/verify_v2_upgrades.ipynb](colab/verify_v2_upgrades.ipynb) on a Colab GPU runtime (T4/L4/A100), or run the controlled ablation runner directly on a CUDA machine:

```bash
PYTHONPATH=. python experiments/benchmark_v2.py \
  --data data \
  --work-dir colab_runs/v2_p1 \
  --device cuda \
  --batch-size 16 \
  --seeds 2026,2027,2028
```

This executes side-by-side 3-seed ablations (v1 equal fusion under fixed protocol → `MegaDescriptor-L-384` + letterbox + species-adaptive fusion → pool-isolated symmetric RootSIFT + RANSAC + anchored clustering + re-ranking → hidden-label unsupervised THL calibration) and writes `benchmark_summary.md`, `benchmark_summary.csv`, immutable stage JSONs, and `submission_v2.csv`.

## CLI commands (reproducing v1 & running v2)

Download the competition data after accepting its rules on Kaggle. Put `metadata.csv`, `sample_submission.csv`, and `images/` under `data/`. Competition images are intentionally excluded from Git.

```bash
# 1. Extract embeddings (auto selects CUDA -> MPS -> CPU)
.venv/bin/python animalclef.py features --data data --model mega --device auto --features features.npz
.venv/bin/python animalclef.py features --data data --model mega-l384 --device auto --preprocess letterbox --features mega_l384.npz
.venv/bin/python animalclef.py features --data data --model miewid --device auto --preprocess letterbox --features miewid_features.npz

# 2. Equal-weight or species-adaptive fusion
.venv/bin/python animalclef.py features --data data --model fusion --features fusion05_features.npz \
  --mega-features features.npz --miewid-features miewid_features.npz --fusion-weight 0.5

# 3. Build symmetric RootSIFT + RANSAC caches (train-only for validation, all for submission)
PYTHONPATH=. .venv/bin/python experiments/build_sift_cache.py --data data --features fusion05_features.npz \
  --species SalamanderID2025 --mode symmetric --root-sift --split-scope train --output salamander_sift30_train.npz
PYTHONPATH=. .venv/bin/python experiments/build_sift_cache.py --data data --features fusion05_features.npz \
  --species SalamanderID2025 --mode symmetric --root-sift --split-scope all --output salamander_sift30.npz
PYTHONPATH=. .venv/bin/python experiments/build_sift_cache.py --data data --features fusion05_features.npz \
  --species TexasHornedLizards --mode symmetric --root-sift --split-scope all --output thl_sift30.npz

# 4. Multi-seed validation (leak-free per-seed calibration + plateau-aggregated clean config export)
.venv/bin/python animalclef.py validate --data data --model fusion --features fusion05_features.npz \
  --input-config configs/v2_p1_colab_template.json \
  --local-cache salamander_sift30_train.npz --local-cache thl_sift30.npz \
  --seeds 2026,2027,2028 --config results/v2_validation.json --export-config configs/v2_exported.json

# 5. Hidden-label simulation for unsupervised THL calibration
.venv/bin/python animalclef.py simulate-unsupervised --data data --model fusion --features fusion05_features.npz \
  --output results/unsupervised_sim.json

# 6. Reproduce v1 best submission using the clean v2-schema config
.venv/bin/python animalclef.py submit --data data --model fusion --features fusion05_features.npz \
  --local-cache salamander_sift30.npz --local-cache thl_sift30.npz \
  --config configs/v1_best_submission.json --output submission.csv
```

To compile the Chinese paper locally when `xelatex` is installed:

```bash
xelatex -output-directory=paper paper/main.tex
```

Use `--batch-size 4` if feature extraction runs out of GPU memory. Model checkpoints are downloaded from Hugging Face on the first run.

## Validation protocol

For each of the three labelled species, identities are divided into calibration (75%) and held-out (25%) pools. Within each pool, some identities provide reference photos and remaining photos become queries; other identities appear only as queries and simulate novel animals. In multi-seed runs (`--seeds`), each seed tunes thresholds strictly on its own calibration pool before evaluating its disjoint holdout pool, preventing cross-seed identity leakage; deployment thresholds for `--export-config` are aggregated afterwards across calibration pools.

Both **three-species macro ARI** (aligning with per-species evaluation) and **pooled ARI** are reported alongside pre-/post-anchor false-merge and false-split pair counts. Neither metric includes Texas horned lizards. In the recorded v1 submissions, the initial horned-lizard threshold was transferred from the other species, then changed to `0.85` after Kaggle leaderboard comparisons because that species has no labels in the provided data. The recorded v1 leaderboard score is therefore not an independent generalization estimate.

No test image was hand-labelled, in accordance with the [competition rules](https://www.kaggle.com/competitions/animal-clef-2026/rules).

## Measured v1 results

Three-seed identity-disjoint held-out ARI (mean across seeds 2026/2027/2028; standard deviations are reported in [paper/main.tex](paper/main.tex) and verified by `scripts/verify_repo.py`):

| Method | Lynx | Salamander | Sea turtle | Macro (3 labelled) | Pooled (3 labelled) |
| --- | ---: | ---: | ---: | ---: | ---: |
| MegaDescriptor | 0.251 | 0.097 | 0.496 | 0.281 | 0.422 |
| MiewID | 0.264 | 0.152 | 0.775 | 0.397 | 0.637 |
| Equal-weight fusion | 0.256 | 0.162 | 0.835 | 0.417 | 0.648 |
| Fusion + mutual-kNN graph | 0.278 | 0.113 | 0.742 | 0.377 | 0.619 |
| Fusion + Salamander SIFT | 0.256 | 0.222 | 0.835 | 0.438 | 0.648 |

Note how pooled ARI (dominated by SeaTurtle's larger query volume) masks the Salamander SIFT gain (`+0.0005` pooled vs `+0.0202` macro).

The selected v1 submission reached **0.30642 public / 0.39072 private ARI** (see [results/submissions.csv](results/submissions.csv)). The initial horned-lizard threshold of 0.725 collapsed 274 images into six clusters; threshold 0.85 with local matches produced 214 clusters. Threshold 0.85 without horned-lizard SIFT scored 0.34872 private ARI (`0.04200` recorded delta); thresholds 0.825 and 0.875 with SIFT scored 0.36086 and 0.39003. Mutual-kNN graph clustering for lynx improved public ARI (`0.31320`) but reduced private ARI (`0.37797`). Note that `results/fusion05_sift_thl085_lynxgraph.json` is retained as a historical leaderboard config with an explicit `metadata_audit_note` documenting its copied average-linkage fields.

v2 P1 real-data gains are intentionally not listed here until benchmarked on Colab GPU with the competition dataset.

## Data, code, and model rights

Repository code is licensed under [MIT](LICENSE). Follow the [competition rules](https://www.kaggle.com/competitions/animal-clef-2026/rules), the SeaTurtleID2022 terms, and each external model (`MegaDescriptor`, `MiewID-msv3`) or dataset license. Do not upload competition images or labels to this public repository.
