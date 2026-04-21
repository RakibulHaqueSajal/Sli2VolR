# Self-Supervised 3D Segmentation of Medical Anatomy Through Slice Propagation

This repository implements and evaluates a controlled, three-configuration
study of slice-propagation-based 3D segmentation under extreme supervision
constraint: a single annotated slice per volume.

The investigation isolates the role of the **local compositional continuity**
assumption by progressively constraining the propagation mechanism from
*no propagation* (each slice matched independently to the seed) to *stepwise
correspondence* and *stepwise deformation* propagation, while holding all
other inputs fixed.

---

## Method overview

A 3D volume is a sequence of axial slices
`V = {s_1, s_2, ..., s_Z}`. Only one slice `(s_a, m_a)` carries a
pixel-level annotation. The goal is to recover the full 3D segmentation
`{m_1, ..., m_Z}` from this single annotation.

Three propagation configurations are compared:

| Configuration | Per-step model | Traversal | Role |
|---|---|---|---|
| **Sli2Vol-direct** | correlation-based | for each `k`: register `(seed, k)` once and warp `m_a` | relaxed baseline: no compositional chain |
| **Sli2Vol-edge** | correlation-based + edge profile | stepwise: `(seed, seed+1) -> (seed+1, seed+2) -> ...` | structural prior: local compositional continuity |
| **TransMorph-LNCC** | transformer-based deformation field, LNCC similarity | stepwise (same as above) | structural prior with a different per-step backbone |

A **verification module** (intensity-likelihood + morphological cleanup)
is applied identically on top of all three configurations at inference,
so any residual difference between them isolates the propagation
mechanism and the registration backbone, not the refinement.

The detailed methodology, math, and hypotheses are in
[`methodology.tex`](methodology.tex).

---

## Repository structure

```
Sli2VolR/
├── README.md
├── methodology.tex                     # paper methodology section (LaTeX)
├── .gitignore
│
├── train_registration.py               # train Sli2Vol or TransMorph
├── eval_registration.py                # stepwise eval for both backends
├── eval_direct_match.py                # direct-match eval (Sli2Vol only)
├── compare_models.py                   # boxplots + degradation curves across 3 models
├── compare_overlap_montages.py         # per-case 3-row overlap visualization
├── comet_utils.py                      # Comet ML logging helpers
├── test_sli2vol_backend.py             # quick model sanity check
│
├── models/
│   ├── base_registration.py            # backend interface
│   ├── sli2vol_original.py             # correspondence-flow network
│   ├── transmorph_backend.py           # TransMorph wrapper
│   └── spatial_transformer.py          # grid_sample warp utility
│
├── modules/
│   ├── transmorph/                     # vendored TransMorph code
│   └── icon_registration/              # support code TransMorph imports
│
├── data/
│   ├── dataset.py                      # slice-pair dataset
│   └── transforms.py                   # augmentations / normalization
│
├── losses/
│   ├── similarity.py                   # MSE, smooth-L1, LNCC, NCC
│   └── regularizers.py                 # diffusion / bending energy
│
├── utils/
│   ├── visualization.py                # plots, NIfTI I/O, overlay montages
│   ├── jacobian.py                     # Jacobian determinant utilities
│   ├── sli2vol_diagnostics.py          # correspondence-quality logging
│   └── transmorph_diagnostics.py       # deformation-field logging
│
├── _reference_sli2vol/                 # data loader (multi-source pancreas/liver)
│
├── run_train_sli2vol.sh                # SLURM launchers
├── run_train_transmorph.sh
├── run_eval_sli2vol.sh                 # Sli2Vol-edge stepwise eval
├── run_eval_sli2vol_direct.sh          # Sli2Vol-direct eval
├── run_eval_transmorph.sh              # TransMorph-LNCC stepwise eval
├── run_compare_models.sh               # three-way quantitative comparison
└── run_compare_overlap_montages.sh     # three-way qualitative comparison
```

The following directories are produced by training/evaluation and are
git-ignored:

- `checkpoints/` -- model weights
- `results/` -- per-case NIfTIs, plots, JSON summaries, comparison figures
- `log_*.txt` -- SLURM job logs

---

## Setup

The code is developed against a single conda environment used for
both training and evaluation.

```bash
# Activate the environment used by the SLURM launcher scripts:
source /uufs/sci.utah.edu/projects/medvic-lab/Rakib/miniconda3/etc/profile.d/conda.sh
conda activate lge_mri_qc_multiclass
```

Core dependencies (installed in that environment):

- PyTorch (with CUDA)
- numpy, scipy, scikit-image
- nibabel
- monai (data loaders)
- matplotlib (plotting)
- comet-ml (optional experiment tracking)

If you set up a fresh environment, the dependencies above plus the
vendored `modules/transmorph/` should be sufficient.

---

## Datasets

The study evaluates on six public abdominal CT sources, two organs
(liver, pancreas), in source-based train/test splits.

| Code | Dataset | Organ | Role (Setting B) |
|---|---|---|---|
| SourceA | CHAOS | liver | train |
| SourceB | SLiver07 | liver | test |
| SourceC | Decathlon Liver (train portion) | liver | unused |
| SourceD | Decathlon Liver (test portion) | liver | train |
| SourceE | CT-Pancreas | pancreas | train |
| SourceF | Decathlon Pancreas | pancreas | test |

Set the data paths at the top of each launcher script (`SA`, `SB`, ...,
`SF`). The shared default in this repo is
`/uufs/sci.utah.edu/scratch/Rakib_data/3D-Segmentation/...`.

The seed slice for inference is automatically chosen as the slice with
the largest organ cross-sectional area.

---

## Training

Both backends are trained with self-supervised image reconstruction on
adjacent slice pairs. No segmentation labels are used during training.

### Sli2Vol (correlation-based, edge-profile features)

```bash
sbatch run_train_sli2vol.sh
```

This trains the `sli2vol_LP_B_ep350_lr1e4_adj_edge_tau07` checkpoint:

- 350 epochs, learning rate 1e-4 with a step scheduler
- Smooth-L1 reconstruction loss
- 48-channel edge-profile features
- Correlation softmax temperature 0.7

Output: `checkpoints/sli2vol/sli2vol_LP_B_ep350_lr1e4_adj_edge_tau07/`
containing `best_model.pth`, `current_model.pth`, and `run_config.json`.

### TransMorph (deformation field, LNCC)

```bash
sbatch run_train_transmorph.sh
```

This trains `transmorph_LP_B_ep350_lr1e4_lncc`:

- 350 epochs, LNCC similarity loss
- Diffusion regularizer on the deformation field (lambda 0.01)
- Image size 256x256

Output: `checkpoints/transmorph/transmorph_LP_B_ep350_lr1e4_lncc/`.

---

## Evaluation

All evaluation scripts read a checkpoint, propagate the seed mask
through every test volume, and write per-case Dice / Surface Distance
/ Hausdorff distance plus NIfTI predictions, overlap-encoded NIfTIs,
overlay montages, and aggregated JSON/text statistics.

### Sli2Vol-edge (stepwise)

```bash
sbatch run_eval_sli2vol.sh
```

Outputs to `results/sli2vol/sli2vol_LP_B_ep350_lr1e4_adj_edge_tau07/`.

### Sli2Vol-direct (relaxed baseline, no compositional chain)

```bash
sbatch run_eval_sli2vol_direct.sh
```

For every target slice, registers `(seed, k)` directly and warps the
original seed mask once. Outputs to
`results/sli2vol_direct/sli2vol_LP_B_ep350_lr1e4_adj_edge/`.

### TransMorph-LNCC (stepwise)

```bash
sbatch run_eval_transmorph.sh
```

Same stepwise traversal as Sli2Vol-edge but with the deformation-field
backbone. Outputs to `results/transmorph/transmorph_LP_B_ep350_lr1e4_lncc/`.

### Per-case outputs (every eval script)

```
results/<config>/<run>/
├── summary.json                    # per-case mean Dice/SD/HD + seed_idx
├── aggregate_stats.{txt,json}      # per-source + overall mean/std/median/IQR
├── eval_manifest.json              # per-case provenance
├── plots/                          # slice-wise Dice / SD / HD curves per case
├── niftis/<source>/                # _gt, _pred, _overlap NIfTI per case
├── overlay_montages/<source>/      # 9-slice GT-vs-Pred contour PNG per case
└── boxplots/                       # overall + per-source distributions
```

---

## Three-way comparison

After all three evaluations have written their `results/.../summary.json`
and per-case NIfTIs, the comparison scripts produce paper-ready figures
across the three models stratified by organ.

### Quantitative: boxplots + degradation curves

Edit the three result-dir paths at the top of `run_compare_models.sh`
(default settings already point at the methodology configurations),
then:

```bash
sbatch run_compare_models.sh
```

Outputs under `results/comparison/<RUN_TAG>/`:

```
boxplots/
├── boxplot_<organ>_<metric>.png        # one per organ x metric
└── panel_boxplot_<organ>.png           # 3-metric compact panel per organ

degradation/
├── degradation_<organ>_<metric>.png    # mean + IQR vs |distance from seed|
└── panel_degradation_<organ>.png       # 3-metric panel with shared legend

aggregate_compare.{txt,json}            # per-(organ, model, metric) statistics
```

The bold line on each degradation curve is the **mean** of the metric
across all cases at that absolute distance from the seed slice; the
shaded band is the **inter-quartile range**. Distances supported by
fewer than 3 cases are dropped to avoid noisy tails.

### Qualitative: per-case overlap montages

```bash
sbatch run_compare_overlap_montages.sh
```

For each case present in all three result directories, builds a single
PNG with three rows (one per model) and N columns (slice indices spanning
the organ range, seed forced in). Cell colors:

- white -- background (TN)
- red -- GT only (false negative -- model missed it)
- blue -- Pred only (false positive -- model hallucinated)
- green -- overlap (true positive)

Outputs to `results/comparison_montages/<RUN_TAG>/{liver,pancreas}/`
with one PNG per case. Filter with `--organ liver` or `--organ pancreas`,
or `--case_ids id1,id2,...` to render specific cases.

---

## Reproducing the methodology results

The three SLURM launchers in this repo are pre-configured for the
methodology's Setting B (train on SourceA, SourceD, SourceE; test on
SourceB and SourceF). The expected sequence is:

```bash
# 1. Train both backbones (run in parallel; each is a single GPU job).
sbatch run_train_sli2vol.sh
sbatch run_train_transmorph.sh

# 2. Run all three evaluations after training finishes.
sbatch run_eval_sli2vol.sh
sbatch run_eval_sli2vol_direct.sh
sbatch run_eval_transmorph.sh

# 3. Aggregate the three result directories into comparison figures.
sbatch run_compare_models.sh
sbatch run_compare_overlap_montages.sh
```

Each script writes its SLURM log to `log_*.txt` at the repository root.

---

## Notes on the verification module

The verification module ([`eval_registration.verification_module`](eval_registration.py))
is enabled by default for all three evaluations. It uses the most recent
accepted prediction's appearance statistics (mean intensity inside the
mask vs. inside a thin dilated ring around it) to refine the warped
mask, followed by morphological cleanup. To disable, pass
`--no_verification` to the eval script.

Under stepwise propagation the appearance reference advances with the
chain; under direct matching it is fixed at the seed slice. This
asymmetry is intentional and is documented in the methodology.

---

## Citation

If you use this code, please cite the methodology document and the
underlying registration backbones:

- Sli2Vol -- Yeung, Namburete, Xie, MICCAI 2021
- TransMorph -- Chen et al., Medical Image Analysis 2022
