# Relit Memory Banks and Abstention-Aware Verdicts for Illumination-Robust Industrial Anomaly Detection

Code and result files for the paper of the same name.

Anomaly detectors that learn only from normal images often mark new shadows and highlights as defects when the
lighting changes. This project makes a memory-bank detector (DINOv2 features and nearest-neighbour search) more robust
to lighting:

1. **Relit memory bank.** Normal training images are relit using estimated depth, and their patches are added to the
   memory bank (`src/verify/relight.py`).
2. **Illumination normalisation.** Each image is divided by a blurred copy of its own brightness
   (`src/verify/illum_norm.py`).
3. **Guided filter** on the anomaly map (`src/verify/map_refine.py`).
4. **Bank choice.** Each test image uses either the relit bank or a bank that keeps all original patches
   (`scripts/21_dual_distance_maps.py`, `scripts/22_adaptive_verdicts.py`).
5. **Region verdicts.** Each marked region is called *real defect*, *just lighting* or *cannot inspect*
   (`scripts/22_adaptive_verdicts.py`).

## Install

Tested with Windows 11, Python 3.11.18, PyTorch 2.14.1 and CUDA 12.6 on an NVIDIA RTX 3050 Laptop GPU (4 GB) with
16 GB of RAM.

```
conda create -n relit python=3.11
conda activate relit
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126
bash scripts/00_fetch_official_code.sh     # MVTec's official evaluation code, into third_party/
python -m pytest -q tests
```

## Datasets

The datasets are not included. Download them from their providers and follow their licences.

| Dataset | Link | Where to put it |
|---|---|---|
| MVTec AD 2 | https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2 | anywhere; set the environment variable `DATA_ROOT` to the folder that contains the 8 categories |
| RobustAD (MetalParts) | https://huggingface.co/datasets/AmazonScience/RobustAD | `data/robustad/MetalParts` |
| MVTec AD | https://www.mvtec.com/research-teaching/datasets/mvtec-ad | `data/mvtec_ad` |

The corruption suite is made from MVTec AD test images by `scripts/14_make_corruptions.py`.

## Run

Run all commands from the main folder of the repository. Each run writes a new folder in `results/`.

**1. Prepare the data**

```
python scripts/01_index_dataset.py         # MVTec AD 2
python scripts/10_cache_depth.py           # depth of the training images, used for relighting
python scripts/11_index_robustad.py        # RobustAD
python scripts/12_index_mvtec_ad.py        # MVTec AD
python scripts/14_make_corruptions.py      # corruption suite
```

RobustAD and MVTec AD also need cached depth. See the options of `scripts/10_cache_depth.py`.

**2. Run the detectors**, one category at a time (example: `can`)

```
python scripts/04_run_detector.py --config configs/b2_vitl14.yaml --categories can                        # baseline
python scripts/04_run_detector.py --config configs/b2_vitl14_relight_illumnorm.yaml --categories can      # Bank A
python scripts/04_run_detector.py --config configs/b2_vitl14_relight_illumnorm_keep.yaml --categories can # Bank B
```

Add `--smoke` for a short test with a few images. The configs ending in `_robustad` and `_mvtecad_corrupt` are for the
other two datasets.

**3. Finish the method from the saved maps**

```
python scripts/19_heldout_maps.py results/<run folder>          # for a run without a heldout_maps folder
python scripts/21_dual_distance_maps.py results/<Bank B run folder>
python scripts/20_segf1_variants.py --categories can            # guided filter
python scripts/22_adaptive_verdicts.py --categories can         # bank choice and verdicts
python scripts/15_paired_compare.py results/<run A> results/<run B>   # paired bootstrap
```

## Which files belong to which table

| Paper | Scripts | Configs |
|---|---|---|
| Table 3 (official server) | 25, 26 | `b2_vitl14`, `b2_vitl14_relight_illumnorm`, `b2_vitl14_relight_illumnorm_keep` |
| Table 4 and the comparison on all datasets | 04, 20, 22, 15 | the same three, plus `_trac`, `_histmatch` and `_clahe` |
| Table 5 (2-D or depth-based lighting) | 04, 20, 15 | `b2_vitl14_aug2d_illumnorm*` |
| Table 6 (steps added one by one) | 20, 22 | as Table 3 |
| Table 7 (the two lighting parts) | 04, 20, 15 | `b2_vitl14_illumnorm*`, `b2_vitl14_relight*` |
| Table 8 (model size) | 04, 20 | `b2_vits14*`, `b2_vitb14*`, `b2_vitl14*` |
| Table 9 (region verdicts) | 22 | as Table 3 |
| Table 10 (whole images) | 27 | as Table 3 |

`scripts/29_paper_tables.py` collects the saved numbers.

## Result files

- `paper_results/paper_tables.md`: all result tables, including some that are not in the paper.
- `paper_results/main_segf1.csv`: SegF1 of every method, category and lighting condition.
- `paper_results/result_files.zip`: the CSV, JSON and log files behind these tables. Personal folder paths were removed
  from them; the numbers are unchanged.

To rebuild the tables without a GPU or any dataset, unzip `result_files.zip` in the main folder (it creates `results/`)
and run `python scripts/29_paper_tables.py`.

## Names used in the code

| Code | Paper |
|---|---|
| `b2` | baseline |
| `ours_gf` | Relit (Bank A, normalisation and guided filter) |
| `keep` | Bank B |
| `step22`, `adaptive_jl_ci` | full method |
| `aug2d` | two-dimensional lighting changes |

Some code belongs to ideas that were tested and not used in the final method (for example `scripts/06`, `07`, `09`,
`16` and `23`, and the smooth lighting field in `src/verify/field.py`). Comments that mention the "project plan" or a
file in `docs/` refer to working notes that are not included here.

## Demo app

`app/` holds a small local demo. It needs the datasets and the saved memory banks from step 2, and its own environment:

```
python -m venv --system-site-packages app/.venv
app\.venv\Scripts\python.exe -m pip install -r app/requirements.txt
app\run_demo.bat
```

## Credits and licence

The code in this repository is under the MIT licence (see `LICENSE`). The datasets, the pretrained models (DINOv2, Depth
Anything V2) and MVTec's evaluation code keep their own licences. The baseline follows the recipe of
[SuperADD](https://github.com/LukasRoom/SuperADD), written again for this project.

An AI assistant (Claude, Anthropic) was used to support the software development; see the statement in the paper.
