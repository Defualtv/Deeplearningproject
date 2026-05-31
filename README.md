# 3DGS / SOGS Grid Compression Project

This repository contains the code used for the project:

**Efficient Compression of 3D Gaussian Splatting Representations Using Learned Sparse Dictionaries**

The code compares two compression approaches for Self-Organizing Gaussian Grids (SOGS):

1. **JPEG baseline** on the SOGS 2D Gaussian attribute grids.
2. **K-SVD / learned sparse dictionary compression**, implemented with `MiniBatchDictionaryLearning` and sparse OMP coding.

The scripts can run in two modes:

- **CPU-only grid-domain evaluation:** computes PSNR / SSIM directly between original and reconstructed SOGS grids. This is the easiest mode to reproduce.
- **Optional CUDA rendered evaluation:** runs the official SOGS renderer and metrics pipeline to evaluate rendered test views. This requires an NVIDIA CUDA GPU and the original datasets.

---

## 1. Files in This Project

| File | Purpose |
|---|---|
| `download_scenes.sh` | Downloads the released pre-trained compressed SOGS scenes. |
| `setup_env.sh` | Creates the official SOGS environment and checks CUDA support. Required only for rendered evaluation. |
| `sogs_grids.py` | Shared utilities for loading SOGS grids, JPEG round-trip, metrics, and writing reconstructed scenes. |
| `baseline_eval.py` | Runs the JPEG baseline and writes results to CSV. |
| `ksvd_compress.py` | Runs the proposed K-SVD / dictionary-learning compression and writes results to CSV. |
| `render_eval.py` | Optional helper that calls the official SOGS `decompress.py`, `render.py`, and `metrics.py`. |
| `plot_results.py` | Generates trade-off plots and a LaTeX summary table from CSV results. |
| `make_html.py` | Generates `report.html` after plots and `summary_table.tex` are available. |
| `report.tex` | LaTeX report source. |
| `report.html` | HTML version of the report. |
| `Project_Proposal.md/pdf` | Project proposal. |

---

## 2. Recommended Folder Structure

Place all project scripts in one directory. A typical structure after downloading scenes is:

```text
project_root/
├── baseline_eval.py
├── ksvd_compress.py
├── sogs_grids.py
├── render_eval.py
├── plot_results.py
├── make_html.py
├── download_scenes.sh
├── setup_env.sh
├── results/
├── data/
│   └── results_SOGS_ECCV/
│       └── without_SH/
│           └── <dataset>/<scene>/compression/iteration_30000/jxl_quant/
└── Self-Organizing-Gaussians/        # needed only for rendered evaluation
```

---

## 3. Install Python Requirements for CPU-Only Evaluation

For the CPU-only experiments, use Python 3.10 or newer if possible.

Install the required packages:

```bash
pip install numpy pandas pillow scikit-image scikit-learn matplotlib pyyaml imagecodecs
```

These packages are needed because the scripts load `.jxl` SOGS grids, run JPEG compression, compute PSNR / SSIM, run dictionary learning, and plot the results.

---

## 4. Download the SOGS Compressed Scenes

Run:

```bash
bash download_scenes.sh data without_SH
```

This downloads and extracts the SOGS ECCV release scenes without spherical harmonics.

After extraction, the scenes should be available under:

```text
data/results_SOGS_ECCV/without_SH
```

You can also download the full spherical-harmonics version if needed:

```bash
bash download_scenes.sh data with_SH
```

or both:

```bash
bash download_scenes.sh data both
```

For this project, the main reported experiments use the `without_SH` scenes.

---

## 5. Run the JPEG Baseline

### Run on all downloaded scenes

```bash
python baseline_eval.py \
  --scenes_root data/results_SOGS_ECCV/without_SH \
  --qualities 10 30 50 70 90 \
  --out_csv results/jpeg.csv
```

### Run on selected scenes only

```bash
python baseline_eval.py \
  --scenes_root data/results_SOGS_ECCV/without_SH \
  --scene chair \
  --scene drums \
  --scene mic \
  --qualities 10 30 50 70 90 \
  --out_csv results/jpeg.csv
```

Output:

```text
results/jpeg.csv
```

This CSV includes compressed size, compression ratio, grid PSNR, grid SSIM, and the output folder for every JPEG quality level.

---

## 6. Run the K-SVD / Dictionary Compression Method

### Single run

```bash
python ksvd_compress.py \
  --scenes_root data/results_SOGS_ECCV/without_SH \
  --scene chair \
  --n_atoms 256 \
  --sparsity 4 \
  --out_csv results/ksvd.csv
```

### Sweep multiple sparsity values

```bash
python ksvd_compress.py \
  --scenes_root data/results_SOGS_ECCV/without_SH \
  --scene chair \
  --n_atoms 256 \
  --sparsity 1 \
  --out_csv results/ksvd.csv

for s in 2 4 8; do
  python ksvd_compress.py \
    --scenes_root data/results_SOGS_ECCV/without_SH \
    --scene chair \
    --n_atoms 256 \
    --sparsity $s \
    --out_csv results/ksvd.csv \
    --append
done
```

### Sweep on the three scenes used in the report

```bash
python ksvd_compress.py \
  --scenes_root data/results_SOGS_ECCV/without_SH \
  --scene chair --scene drums --scene mic \
  --n_atoms 256 \
  --sparsity 1 \
  --out_csv results/ksvd.csv

for s in 2 4 8; do
  python ksvd_compress.py \
    --scenes_root data/results_SOGS_ECCV/without_SH \
    --scene chair --scene drums --scene mic \
    --n_atoms 256 \
    --sparsity $s \
    --out_csv results/ksvd.csv \
    --append
done
```

Output:

```text
results/ksvd.csv
```

Important arguments:

| Argument | Meaning |
|---|---|
| `--n_atoms` | Number of learned dictionary atoms. The project commonly uses `256`. |
| `--sparsity` | Maximum number of non-zero coefficients per patch. Higher values usually improve quality but increase size. |
| `--patch_size` | Patch side length. Default is `8`, so each patch is `8 x 8`. |
| `--max_train_patches` | Number of patches used for dictionary fitting. Lower values are faster. |
| `--append` | Appends new rows to an existing CSV instead of overwriting it. |

---

## 7. Plot the Results

After creating `results/jpeg.csv` and `results/ksvd.csv`, run:

```bash
python plot_results.py \
  --inputs results/jpeg.csv results/ksvd.csv \
  --out_dir results \
  --metric grid
```

This generates:

```text
results/tradeoff_aggregate.png
results/tradeoff_<scene>.png
results/summary_table.tex
```

Metric options:

| Option | Meaning |
|---|---|
| `--metric grid` | Uses grid-domain PSNR / SSIM. Works on CPU. |
| `--metric render` | Uses rendered PSNR / SSIM. Requires previous runs with `--render`. |
| `--metric auto` | Uses rendered metrics if they exist; otherwise uses grid metrics. |

---

## 8. Generate the HTML Report

After running `plot_results.py`, generate the HTML report:

```bash
python make_html.py
```

This creates or updates:

```text
report.html
```

Open `report.html` in a browser. To save it as PDF, use:

```text
Ctrl + P -> Save as PDF
```

---

## 9. Optional: CUDA Rendered Evaluation

The CPU-only workflow above is enough to reproduce the grid-domain results.
Rendered evaluation requires:

- NVIDIA CUDA GPU.
- Official SOGS repository.
- Original source datasets, where each scene is available as `<source_root>/<scene>`.

### 9.1 Clone the official SOGS repository

```bash
git clone https://github.com/fraunhoferhhi/Self-Organizing-Gaussians.git --recursive
```

### 9.2 Set up the SOGS environment

Run this on a CUDA machine:

```bash
bash setup_env.sh Self-Organizing-Gaussians
```

Then activate the environment:

```bash
conda activate sogs
```

or, if using micromamba:

```bash
micromamba activate sogs
```

The setup script checks that CUDA is available and that the CUDA extensions can be imported.

### 9.3 Run JPEG with rendered evaluation

```bash
python baseline_eval.py \
  --scenes_root data/results_SOGS_ECCV/without_SH \
  --scene chair \
  --qualities 10 30 50 70 90 \
  --out_csv results/jpeg_render.csv \
  --render \
  --code_dir Self-Organizing-Gaussians \
  --source_root /path/to/original/datasets
```

### 9.4 Run K-SVD with rendered evaluation

```bash
python ksvd_compress.py \
  --scenes_root data/results_SOGS_ECCV/without_SH \
  --scene chair \
  --n_atoms 256 \
  --sparsity 4 \
  --out_csv results/ksvd_render.csv \
  --render \
  --code_dir Self-Organizing-Gaussians \
  --source_root /path/to/original/datasets
```

In rendered mode, `render_eval.py` performs three steps for each reconstructed scene:

1. Calls the official SOGS `compression/decompress.py`.
2. Calls the official SOGS `render.py` on test views.
3. Calls the official SOGS `metrics.py` to compute rendered PSNR / SSIM.

If rendering fails or the dataset is missing, the scripts continue and store `NaN` for rendered metrics.

---

## 10. Full CPU-Only Reproduction Example

This is the simplest complete sequence for the teacher:

```bash
# 1. Install dependencies
pip install numpy pandas pillow scikit-image scikit-learn matplotlib pyyaml imagecodecs

# 2. Download scenes
bash download_scenes.sh data without_SH

# 3. Run JPEG baseline on the three report scenes
python baseline_eval.py \
  --scenes_root data/results_SOGS_ECCV/without_SH \
  --scene chair --scene drums --scene mic \
  --qualities 10 30 50 70 90 \
  --out_csv results/jpeg.csv

# 4. Run K-SVD sweep on the same scenes
python ksvd_compress.py \
  --scenes_root data/results_SOGS_ECCV/without_SH \
  --scene chair --scene drums --scene mic \
  --n_atoms 256 \
  --sparsity 1 \
  --out_csv results/ksvd.csv

for s in 2 4 8; do
  python ksvd_compress.py \
    --scenes_root data/results_SOGS_ECCV/without_SH \
    --scene chair --scene drums --scene mic \
    --n_atoms 256 \
    --sparsity $s \
    --out_csv results/ksvd.csv \
    --append
done

# 5. Generate plots and table
python plot_results.py \
  --inputs results/jpeg.csv results/ksvd.csv \
  --out_dir results \
  --metric grid

# 6. Generate HTML report
python make_html.py
```

Expected final outputs:

```text
results/jpeg.csv
results/ksvd.csv
results/tradeoff_aggregate.png
results/tradeoff_chair.png
results/tradeoff_drums.png
results/tradeoff_mic.png
results/summary_table.tex
report.html
```

---

## 11. Notes and Troubleshooting

### `No compressed scenes found`

Check that `--scenes_root` points to the folder that contains the downloaded SOGS scene directories. Usually it should be:

```bash
--scenes_root data/results_SOGS_ECCV/without_SH
```

### `.jxl` loading error

Make sure `imagecodecs` is installed:

```bash
pip install imagecodecs
```

### K-SVD is slow

Dictionary learning is heavier than JPEG. To speed up debugging, run one scene first:

```bash
python ksvd_compress.py \
  --scenes_root data/results_SOGS_ECCV/without_SH \
  --scene chair \
  --n_atoms 128 \
  --sparsity 2 \
  --max_train_patches 5000 \
  --max_iter 5 \
  --out_csv results/ksvd_debug.csv
```

### Rendered evaluation does not run

Rendered evaluation requires CUDA and the official SOGS repository. If you do not pass `--render`, the scripts run in CPU-only grid-domain mode.

### `report.html` does not update

Run `plot_results.py` first, because `make_html.py` expects:

```text
results/summary_table.tex
results/tradeoff_aggregate.png
results/tradeoff_chair.png
results/tradeoff_drums.png
results/tradeoff_mic.png
```

---

## 12. What to Submit / Show

Recommended submission files:

```text
README.md
baseline_eval.py
ksvd_compress.py
sogs_grids.py
render_eval.py
plot_results.py
make_html.py
download_scenes.sh
setup_env.sh
report.html
report.tex
Project_Proposal.pdf
```

The teacher can reproduce the main CPU-only results by following Section 10.
