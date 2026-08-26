# bacteria

Measure the distance from a cell's inner dark center to its outer dark ring,
per cell, in microscopy images. Two independent approaches, for comparison:

- **[src/measure_bacteria.py](src/measure_bacteria.py)** — hand-coded radial measurement on top of
  either [Cellpose](https://github.com/MouseLand/cellpose) detection (primary) or pure OpenCV
  (fallback, no model download / runs anywhere).
- **[src/measure_bacteria_stardist.py](src/measure_bacteria_stardist.py)** — the learned counterpart: both
  detection *and* the radial boundary come from a pretrained
  [StarDist](https://github.com/stardist/stardist) model, instead of hand-written
  intensity heuristics. Useful for seeing how a model trained on clean
  fluorescent nuclei transfers to out-of-distribution footage.

Both scripts report, per cell: the center, the outer-ring radius (median over
32 radial rays), and save an annotated image.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install -r requirements.txt
```

`cellpose` and `stardist`/`csbdeep`/`tensorflow` are only imported when you
actually use `--method cellpose` or run the StarDist script, so you can skip
those extras if you only want the OpenCV fallback path.

## Usage

```bash
# OpenCV fallback (no model download)
python src/measure_bacteria.py path/to/image.png --method opencv

# Cellpose detection + radial measurement
python src/measure_bacteria.py path/to/image.png --method cellpose

# Learned detection + boundary via StarDist
python src/measure_bacteria_stardist.py path/to/image.png --prob 0.3 --nms 0.3
```

Run either script with `--help` for the full flag list (denoising, mask
caching via `--save-masks`/`--load-masks`, multi-panel collages via
`--split`, etc).

## Repo layout

```
src/        the two measurement scripts
local_data/ sample images/video and cached masks (gitignored, local only)
```
