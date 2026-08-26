"""
Path A: LEARNED radial measurement with pretrained StarDist.

This is the counterpart to measure_bacteria.py. Same goal (center + outer ring
per cell), but here BOTH the detection and the radial boundary come from a
pretrained neural network (StarDist), not hand-coded intensity heuristics.

Why this matters / what to compare:
  - Your measure_bacteria.py HARD-CODES the ring: "the outer ring is the deepest
    dip in a band past the halo peak," with tuned magic numbers.
  - StarDist LEARNED the ring from thousands of labeled cells. It regresses, for
    each object, the radial distances from the center to the boundary along 32
    directions -- exactly your spokes, but learned instead of hand-written.
  - So this script lets you see the two side by side and feel the difference.

The pretrained model '2D_versatile_fluo' was trained on fluorescent nuclei
(the DSB2018 dataset). Your footage is phone-through-eyepiece green microscopy,
which is OUT OF DISTRIBUTION for it -- so expect it to work on clean cells and
possibly miss faint/weird ones. THAT GAP IS YOUR RESEARCH FINDING: it tells you
whether a model trained on clean nuclei transfers to your data, or whether you'd
need to fine-tune (Path B).

Install:
    pip install stardist csbdeep tensorflow
    (StarDist needs TensorFlow. On Windows CPU this is fine, just slow-ish.)

Usage:
    python measure_bacteria_stardist.py cell.png
    python measure_bacteria_stardist.py bacteria.png --prob 0.3 --nms 0.3
    python measure_bacteria_stardist.py cell.png --out result.png

Key knobs:
    --prob : probability threshold. LOWER (e.g. 0.2) = more willing to call
             something a cell (catches faint cells, risks false positives).
             Default from the model is ~0.48; on your washed-out footage you'll
             likely need to lower it.
    --nms  : overlap threshold for merging duplicate detections. Default 0.3.
"""

import argparse
import numpy as np
import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--prob", type=float, default=None,
                    help="Probability threshold (lower = detect more). Try 0.2-0.4 on faint footage.")
    ap.add_argument("--nms", type=float, default=None,
                    help="NMS overlap threshold. Default 0.3.")
    ap.add_argument("--out", default="stardist_annotated.png")
    args = ap.parse_args()

    # Imports here so the --help text works even without stardist installed.
    from stardist.models import StarDist2D
    from csbdeep.utils import normalize

    # --- Load the image ---
    img_bgr = cv2.imread(args.image)
    if img_bgr is None:
        raise SystemExit(f"Could not read image: {args.image}")

    # StarDist's fluo model wants ONE channel. The green channel carries the
    # cell structure in your footage, so use it. (Same choice as your other
    # script's preprocessing.)
    green = img_bgr[:, :, 1]

    # Normalize to the intensity range the model was trained on. This is the
    # standard StarDist normalizer: stretch the 1st..99.8th percentile to [0,1].
    # Without this the model sees intensities it wasn't trained on and fails.
    img = normalize(green, 1, 99.8)

    # --- Load the pretrained model (downloads ~5MB on first run) ---
    print("Loading pretrained StarDist model '2D_versatile_fluo'...")
    model = StarDist2D.from_pretrained("2D_versatile_fluo")

    # --- Predict. This returns the label mask AND 'details' with the learned
    #     radial geometry: the polygon points and the center for each cell. ---
    print("Running prediction...")
    labels, details = model.predict_instances(
        img, prob_thresh=args.prob, nms_thresh=args.nms
    )
    n = int(labels.max())
    print(f"StarDist detected {n} cell(s).")

    # details['coord'] : shape (n_cells, 2, 32) -- the 32 boundary points per cell
    #                    (the LEARNED spokes). coord[i] is [ys, xs] for cell i.
    # details['points']: shape (n_cells, 2)     -- the center (y, x) per cell.
    coords = details["coord"]     # boundary polygons
    points = details["points"]    # centers

    out = img_bgr.copy()
    print("\nPer-cell center-to-ring distances (LEARNED, median over 32 rays):")
    for i in range(len(points)):
        cy, cx = points[i]                       # note: (y, x) order
        ys, xs = coords[i]                        # 32 boundary points
        # radial distance from center to each boundary point = the learned spokes
        d = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2)
        print(f"  Cell {i+1}: center=({cx:.0f},{cy:.0f})  "
              f"ring median={np.median(d):.1f}px  "
              f"(min={d.min():.1f}, max={d.max():.1f})")

        # draw the learned polygon (red) + center (magenta) + spokes (green)
        poly = np.stack([xs, ys], axis=1).astype(np.int32)
        cv2.polylines(out, [poly], True, (0, 0, 255), 2)
        for (px, py) in poly:
            cv2.line(out, (int(cx), int(cy)), (int(px), int(py)), (0, 255, 0), 1)
        cv2.circle(out, (int(cx), int(cy)), 3, (255, 0, 255), -1)
        cv2.putText(out, f"{np.median(d):.1f}px", (int(cx) + 6, int(cy) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    if len(points) == 0:
        print("No cells detected. Try lowering --prob (e.g. --prob 0.2).")
        return

    cv2.imwrite(args.out, out)
    print(f"\nAnnotated image saved to: {args.out}")


if __name__ == "__main__":
    main()
