"""
Bacteria: measure the distance from the inner dark center to the outer dark ring.

Two methods in here:
  METHOD A (primary)  -> Cellpose for detection, then radial measurement on top.
                          This is the "don't reinvent the wheel" path: a pretrained
                          model does the cell detection, we only add the measurement.
  METHOD B (fallback) -> pure OpenCV, no model download. Runs anywhere.

Both produce the same thing per cell: inner-center pixel, outer-ring, and the
radial distance between them, plus an annotated image you can hand over.

Usage:
    python measure_bacteria.py path/to/image.png
    python measure_bacteria.py path/to/image.png --method cellpose
    python measure_bacteria.py path/to/image.png --method opencv

Install (only needed for the cellpose method):
    pip install cellpose opencv-python numpy
"""

import argparse
import math
import cv2
import numpy as np
import time
from contextlib import contextmanager

try:
    from tqdm import tqdm          # live progress bars (installed with cellpose)
except ImportError:
    tqdm = None

# Number of radial rays (spokes) cast from the center to the ring.
# 32 is the standard used by StarDist and most radial-profile cell methods.
N_RAYS = 32

# Which measurement to use: "spoke" (center-out rays) or "boundary" (grow
# Cellpose's closed outline outward to the rim). Set from the --measure CLI flag.
MEASURE_METHOD = "spoke"

# Ray search length. Default (False): search out to 3x the mask's radius, because
# a Cellpose mask hugs the dark inner body and the rim lies outside it.
# --method contrast sets this True: its ellipse mask already encloses halo + rim,
# so each ray is clipped to where it leaves the ellipse (x RAY_MARGIN). That stops
# rays latching onto the faint outer diffraction rings / background.
CLIP_RAYS_TO_MASK = False
RAY_MARGIN = 1.15


def _ray_len(mask, cx, cy, dx, dy, default_len):
    """How many px to sample along one ray from (cx, cy) in direction (dx, dy)."""
    if not CLIP_RAYS_TO_MASK:
        return default_len
    H, W = mask.shape
    r = 0
    while True:
        ix, iy = int(round(cx + dx * r)), int(round(cy + dy * r))
        if ix < 0 or iy < 0 or ix >= W or iy >= H or mask[iy, ix] == 0:
            break
        r += 1
    return max(14, int(r * RAY_MARGIN))


def _smooth(prof, ksz):
    """Box-smooth a ray profile. In clipped mode, pad with edge values so the
    end of a short ray isn't dragged dark by zero padding (fake 'ring' at end)."""
    kern = np.ones(ksz) / ksz
    if not CLIP_RAYS_TO_MASK:
        return np.convolve(prof, kern, mode="same")
    pad = ksz // 2
    padded = np.pad(prof, (pad, ksz - 1 - pad), mode="edge")
    return np.convolve(padded, kern, mode="valid")


_T0 = time.time()
def log(msg):
    """Timestamped progress line so a slow CPU run never looks like a hang."""
    line = f"[{time.time() - _T0:6.1f}s] {msg}"
    if tqdm is not None:
        tqdm.write(line)           # prints above any active bar instead of breaking it
    else:
        print(line, flush=True)


@contextmanager
def cellpose_progress(batch_size=8):
    """
    Live progress bar while Cellpose runs.

    Cellpose has no epochs at inference time. It cuts the image into 256px
    tiles and pushes them through the network in batches of `batch_size`.
    That batch loop is the slow part on CPU, so we hook two Cellpose internals
    for the duration of the call:
      - transforms.make_tiles -> learn how many tiles there are (sets bar total)
      - core._forward         -> tick the bar once per batch
    and log when the post-network mask computation starts.
    Everything is restored afterwards, so Cellpose itself is unchanged.
    """
    if tqdm is None:
        yield
        return
    from cellpose import core, transforms, models

    orig_tiles = transforms.make_tiles
    orig_fwd = core._forward
    orig_masks = models.dynamics.resize_and_compute_masks
    bar = tqdm(desc="cellpose network", unit="batch", dynamic_ncols=True)

    def make_tiles(*a, **k):
        out = orig_tiles(*a, **k)
        ny, nx = out[0].shape[:2]                     # IMG is (ny, nx, chan, ly, lx)
        bar.total = (bar.total or 0) + math.ceil(ny * nx / batch_size)
        bar.set_postfix_str(f"{ny * nx} tiles")
        bar.refresh()
        return out

    def forward(*a, **k):
        out = orig_fwd(*a, **k)
        bar.update(1)
        return out

    def compute_masks(*a, **k):
        bar.close()
        log("network done. computing masks from flows (can take a while on CPU)...")
        return orig_masks(*a, **k)

    transforms.make_tiles, core._forward = make_tiles, forward
    models.dynamics.resize_and_compute_masks = compute_masks
    try:
        yield
    finally:
        transforms.make_tiles, core._forward = orig_tiles, orig_fwd
        models.dynamics.resize_and_compute_masks = orig_masks
        bar.close()


# ----------------------------------------------------------------------
# Shared: given a cell mask + the grayscale image, measure center -> ring
# ----------------------------------------------------------------------
def measure_inner_to_outer(gray, mask):
    """
    TWO-BOUNDARY method: measure the gap between the INNER dark center's edge and
    the OUTER dark ring, per direction, then aggregate. This is the literal task:
    distance = outer_ring_radius - inner_edge_radius.

    Along each of N_RAYS rays from the center:
      - inner edge = first local dark dip near the center (edge of the dark blob)
      - halo peak  = brightest point (separates inner from outer)
      - outer ring = dark dip AFTER the halo (the rim)
      - gap = outer_radius - inner_radius
    Aggregates with the median and rejects rays with no clear structure.

    HONEST NOTE: on low-contrast footage the inner edge is faint (only a few
    intensity units), so the inner boundary is the less reliable of the two.
    """
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    biggest = max(cnts, key=cv2.contourArea)

    M = cv2.moments(mask)
    if M["m00"] == 0:
        return None
    cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]

    region_r = np.sqrt(cv2.contourArea(biggest) / np.pi)
    search_r = int(max(14, region_r * 3.0))
    H, W = gray.shape
    g = cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)

    inner_pts, outer_pts, gaps = [], [], []
    for k in range(N_RAYS):
        theta = 2 * np.pi * k / N_RAYS
        dx, dy = np.cos(theta), np.sin(theta)
        prof, xs, ys = [], [], []
        for r in range(0, _ray_len(mask, cx, cy, dx, dy, search_r)):
            ix, iy = int(round(cx + dx * r)), int(round(cy + dy * r))
            if ix < 0 or iy < 0 or ix >= W or iy >= H:
                break
            prof.append(g[iy, ix]); xs.append(cx + dx * r); ys.append(cy + dy * r)
        if len(prof) < 8:
            continue
        prof = np.array(prof)
        ksz = max(3, len(prof) // 8)
        sm = _smooth(prof, ksz)

        # halo peak splits inner (before) from outer (after)
        peak = int(np.argmax(sm))
        if peak < 3 or peak >= len(sm) - 3:
            continue

        # INNER EDGE: the dark center blob has an edge where intensity rises
        # toward the halo. Define it as the radius where the profile first crosses
        # halfway between the center value and the halo peak. (There is NO inner
        # dark *ring* in this footage -- but the dark *blob* has a real edge, and
        # that's the inner boundary we measure from.)
        center_val = sm[0]
        halo_val = sm[peak]
        half = center_val + 0.5 * (halo_val - center_val)
        crossings = np.where(sm[:peak + 1] > half)[0]
        inner_r = int(crossings[0]) if len(crossings) > 0 else 0

        # OUTER ring: darkest local dip after the halo, within a size-scaled band
        gap_band = max(4, int(0.8 * region_r))
        lo = peak + max(2, int(0.10 * peak))
        hi = min(len(sm) - 1, peak + gap_band)
        if hi - lo < 3:
            continue
        seg = sm[lo:hi + 1]
        local = [i for i in range(1, len(seg) - 1)
                 if seg[i] < seg[i - 1] and seg[i] <= seg[i + 1]]
        outer_r = lo + (min(local, key=lambda i: seg[i]) if local else int(np.argmin(seg)))

        # require the outer ring to be a real dip below the halo (above noise)
        if sm[peak] - sm[outer_r] < 8.0:
            continue

        gap = outer_r - inner_r
        if gap <= 0:
            continue
        inner_pts.append((xs[inner_r], ys[inner_r]))
        outer_pts.append((xs[outer_r], ys[outer_r]))
        gaps.append(float(gap))

    if len(gaps) < 4:
        return None
    gaps = np.array(gaps, dtype=np.float32)
    med = np.median(gaps)
    mad = np.median(np.abs(gaps - med)) + 1e-6
    keep = gaps[np.abs(gaps - med) < 3.0 * mad]
    if keep.size < 3:
        keep = gaps

    return {
        "center": (cx, cy),
        "ring_contour": biggest,
        "inner_pts": inner_pts,
        "outer_pts": outer_pts,
        "spokes": outer_pts,
        "dist_mean": float(np.median(keep)),   # THE number: median inner->outer gap
        "dist_min": float(keep.min()),
        "dist_max": float(keep.max()),
        "dist_std": float(keep.std()),
    }


# ----------------------------------------------------------------------
def measure_by_boundary_refine(gray, mask):
    """
    BOUNDARY-FIRST method (Approach 1): instead of shooting spokes out from a
    center and hoping each finds the ring, take Cellpose's CLOSED boundary (which
    hugs the inner body) and push each boundary point OUTWARD to the true outer
    rim. Because we start from a complete closed loop, the top of the cell is
    never "abandoned" -- every point already exists and just moves outward.

    Dynamic, not hardcoded: each point stops at ITS OWN local intensity edge
    (strongest gradient), and the search limit + edge threshold are derived from
    the cell's own size and the image's contrast -- no fixed pixel guesses.
    Returns the same dict shape as the spoke method so drawing/reporting is shared.
    """
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    biggest = max(cnts, key=cv2.contourArea)
    contour = biggest.reshape(-1, 2).astype(np.float32)
    if len(contour) < 8:
        return None

    M = cv2.moments(mask)
    if M["m00"] == 0:
        return None
    cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]

    g = cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)
    gy, gx = np.gradient(g)
    grad_mag = np.sqrt(gx ** 2 + gy ** 2)
    H, W = gray.shape

    # search limit from cell size (not a fixed pixel count)
    region_r = np.sqrt(cv2.contourArea(biggest) / np.pi)
    max_push = max(4, int(0.6 * region_r))
    # edge threshold from the image's own gradient distribution (not hand-picked)
    edge_thresh = np.percentile(grad_mag, 80)

    refined = []
    for (px, py) in contour:
        dx, dy = px - cx, py - cy
        norm = np.hypot(dx, dy) + 1e-6
        dx, dy = dx / norm, dy / norm
        best_r, best_grad = 0.0, -1.0
        for r in range(0, max_push + 1):
            ix, iy = int(round(px + dx * r)), int(round(py + dy * r))
            if ix < 0 or iy < 0 or ix >= W or iy >= H:
                break
            if grad_mag[iy, ix] > best_grad:
                best_grad, best_r = grad_mag[iy, ix], float(r)
        if best_grad >= edge_thresh:
            refined.append((px + dx * best_r, py + dy * best_r))
        else:
            refined.append((px, py))     # no clear edge -> stay put, keep closed

    refined = np.array(refined, dtype=np.float32)
    d = np.sqrt((refined[:, 0] - cx) ** 2 + (refined[:, 1] - cy) ** 2)

    return {
        "center": (cx, cy),
        "ring_contour": biggest,
        "inner_pts": [(cx, cy)] * len(refined),
        "outer_pts": [tuple(p) for p in refined],
        "spokes": [tuple(p) for p in refined],
        "dist_mean": float(np.median(d)),
        "dist_min": float(d.min()),
        "dist_max": float(d.max()),
        "dist_std": float(d.std()),
    }


# ----------------------------------------------------------------------
def measure_center_to_ring(gray, mask):
    """
    gray : 2D uint8 image
    mask : 2D uint8, nonzero inside one cell
    Measures center-to-ring distance with the SPOKE / RADIAL-LINE method:
    cast N_RAYS rays from the inner center outward, find where each ray leaves
    the cell. Returns center, inner-center points and outer-ring points per ray,
    and the inner->outer distance stats (THE requested measurement).
    """
    # Outer bound of the Cellpose region (used to seed the search, and for drawing).
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    ring = max(cnts, key=cv2.contourArea)

    # --- CENTER: the rings are concentric around the cell's DARK INNER BLOB,
    # not necessarily the middle of the cell's outline. On a lopsided cell those
    # differ, and using the shape-centroid throws every spoke off. So we locate
    # the dark inner region inside the mask and use ITS centroid. Fall back to
    # the geometric centroid if there's no clear dark blob (never do worse).
    M = cv2.moments(mask)
    if M["m00"] == 0:
        return None
    geo_cx, geo_cy = M["m10"] / M["m00"], M["m01"] / M["m00"]

    gblur = cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)
    inside_vals = gblur[mask > 0]
    if inside_vals.size > 0:
        # "dark" = darkest ~25% of pixels inside the cell (the inner blob)
        thresh = np.percentile(inside_vals, 25)
        dark = ((gblur <= thresh) & (mask > 0)).astype(np.uint8)
        Md = cv2.moments(dark)
        if Md["m00"] > 0:
            cx, cy = Md["m10"] / Md["m00"], Md["m01"] / Md["m00"]
        else:
            cx, cy = geo_cx, geo_cy
    else:
        cx, cy = geo_cx, geo_cy

    # How far out to search along each ray: a few times the region's own radius,
    # because the OUTER dark ring sits OUTSIDE the Cellpose mask (that mask hugs
    # the inner dark body). We look past the mask edge into the surrounding halo.
    region_r = np.sqrt(cv2.contourArea(ring) / np.pi)
    search_r = int(max(14, region_r * 3.0))   # near the cell, not out to the glow edge
    H, W = gray.shape
    g = cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)

    # --- SPOKE / RADIAL-INTENSITY METHOD ---
    # Along each ray we read the intensity profile from the center outward.
    # The cell is: dark center -> bright halo -> dark OUTER RING -> background.
    # inner point  = the dark center's own radius (first dark band, near r=0)
    # outer point  = the OUTER dark ring = the darkest dip AFTER the bright halo
    # distance     = outer_r - inner_r  (inner-center to outer-ring, as asked)
    inner_pts, outer_pts, dists = [], [], []
    for k in range(N_RAYS):
        theta = 2 * np.pi * k / N_RAYS
        dx, dy = np.cos(theta), np.sin(theta)

        prof, xs, ys = [], [], []
        for r in range(0, _ray_len(mask, cx, cy, dx, dy, search_r)):
            px, py = cx + dx * r, cy + dy * r
            ix, iy = int(round(px)), int(round(py))
            if ix < 0 or iy < 0 or ix >= W or iy >= H:
                break
            prof.append(g[iy, ix]); xs.append(px); ys.append(py)
        if len(prof) < 6:
            continue
        prof = np.array(prof)

        # Smooth the profile so the outer ring (a BAND) wins over single noise
        # pixels. Without this, argmin grabs the darkest speck in the background.
        ksize = max(3, len(prof) // 8)
        sm = _smooth(prof, ksize)

        # Bright halo = brightest smoothed point; splits inner from outer.
        peak = int(np.argmax(sm))
        if peak < 2 or peak >= len(sm) - 2:
            continue
        peak_val = sm[peak]

        # inner dark center radius: darkest smoothed point up to the peak
        inner_r = int(np.argmin(sm[:peak + 1]))

        # --- OUTER RING: local minimum in a BOUNDED BAND past the halo ---
        # The halo-to-rim gap is roughly a CONSTANT width, not proportional to
        # how far out the halo peak sits. On elongated cells the peak radius
        # varies a lot by direction, so a multiplicative band (peak * k) reaches
        # into the background glow along the long axis. An ADDITIVE band (peak +
        # fixed gap, scaled to cell size) tracks the rim in every direction.
        gap = max(6, int(0.8 * region_r))                  # halo->rim search width
        band_lo = peak + max(2, int(0.10 * peak))          # just past the halo
        band_hi = min(len(sm) - 1, peak + gap)             # constant width past peak
        if band_hi - band_lo < 3:
            continue
        seg = sm[band_lo:band_hi + 1]
        # local minima within the band
        local_mins = [i for i in range(1, len(seg) - 1)
                      if seg[i] < seg[i - 1] and seg[i] <= seg[i + 1]]
        if local_mins:
            # deepest local min = the outer ring
            best = min(local_mins, key=lambda i: seg[i])
        else:
            best = int(np.argmin(seg))
        outer_r = band_lo + best
        outer_val = sm[outer_r]

        # VALIDATION: the rim must be a real dip below the halo (above noise).
        contrast = (peak_val - outer_val)
        if contrast < 8.0:            # ~ noise floor was ~6; require above it
            continue

        inner_pts.append((xs[inner_r], ys[inner_r]))
        outer_pts.append((xs[outer_r], ys[outer_r]))
        dists.append(float(outer_r - inner_r))

    if len(dists) < 4:          # too few valid rays -> unreliable, skip cell
        return None
    dists = np.array(dists, dtype=np.float32)

    # --- ANGULAR SMOOTHING: the outer rim is a smooth closed curve, so a single
    # ray that disagrees sharply with its neighbors is noise. We work in polar
    # radius space (radius per angle), median-filter around the circle, and
    # rebuild the outer points from the smoothed radii. This removes spikes while
    # keeping the true shape.
    ang = np.array([np.arctan2(oy - cy, ox - cx) for (ox, oy) in outer_pts])
    rad = np.array([np.hypot(ox - cx, oy - cy) for (ox, oy) in outer_pts])
    order = np.argsort(ang)
    ang_s, rad_s = ang[order], rad[order]

    # circular median filter (window 3) on the radius
    m = len(rad_s)
    rad_med = np.zeros(m)
    for i in range(m):
        trio = [rad_s[(i - 1) % m], rad_s[i], rad_s[(i + 1) % m]]
        rad_med[i] = np.median(trio)
    # reject rays whose radius is far from the local median (spike rays)
    global_med = np.median(rad_med)
    global_mad = np.median(np.abs(rad_med - global_med)) + 1e-6
    keep_mask = np.abs(rad_med - global_med) < 3.0 * global_mad

    # rebuild smoothed outer points (used for drawing) from filtered radii
    smoothed_outer = []
    for i in range(m):
        if keep_mask[i]:
            a, rr = ang_s[i], rad_med[i]
            smoothed_outer.append((cx + rr * np.cos(a), cy + rr * np.sin(a)))
    if len(smoothed_outer) >= 3:
        outer_pts = smoothed_outer

    # distances recomputed from the cleaned radii (inner_r subtracted as the mean
    # inner radius, since inner center is near r=0 for these cells)
    inner_rad = np.median([np.hypot(ix - cx, iy - cy) for (ix, iy) in inner_pts]) \
        if inner_pts else 0.0
    dists_kept = rad_med[keep_mask] - inner_rad
    dists_kept = dists_kept[dists_kept > 0]
    if dists_kept.size < 3:
        dists_kept = dists

    return {
        "center": (cx, cy),
        "ring_contour": ring,          # Cellpose region, for reference drawing
        "inner_pts": inner_pts,        # inner dark-center edge per ray
        "outer_pts": outer_pts,        # OUTER dark ring per ray
        "spokes": outer_pts,           # (kept for annotate compatibility)
        "dist_mean": float(np.median(dists_kept)),  # main answer: median inner->outer distance
        "dist_min": float(dists_kept.min()),
        "dist_max": float(dists_kept.max()),
        "dist_std": float(dists_kept.std()),
    }


def annotate(img_bgr, results, shade_gap=False):
    """Draw center, inner ring (yellow), outer ring (red), spokes, and distance.
    If shade_gap: fill the region between inner and outer rings so the measured
    band is visually obvious (best for showing the inner->outer measurement)."""
    out = img_bgr.copy()
    for i, r in enumerate(results):
        cx, cy = map(int, r["center"])
        inner = r.get("inner_pts", [])
        outer = r.get("outer_pts", [])

        # Shade the annulus between inner and outer rings (the measured gap).
        if shade_gap and len(inner) >= 3 and len(outer) >= 3:
            overlay = out.copy()
            outer_poly = np.array(outer, np.int32)
            inner_poly = np.array(inner, np.int32)
            # fill outer, then punch out inner -> leaves the ring band
            band = np.zeros(out.shape[:2], np.uint8)
            cv2.fillPoly(band, [outer_poly], 255)
            cv2.fillPoly(band, [inner_poly], 0)
            overlay[band > 0] = (0, 200, 255)          # amber band
            out = cv2.addWeighted(overlay, 0.35, out, 0.65, 0)

        # connect the inner ring (yellow) and the outer dark ring (red)
        if len(inner) >= 3:
            cv2.polylines(out, [np.array(inner, np.int32)], True, (0, 255, 255), 1)
        if len(outer) >= 3:
            cv2.polylines(out, [np.array(outer, np.int32)], True, (0, 0, 255), 2)
        # draw the spokes from inner to outer (green) so the measured gap is visible
        for (ix, iy), (ox, oy) in zip(inner, outer):
            cv2.line(out, (int(ix), int(iy)), (int(ox), int(oy)), (0, 255, 0), 1)
        cv2.circle(out, (cx, cy), 3, (255, 0, 255), -1)   # center magenta
        cv2.putText(out, f"{r['dist_mean']:.1f}px", (cx + 6, cy - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    return out


# ----------------------------------------------------------------------
def get_green(img_bgr, denoise=None):
    """
    Green channel, with optional edge-preserving denoise.
    Illumination here is green; green tested best for Cellpose DETECTION on this
    footage (red/blue/difference gave no or wrong detections), so we use it.

    denoise: None or 'bilateral'. Bilateral removes grainy sensor noise WITHOUT
    blurring the cell rim (a plain blur would destroy the edge you're measuring).
    Tested best on this footage: halved background noise, kept structure intact.
    Returns a float32 single-channel image (not yet contrast-enhanced).
    """
    out = img_bgr[:, :, 1].astype(np.float32)          # green channel
    if denoise == "bilateral":
        u8 = np.clip(out, 0, 255).astype(np.uint8)
        u8 = cv2.bilateralFilter(u8, d=9, sigmaColor=75, sigmaSpace=75)
        out = u8.astype(np.float32)
    elif denoise is not None:
        raise ValueError(f"unknown denoise '{denoise}'")
    return out


# ----------------------------------------------------------------------
# METHOD A: Cellpose detection (the reusable model), then measure
# ----------------------------------------------------------------------
def preprocess_for_detection(img_bgr, denoise=None):
    """
    Cellpose does best on an evenly-lit, decent-contrast single channel. We:
      1) green channel + optional denoise (see get_green),
      2) flatten illumination (divide out a heavy blur = background),
      3) CLAHE for local contrast.
    Returns a uint8 single-channel image.
    """
    ch = get_green(img_bgr, denoise)
    bg = cv2.GaussianBlur(ch, (0, 0), sigmaX=51)        # large-scale illumination
    flat = np.clip(ch / (bg + 1e-6) * bg.mean(), 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(flat)


def _want_gpu(device):
    """'auto' -> use CUDA if PyTorch can see a GPU; 'gpu' -> force; 'cpu' -> never."""
    if device == "cpu":
        return False
    try:
        import torch
        ok = torch.cuda.is_available()
    except ImportError:
        ok = False
    if ok:
        import torch
        log(f"using GPU: {torch.cuda.get_device_name(0)}")
    elif device == "gpu":
        log("WARNING: --device gpu requested but PyTorch sees no CUDA GPU; using CPU")
    else:
        log("no CUDA GPU visible to PyTorch; using CPU")
    return ok


def run_cellpose(img_bgr, gray, diameter=None, save_masks=None, load_masks=None,
                 denoise=None, device="auto", cellprob=0.0, flow=0.4):
    """
    Detection via Cellpose (pretrained). Targets Cellpose v4 / Cellpose-SAM
    (the current version: models.CellposeModel, no `channels` arg, channel-order
    invariant). Falls back to the older v2/v3 Cellpose class if v4 isn't present.
    Measurement is unchanged: each returned mask is fed to the spoke method.

    Mask caching: pass load_masks=<file.npz> to skip the slow inference and reuse
    a previous run's masks; pass save_masks=<file.npz> to store this run's masks
    so future measurement tweaks are instant (no re-inference).
    """
    # --- Fast path: load cached masks, skip the model entirely ---
    if load_masks is not None:
        import os
        if os.path.exists(load_masks):
            log(f"loading cached masks from {load_masks} (skipping inference)")
            data = np.load(load_masks)
            masks, proc = data["masks"], data["proc"]
            return _measure_all(masks, proc)
        else:
            log(f"cache {load_masks} not found; running inference instead")

    from cellpose import models

    # Build a 3-channel input. The green channel carries the cell structure here;
    # put it in ch0, a lightly-processed copy in ch1, zeros in ch2 (v4 uses the
    # first 3 channels and is channel-order invariant).
    proc = preprocess_for_detection(img_bgr, denoise=denoise)          # single-channel, illum-flattened
    stack = np.stack([proc, proc, np.zeros_like(proc)], axis=-1)
    log(f"preprocessed panel, shape={stack.shape}")

    masks = None

    # --- Cellpose v4 / SAM: CellposeModel, no model_type, no channels ---
    if hasattr(models, "CellposeModel"):
        log("loading CellposeModel (first run loads 1.15GB into memory)...")
        use_gpu = _want_gpu(device)
        model = models.CellposeModel(gpu=use_gpu)
        log(f"model loaded. running inference on {'GPU' if use_gpu else 'CPU'}...")
        with cellpose_progress(batch_size=8):
            out = model.eval(
                stack,
                batch_size=8,
                diameter=diameter,
                flow_threshold=flow,
                cellprob_threshold=cellprob,
                normalize={"tile_norm_blocksize": 100},   # handles uneven illumination
            )
        masks = out[0]        # eval returns (masks, flows, styles[, diams]) — masks is first
        log("inference done.")

    # --- Older v2/v3 fallback ---
    if masks is None and hasattr(models, "Cellpose"):
        model = models.Cellpose(gpu=_want_gpu(device), model_type="cyto3")
        out = model.eval(stack, diameter=diameter, channels=[0, 0])
        masks = out[0]

    if masks is None:
        raise RuntimeError("No usable Cellpose model class found.")

    # --- Save masks for instant future iteration ---
    if save_masks is not None:
        np.savez_compressed(save_masks, masks=masks, proc=proc)
        log(f"saved masks to {save_masks} (reuse with --load-masks {save_masks})")

    return _measure_all(masks, proc)


def _measure_one(gray, cell):
    """Dispatch to the chosen measurement method."""
    if MEASURE_METHOD == "boundary":
        return measure_by_boundary_refine(gray, cell)
    if MEASURE_METHOD == "inner2outer":
        return measure_inner_to_outer(gray, cell)
    return measure_center_to_ring(gray, cell)


def _measure_all(masks, proc):
    """Feed each Cellpose mask label to the chosen measurement."""
    results = []
    n = int(masks.max())
    labels = range(1, n + 1)
    if tqdm is not None and n:
        labels = tqdm(labels, desc="measuring cells", unit="cell", dynamic_ncols=True)
    for label in labels:
        cell = (masks == label).astype(np.uint8) * 255
        if cv2.countNonZero(cell) < 200:        # drop tiny specks
            continue
        m = _measure_one(proc, cell)
        if m:
            results.append(m)
    print(f"[cellpose] detected {n} raw masks, kept {len(results)} after size filter")
    return results


# ----------------------------------------------------------------------
# METHOD B: pure OpenCV fallback (no model download)
# ----------------------------------------------------------------------
def run_opencv(img_bgr, gray):
    # The cells here are DARKER structure (rim + inner spot) on a bright field,
    # so we detect dark features by inverting before thresholding.
    g = cv2.normalize(cv2.GaussianBlur(gray, (5, 5), 0), None, 0, 255,
                      cv2.NORM_MINMAX).astype(np.uint8)
    inv = 255 - g
    _, dark = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    cnts, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    H, W = gray.shape
    frame_area = H * W

    results = []
    for c in cnts:
        area = cv2.contourArea(c)
        # Size gate: not tiny specks, not huge background/panel blobs.
        if area < 300 or area > 0.25 * frame_area:
            continue
        if len(c) < 5:
            continue

        # --- Shape gates that reject non-cells (this is what stops the code
        #     from tracing panel borders or the green glare region).
        x, y, bw, bh = cv2.boundingRect(c)
        # 1) reject anything touching the image edge (kills collage/panel borders)
        if x <= 1 or y <= 1 or x + bw >= W - 1 or y + bh >= H - 1:
            continue
        # 2) reject extreme aspect ratios (cells are ovals, not slivers/rectangles)
        (_, _), (MA, ma), _ = cv2.fitEllipse(c)
        aspect = max(MA, ma) / max(1.0, min(MA, ma))
        if aspect > 6:
            continue
        # 3) reject non-solid blobs (real cells are fairly filled shapes)
        hull = cv2.convexHull(c)
        solidity = area / max(1.0, cv2.contourArea(hull))
        if solidity < 0.6:
            continue

        cell = np.zeros(gray.shape, np.uint8)
        cv2.drawContours(cell, [c], -1, 255, -1)
        m = _measure_one(g, cell)
        if m:
            results.append(m)
    return results


# ----------------------------------------------------------------------
# METHOD C: local-contrast detection (no model, handles uneven lighting)
# ----------------------------------------------------------------------
def run_contrast(img_bgr, denoise=None, min_area=300, max_aspect=3.0):
    """
    For footage with a strong illumination gradient (e.g. green glare fading to
    grey), where a global Otsu threshold (run_opencv) finds nothing.

      1) flatten illumination + CLAHE (same preprocessing Cellpose gets),
      2) per pixel, how far it deviates from its local background
         (|small blur - big blur|). A cell's bright halo + dark core both
         deviate strongly; flat background doesn't,
      3) Otsu on that deviation map -> candidate blobs,
      4) fit an ellipse to each blob and use the filled ellipse as the mask
         (cells here are ovals; the raw blob outline is ragged).
    Measurement is unchanged: each mask goes to the chosen --measure method.
    """
    proc = preprocess_for_detection(img_bgr, denoise=denoise)
    small = cv2.GaussianBlur(proc, (0, 0), 3)
    background = cv2.GaussianBlur(proc, (0, 0), 25)
    dev = cv2.absdiff(small, background)
    _, th = cv2.threshold(dev, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    H, W = proc.shape
    cands = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < min_area or area > 0.25 * H * W or len(c) < 5:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if x <= 1 or y <= 1 or x + bw >= W - 1 or y + bh >= H - 1:
            continue                                   # touches the frame edge
        ellipse = cv2.fitEllipse(c)
        (_, _), (MA, ma), _ = ellipse
        if max(MA, ma) / max(1.0, min(MA, ma)) > max_aspect:
            continue                                   # streaks / glare edges
        cands.append(ellipse)

    log(f"contrast: {len(cands)} candidate blob(s) with area >= {min_area}px")
    results = []
    it = cands
    if tqdm is not None and cands:
        it = tqdm(cands, desc="measuring cells", unit="cell", dynamic_ncols=True)
    for ellipse in it:
        cell = np.zeros(proc.shape, np.uint8)
        cv2.ellipse(cell, ellipse, 255, -1)
        m = _measure_one(proc, cell)
        if m:
            results.append(m)
    return results


# ----------------------------------------------------------------------
# Helper: split a multi-panel collage into individual panels.
# The image you were given is a collage of separate microscope shots on a
# white background. Detection works best PER PANEL, not on the whole collage.
# ----------------------------------------------------------------------
def split_panels(img_bgr, min_frac=0.03):
    """Find rectangular panels separated by white gutters. Returns list of crops."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # panels are non-white; white gutter ~ >230
    nonwhite = (gray < 230).astype(np.uint8) * 255
    nonwhite = cv2.morphologyEx(nonwhite, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cnts, _ = cv2.findContours(nonwhite, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    H, W = gray.shape
    panels = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if w * h < min_frac * H * W:      # ignore small noise
            continue
        # inset a few px so panel borders aren't included
        pad = 4
        crop = img_bgr[y + pad:y + h - pad, x + pad:x + w - pad]
        if crop.size:
            panels.append(((x, y), crop))
    return panels


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--method", choices=["cellpose", "opencv", "contrast"], default="opencv",
                    help="'contrast' = local-contrast detection, no model; use it "
                         "when lighting is very uneven and the others find nothing.")
    ap.add_argument("--cellprob", type=float, default=0.0,
                    help="[cellpose] detection threshold. Lower (e.g. -2 to -4) "
                         "finds fainter cells; higher is stricter.")
    ap.add_argument("--flow", type=float, default=0.4,
                    help="[cellpose] flow error threshold. Higher (e.g. 0.8) keeps "
                         "irregular/faint cells that the default 0.4 rejects.")
    ap.add_argument("--ray-margin", type=float, default=None,
                    help="Stop each measurement ray at (distance to mask edge) x this. "
                         "Cellpose masks hug the dark core, so ~2.0 reaches the outer "
                         "ring without running into faint rings beyond it. "
                         "Default: off for cellpose/opencv (3x radius), 1.15 for contrast.")
    ap.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto",
                    help="[cellpose] 'auto' uses your NVIDIA GPU if PyTorch sees it.")
    ap.add_argument("--min-area", type=float, default=300,
                    help="[contrast] ignore blobs smaller than this many px "
                         "(raise to e.g. 3000 to keep only the big cells).")
    ap.add_argument("--split", action="store_true",
                    help="Treat the input as a multi-panel collage and process each panel.")
    ap.add_argument("--diameter", type=float, default=None,
                    help="Approx cell diameter in px for Cellpose. Try 40-120 if it misses.")
    ap.add_argument("--save-masks", default=None,
                    help="Save Cellpose masks to this .npz for instant re-runs.")
    ap.add_argument("--load-masks", default=None,
                    help="Load masks from this .npz and skip inference entirely.")
    ap.add_argument("--denoise", choices=["bilateral"], default=None,
                    help="Edge-preserving denoise before measurement. 'bilateral' "
                         "tested best on this footage (halves noise, keeps the rim).")
    ap.add_argument("--measure", choices=["spoke", "boundary", "inner2outer"],
                    default="spoke",
                    help="Measurement: 'spoke' (center-out rays), 'boundary' (grow "
                         "Cellpose outline to the rim), or 'inner2outer' (gap between "
                         "inner dark edge and outer ring -- the literal task).")
    ap.add_argument("--shade", action="store_true",
                    help="Shade the band between inner and outer rings so the "
                         "measured gap is visually obvious (best with --measure inner2outer).")
    ap.add_argument("--out", default="bacteria_annotated.png")
    args = ap.parse_args()

    global MEASURE_METHOD, CLIP_RAYS_TO_MASK, RAY_MARGIN
    MEASURE_METHOD = args.measure
    CLIP_RAYS_TO_MASK = (args.method == "contrast") or args.ray_margin is not None
    if args.ray_margin is not None:
        RAY_MARGIN = args.ray_margin

    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"Could not read image: {args.image}")

    def analyze(im):
        gr = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        if args.method == "contrast":
            return run_contrast(im, denoise=args.denoise, min_area=args.min_area)
        if args.method == "cellpose":
            try:
                return run_cellpose(im, gr, diameter=args.diameter,
                                    save_masks=args.save_masks,
                                    load_masks=args.load_masks,
                                    denoise=args.denoise,
                                    device=args.device,
                                    cellprob=args.cellprob,
                                    flow=args.flow)
            except Exception as e:
                import traceback
                print(f"[cellpose failed: {e}]")
                traceback.print_exc()
                print("[falling back to opencv]")
                return run_opencv(im, gr)
        return run_opencv(im, gr)

    # Build a list of (image, x_offset, y_offset) regions to analyze.
    if args.split:
        regions = [(crop, ox, oy) for (ox, oy), crop in split_panels(img)]
        print(f"Split into {len(regions)} panel(s).")
    else:
        regions = [(img, 0, 0)]

    out = img.copy()
    total = 0
    for i, (crop, ox, oy) in enumerate(regions, 1):
        log(f"analyzing panel {i}/{len(regions)} (size {crop.shape[1]}x{crop.shape[0]})...")
        results = analyze(crop)
        log(f"panel {i}: {len(results)} cell(s) measured")
        for r in results:
            total += 1
            cx, cy = r["center"]
            print(f"  Cell {total}: center=({cx + ox:.0f},{cy + oy:.0f})  "
                  f"center-to-ring mean={r['dist_mean']:.1f}px  "
                  f"(min={r['dist_min']:.1f}, max={r['dist_max']:.1f})")
            # shift all drawn geometry back into full-image coordinates
            r["ring_contour"] = r["ring_contour"] + np.array([[ox, oy]])
            r["center"] = (cx + ox, cy + oy)
            r["inner_pts"] = [(px + ox, py + oy) for (px, py) in r.get("inner_pts", [])]
            r["outer_pts"] = [(px + ox, py + oy) for (px, py) in r.get("outer_pts", [])]
        out = annotate(out, results, shade_gap=args.shade)

    if total == 0:
        print("No cells detected. Try --split (for a collage) or --method cellpose, "
              "or crop closer to a single cell.")
        return

    print(f"\nDetected {total} cell(s) total.")
    cv2.imwrite(args.out, out)
    print(f"Annotated image saved to: {args.out}")


if __name__ == "__main__":
    main()