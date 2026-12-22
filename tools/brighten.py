"""Brighten and match Kuji Ku listing photos.

Lou photographs everything on the same white surface, so that surface is the reference:
work out how bright and what tint it is across the photo, then correct the whole photo so
the surface comes out the same clean white every time. Only light is changed: nothing is
cut out, painted over or recoloured.

Usage: python3 brighten.py [--light-only] OUT_DIR photo.jpg [photo.jpg ...]
--light-only leaves the colour tint alone: use it for a pale coloured item that fills the photo.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

TARGET = 238          # brightness the white surface ends up at (0-255)
MAX_GAIN = 4.0        # most we ever lift, in linear light (about 2 camera stops)
MAX_TINT = 0.4        # most the colour tint is corrected when plenty of the surface shows
CLOSE_UP = 0.40       # below this share of surface, a pale item could be mistaken for it,
CLOSE_UP_TINT = 0.06  # so the tint is barely touched and only the brightness is matched
MIN_SURFACE = 0.06    # below this share of visible surface, use the gentle fallback

_x = np.arange(256) / 255.0
TO_LINEAR = np.where(_x <= 0.04045, _x / 12.92, ((_x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def to_srgb(v):
    v = np.clip(v, 0, 1)
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * np.power(v, 1 / 2.4) - 0.055)


def surface_mask(small):
    """Pale, plain, smooth areas joined to the edge of the photo."""
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, a, b = lab[..., 0], lab[..., 1] - 128, lab[..., 2] - 128
    smooth = cv2.GaussianBlur(L, (0, 0), 2.5)
    gx, gy = cv2.Sobel(smooth, cv2.CV_32F, 1, 0), cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
    ok = (np.hypot(a, b) < 22) & (np.hypot(gx, gy) < 14) & (L > max(70, np.percentile(L, 97) * 0.5))
    ok = cv2.morphologyEx(ok.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    _, lab_ids = cv2.connectedComponents(ok)
    edge = np.concatenate([lab_ids[:3].ravel(), lab_ids[-3:].ravel(), lab_ids[:, :3].ravel(), lab_ids[:, -3:].ravel()])
    ids, n = np.unique(edge[edge > 0], return_counts=True)
    return np.isin(lab_ids, ids[n > 25])


def light_field(small, mask, max_tint):
    """Smooth map of the light falling on the surface, one value per colour channel."""
    h, w = mask.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x, y = xx / w * 2 - 1, yy / h * 2 - 1
    full = np.stack([np.ones_like(x), x, y, x * x, y * y, x * y], -1)
    logs = np.log(TO_LINEAR[small] + 1e-4)
    lum = logs.mean(-1)
    keep = mask.copy()
    for _ in range(6):
        A, t = full[keep], lum[keep]
        ridge = np.diag([0, 1, 1, 6, 6, 6]) * len(t) * 0.004
        c = np.linalg.solve(A.T @ A + ridge, A.T @ t)
        r = lum - full @ c
        s = max(0.05, np.median(np.abs(r[keep])) * 1.5)
        keep = mask & (r > -1.5 * s) & (r < 3 * s)   # shadows are dropped sooner than highlights
    lo, hi = np.percentile(lum[keep], [2, 98])
    light = np.clip(full @ c, lo, hi)
    tint = [np.median((logs[..., k] - lum)[keep]) for k in range(3)]
    return np.stack([light + np.clip(t, -max_tint, max_tint) for t in tint], -1)


def brighten(img, light_only=False):
    h, w = img.shape[:2]
    small = cv2.resize(img, (300, round(300 * h / w)), interpolation=cv2.INTER_AREA)
    mask = surface_mask(small)
    share = float(mask.mean())
    if share >= MIN_SURFACE:
        max_tint = 0 if light_only else MAX_TINT if share >= CLOSE_UP else CLOSE_UP_TINT
        gain = TO_LINEAR[TARGET] / np.exp(light_field(small, mask, max_tint))
        gain = np.clip(gain, 0.8, MAX_GAIN)
        how = "matched"
    else:
        top = np.percentile(small.max(-1), 99)
        gain = np.full(small.shape, np.clip(TO_LINEAR[245] / TO_LINEAR[int(top)], 1, 1.8), np.float32)
        how = "gentle"
    gain = cv2.resize(gain.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    lin = cv2.LUT(img, TO_LINEAR) * gain
    bright = np.percentile(lin[::8, ::8].max(-1), 97)      # hold back if white fur, paper etc. would burn out
    lin *= np.clip(1.0 / bright, 0.75, 1)
    knee = 0.70                                       # roll highlights off instead of clipping them
    peak = lin.max(-1, keepdims=True)
    rolled = np.where(peak > knee, knee + (1 - knee) * (1 - np.exp(-(peak - knee) / (1 - knee))), peak)
    lin *= rolled / np.maximum(peak, 1e-6)
    out = (to_srgb(lin) * 255 + 0.5).astype(np.uint8)
    out = cv2.addWeighted(out, 1.25, cv2.GaussianBlur(out, (0, 0), 1.2), -0.25, 0)
    return out, how, share, float(np.median(gain))


def run(job):
    src, out_dir, light_only = job
    out, how, share, gain = brighten(cv2.imread(src), light_only)
    cv2.imwrite(os.path.join(out_dir, os.path.basename(src)), out, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return f"{os.path.basename(src)}: {how}, surface {share:.0%}, lift x{gain:.2f}"


if __name__ == "__main__":
    args = sys.argv[1:]
    light_only = "--light-only" in args
    out_dir, *photos = [a for a in args if a != "--light-only"]
    os.makedirs(out_dir, exist_ok=True)
    if any(os.path.abspath(os.path.dirname(p)) == os.path.abspath(out_dir) for p in photos):
        sys.exit("OUT_DIR must be a different folder from the photos")
    cv2.setNumThreads(1)
    with ProcessPoolExecutor() as pool:
        for line in pool.map(run, [(p, out_dir, light_only) for p in photos]):
            print(line)
