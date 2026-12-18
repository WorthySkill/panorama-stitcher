"""Usage:
  python main.py stitch samples --focal auto --out panorama.jpg   photos in any order
  python main.py eval
  python main.py demo
"""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np

import stitcher
from utils import caption, fit, read, save_gif, save_results

FOCAL = "auto"


def load(folder):
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if len(files) < 2:
        raise SystemExit("Need at least two overlapping photos")
    return files, [fit(i, width=1100) if i.shape[1] > 1100 else i for i in map(read, files)]


def shuffled():
    files, photos = load("samples")
    idx = list(range(len(photos)))
    random.Random(4).shuffle(idx)
    return idx, [files[i].stem for i in idx], [photos[i] for i in idx]


def evaluate():
    idx, names, photos = shuffled()
    pano, order, stats = stitcher.stitch(photos, FOCAL)
    cv2.imwrite("panorama.jpg", pano)
    got = [idx[k] for k in order]
    inl, tot = map(sum, zip(*stats.values()))
    save_results({"photos": len(photos), "input_order": names, "recovered_order": [names[k] for k in order],
                  "order_correct": got in (sorted(got), sorted(got)[::-1]) and len(got) == len(photos),
                  "ransac_inliers": f"{inl}/{tot}", "ransac_inlier_pct": round(100 * inl / tot, 1),
                  "panorama_px": f"{pano.shape[1]}x{pano.shape[0]}"})


def demo():
    _, names, photos = shuffled()
    fr = []
    sheet = np.vstack([np.hstack([caption(fit(p, width=330), n) for n, p in zip(names[i:i + 3], photos[i:i + 3])]) for i in (0, 3)])
    fr.append(caption(sheet, "Input: six shuffled photos"))
    for mode, text in (("none", "Aligned, no blending: seams visible"), ("multiband", "Multi-band blend")):
        p, _, _ = stitcher.stitch(photos, FOCAL, mode)
        fr.append(caption(fit(p, width=990), text))
    save_gif(fr, ms=2000, width=990)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["stitch", "eval", "demo"])
    ap.add_argument("folder", nargs="?", default="samples")
    ap.add_argument("--focal", type=lambda v: v if v == "auto" else float(v), help="auto, or the focal length in pixels at 1100 px width; omit for a flat panorama of 2-3 photos")
    ap.add_argument("--blend", default="multiband", choices=["multiband", "feather", "none"])
    ap.add_argument("--out", default="panorama.jpg")
    a = ap.parse_args()
    if a.cmd == "stitch":
        files, photos = load(a.folder)
        pano, order, _ = stitcher.stitch(photos, a.focal, a.blend)
        cv2.imwrite(a.out, pano)
        print("order:", " > ".join(files[k].stem for k in order), "| wrote", a.out, pano.shape[1], "x", pano.shape[0])
    else:
        evaluate() if a.cmd == "eval" else demo()
