"""Small helpers shared by the scripts in this repo."""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def read(path):
    """Read an image or stop with a clear message (cv2.imread fails silently)."""
    img = cv2.imread(str(path))
    if img is None:
        raise SystemExit(f"Cannot read image: {path}")
    return img


def fit(img, width=None, height=None):
    """Resize keeping the aspect ratio."""
    h, w = img.shape[:2]
    s = width / w if width else height / h
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=interp)


def bgr(img):
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img


def caption(img, text, bar=34):
    """Put a dark title bar above an image."""
    img = bgr(img)
    out = cv2.copyMakeBorder(img, bar, 0, 0, 0, cv2.BORDER_CONSTANT, value=(38, 32, 28))
    scale = 0.6
    while cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] > img.shape[1] - 12 and scale > 0.25:
        scale -= 0.05
    cv2.putText(out, text, (8, bar - 11), cv2.FONT_HERSHEY_SIMPLEX, scale, (245, 245, 245), 1, cv2.LINE_AA)
    return out


def row(images, height=360, gap=8):
    """Lay images side by side at one height."""
    ims = [fit(bgr(i), height=height) for i in images]
    sep = np.full((height, gap, 3), 255, np.uint8)
    parts = [ims[0]]
    for i in ims[1:]:
        parts += [sep, i]
    return np.hstack(parts)


def pad_to(img, w, h):
    s = min(w / img.shape[1], h / img.shape[0])
    im = cv2.resize(bgr(img), (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    out = np.full((h, w, 3), 245, np.uint8)
    y, x = (h - im.shape[0]) // 2, (w - im.shape[1]) // 2
    out[y:y + im.shape[0], x:x + im.shape[1]] = im
    return out


def save_gif(frames, path="demo.gif", ms=900, width=800):
    """Write frames (BGR) as a looping GIF."""
    frames = [fit(bgr(f), width=width) for f in frames]
    h = max(f.shape[0] for f in frames)
    frames = [pad_to(f, width, h) if f.shape[0] != h else f for f in frames]
    pil = [Image.fromarray(f[:, :, ::-1]).quantize(128, dither=Image.Dither.NONE) for f in frames]
    pil[0].save(path, save_all=True, append_images=pil[1:], duration=ms, loop=0, optimize=False)


def save_results(data, path="results.json"):
    """Store measured numbers; the README quotes this file."""
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(data, indent=2, ensure_ascii=False))
