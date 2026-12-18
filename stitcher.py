"""N-image panorama: SIFT, ratio test, own RANSAC homography, automatic order, multi-band blend."""
from collections import deque

import cv2
import numpy as np


def cylindrical(img, f):
    """Project onto a cylinder, so a wide sweep does not explode at the ends."""
    h, w = img.shape[:2]
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    t = (x - w / 2) / f
    mx, my = f * np.tan(t) + w / 2, (y - h / 2) / np.cos(t) + h / 2
    out = cv2.remap(img, mx, my, cv2.INTER_LINEAR)
    mask = cv2.remap(np.full((h, w), 255, np.uint8), mx, my, cv2.INTER_NEAREST)
    return out, cv2.erode(mask, np.ones((5, 5), np.uint8), borderValue=0)


def dlt(a, b):
    """Normalised direct linear transform, a -> b."""
    def norm(p):
        c, s = p.mean(0), np.sqrt(2) / (np.linalg.norm(p - p.mean(0), axis=1).mean() + 1e-9)
        return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
    Ta, Tb = norm(a), norm(b)
    ah, bh = np.c_[a, np.ones(len(a))] @ Ta.T, np.c_[b, np.ones(len(b))] @ Tb.T
    z = np.zeros_like(ah)
    A = np.r_[np.c_[-ah, z, bh[:, :1] * ah], np.c_[z, -ah, bh[:, 1:2] * ah]]
    H = np.linalg.inv(Tb) @ np.linalg.svd(A)[2][-1].reshape(3, 3) @ Ta
    return H / H[2, 2]


def apply(H, p):
    with np.errstate(all="ignore"):
        q = np.c_[p, np.ones(len(p))] @ H.T
        return q[:, :2] / q[:, 2:]


def ransac(a, b, thr=3.0, iters=1500, seed=0):
    rng, best = np.random.default_rng(seed), np.zeros(len(a), bool)
    i = 0
    while i < iters:
        pick = rng.choice(len(a), 4, replace=False)
        i += 1
        try:
            H = dlt(a[pick], b[pick])
        except np.linalg.LinAlgError:
            continue
        with np.errstate(all="ignore"):
            inl = np.linalg.norm(apply(H, a) - b, axis=1) < thr
        if inl.sum() > best.sum():
            best = inl
            iters = min(iters, int(np.log(0.001) / np.log(1 - min(0.999, inl.mean()) ** 4 + 1e-12)) + 50)
    if best.sum() < 8:
        return None, best
    for _ in range(3):
        H = dlt(a[best], b[best])
        best = np.linalg.norm(apply(H, a) - b, axis=1) < thr
    return dlt(a[best], b[best]), best


def match(d1, d2, ratio=0.75):
    return [m for m, n in cv2.BFMatcher().knnMatch(d1, d2, k=2) if m.distance < ratio * n.distance]


def rigid(a, b):
    """Least-squares rotation + translation, the right motion model once photos are on a cylinder."""
    ca, cb = a.mean(0), b.mean(0)
    U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
    R = Vt.T @ np.diag([1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    T = np.eye(3)
    T[:2, :2], T[:2, 2] = R, cb - R @ ca
    return T


def estimate_focal(photos):
    """Pick the focal length whose cylinder makes neighbouring photos differ by a pure shift."""
    sift = cv2.SIFT_create(1500)
    feats = [sift.detectAndCompute(cv2.cvtColor(p, cv2.COLOR_BGR2GRAY), None) for p in photos]
    pairs = []
    for i in range(len(photos)):
        for j in range(i + 1, len(photos)):
            ms = match(feats[i][1], feats[j][1])
            if len(ms) > 30:
                a = np.float64([feats[i][0][m.queryIdx].pt for m in ms])
                b = np.float64([feats[j][0][m.trainIdx].pt for m in ms])
                _, inl = ransac(a, b, iters=500)
                if inl.sum() > 8 + 0.3 * len(ms):
                    pairs.append((a[inl], b[inl]))
    h, w = photos[0].shape[:2]

    def cost(f):
        def cyl(p):
            x = (p[:, 0] - w / 2) / f
            return np.c_[f * np.arctan(x), (p[:, 1] - h / 2) / np.hypot(1, x)]
        return np.mean([np.linalg.norm(apply(rigid(cyl(a), cyl(b)), cyl(a)) - cyl(b), axis=1).mean() for a, b in pairs])
    if not pairs:
        raise SystemExit("The photos do not overlap enough to be matched")
    return float(min(np.geomspace(0.5 * w, 6 * w, 60), key=cost))


def align(imgs, masks, cylinder=False):
    """Match every pair, then chain transforms outwards from the best connected image."""
    sift = cv2.SIFT_create(3000)
    feats = [sift.detectAndCompute(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY), m) for i, m in zip(imgs, masks)]
    n, H, stats = len(imgs), {}, {}
    for i in range(n):
        for j in range(i + 1, n):
            ms = match(feats[i][1], feats[j][1])
            if len(ms) < 12:
                continue
            a = np.float64([feats[i][0][m.queryIdx].pt for m in ms])
            b = np.float64([feats[j][0][m.trainIdx].pt for m in ms])
            h, inl = ransac(a, b)
            # Accept only pairs with clearly more inliers than chance (Brown and Lowe's rule).
            if h is not None and inl.sum() > 8 + 0.3 * len(ms):
                h = rigid(a[inl], b[inl]) if cylinder else h
                H[i, j], H[j, i] = h, np.linalg.inv(h)
                stats[i, j] = (int(inl.sum()), len(ms))
    # Maximum spanning tree on inlier counts finds which photos are neighbours.
    tree, seen = {k: [] for k in range(n)}, list(range(n))

    def root(x):
        while seen[x] != x:
            x = seen[x]
        return x
    used = []
    for (i, j), _ in sorted(stats.items(), key=lambda kv: -kv[1][0]):
        if root(i) != root(j):
            seen[root(i)] = root(j)
            tree[i].append(j); tree[j].append(i)
            used.append((i, j))

    def walk(s):
        dist, q, G = {s: 0}, deque([s]), {s: np.eye(3)}
        while q:
            u = q.popleft()
            for v in tree[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    G[v] = G[u] @ H[v, u]
                    q.append(v)
        return dist, G
    walks = [walk(s) for s in range(n)]
    ref = max(range(n), key=lambda s: (len(walks[s][0]), -max(walks[s][0].values())))
    G = walks[ref][1]
    order = sorted(G, key=lambda k: apply(G[k], np.array([[imgs[k].shape[1] / 2, imgs[k].shape[0] / 2]]))[0, 0])
    return G, order, {e: stats[e] for e in used}


def multiband(layers, weights, levels=5):
    """Laplacian-pyramid blend: low frequencies mix widely, details switch sharply."""
    best = np.argmax(np.stack(weights), 0)
    num = den = None
    for k, (img, w) in enumerate(zip(layers, weights)):
        g = [img.astype(np.float32)]
        m = [((best == k) & (w > 0)).astype(np.float32)]
        for _ in range(levels):
            g.append(cv2.pyrDown(g[-1])); m.append(cv2.pyrDown(m[-1]))
        lap = [g[i] - cv2.pyrUp(g[i + 1], dstsize=g[i].shape[1::-1]) for i in range(levels)] + [g[-1]]
        if num is None:
            num, den = [0] * (levels + 1), [0] * (levels + 1)
        for i in range(levels + 1):
            num[i] = num[i] + lap[i] * m[i][..., None]
            den[i] = den[i] + m[i]
    pyr = [a / (b[..., None] + 1e-6) for a, b in zip(num, den)]
    out = pyr[-1]
    for i in range(levels - 1, -1, -1):
        out = cv2.pyrUp(out, dstsize=pyr[i].shape[1::-1]) + pyr[i]
    return np.clip(out, 0, 255).astype(np.uint8)


def stitch(photos, focal=None, blend="multiband"):
    """focal in pixels, or "auto", turns on the cylindrical projection (best for 4 or more photos)."""
    if focal == "auto":
        focal = estimate_focal(photos)
    warped = [cylindrical(p, focal) if focal else (p, np.full(p.shape[:2], 255, np.uint8)) for p in photos]
    imgs, masks = map(list, zip(*warped))
    G, order, stats = align(imgs, masks, bool(focal))
    box = np.vstack([apply(G[k], np.array([[0, 0], [imgs[k].shape[1], 0], [imgs[k].shape[1], imgs[k].shape[0]], [0, imgs[k].shape[0]]], float)) for k in order])
    lo, hi = np.floor(box.min(0)), np.ceil(box.max(0))
    size = tuple(int(v) for v in hi - lo)
    if max(size) > 20000:
        raise SystemExit("Field of view too wide for a flat panorama: pass --focal to use the cylinder.")
    T = np.array([[1, 0, -lo[0]], [0, 1, -lo[1]], [0, 0, 1]])
    layers, weights = [], []
    for k in order:  # warpPerspective does the inverse warping
        M = T @ G[k]
        m = masks[k].copy()
        m[[0, -1]] = 0; m[:, [0, -1]] = 0
        layers.append(cv2.warpPerspective(imgs[k], M, size, borderMode=cv2.BORDER_REPLICATE))
        weights.append(cv2.warpPerspective(cv2.distanceTransform(m, cv2.DIST_L2, 3), M, size))
    W = np.stack(weights)
    if blend == "multiband":
        out = multiband(layers, weights)
    elif blend == "feather":
        out = sum(l.astype(np.float32) * w[..., None] for l, w in zip(layers, W)) / (W.sum(0)[..., None] + 1e-6)
        out = out.astype(np.uint8)
    else:  # plain overwrite, kept for comparison
        out = np.zeros_like(layers[0])
        for l, w in zip(layers, W):
            out[w > 0] = l[w > 0]
    cover = W.max(0) > 0
    out[~cover] = 0
    return crop(out, cover), order, stats


def crop(img, cover):
    """Trim the rows and columns that are mostly empty."""
    for t in (0.97, 0.9, 0.8):
        rows = np.where(cover.mean(1) > t)[0]
        if len(rows) > 0.5 * len(cover):
            img, cover = img[rows[0]:rows[-1] + 1], cover[rows[0]:rows[-1] + 1]
            break
    cols = np.where(cover.mean(0) > 0.9)[0]
    return img[:, cols[0]:cols[-1] + 1] if len(cols) else img
