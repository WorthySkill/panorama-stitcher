# N-Image Panorama Stitcher

Stitches any number of overlapping photos, given in any order, into one seamless panorama. SIFT matching, ratio test, a homography RANSAC written from scratch, automatic ordering with a maximum spanning tree, cylindrical projection with automatic focal length, and multi-band blending.

![demo](demo.gif)

## Result

RANSAC inliers 2673/3070 (87.1%) · 6 shuffled photos put in the right order · final panorama 3037x639 px

## How to run

Needs Python 3.12 or newer.

```bash
git clone https://github.com/WorthySkill/panorama-stitcher
cd panorama-stitcher
pip install -r requirements.txt
python main.py stitch samples --focal auto --out panorama.jpg
python main.py eval
```

## Files

| File | Purpose |
|---|---|
| `stitcher.py` | matching, RANSAC, ordering, warping, blending |
| `main.py` | command line and demo |
| `utils.py` | image, GIF and results helpers |
| `results.json` | every number quoted above, written by the code |

## Data

Six river photos from OpenCV's [stitching test data](https://github.com/opencv/opencv_extra/tree/4.x/testdata/stitching). Each dataset belongs to its authors; check their terms before reusing it.

## Limits

- Turn on the spot while shooting, with about 40% overlap. Walking sideways causes parallax that no homography can fix.

<!-- reflection -->

## What I learned

RANSAC works by ignoring bad matches instead of averaging them in, which is why a few wrong ones do not ruin the result. I also learned that a wide sweep needs a cylinder, since a flat panorama stretches badly at the ends.
<!-- /reflection -->

## Built with

Python · OpenCV · NumPy. CSE381 Computer Vision, MSA University.
