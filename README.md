# Panaroma-Stitching-Python

A Python/OpenCV project that stitches overlapping photos into a single panorama. It includes a **from-scratch feature pipeline** (corner detection, descriptors, matching) alongside an **OpenCV SIFT-based pipeline**, and uses a custom **RANSAC** implementation to estimate the homography between images.

## Features

- **Corner detection**: Harris-style corner response computed from Sobel gradients and Gaussian-smoothed structure tensors
- **Non-maximal suppression**: keeps strong local maxima and ranks keypoints by suppression radius, so the strongest, best-spread corners come first
- **Feature descriptors**: 128-value descriptors (4x4 cells x 8 orientation bins) normalized relative to each keypoint's dominant orientation
- **Feature matching**: ratio test on the best vs. second-best SSD
- **RANSAC homography estimation**: custom inlier counting, with the homography refit on the final inliers
- **Panorama stitching**: perspective warping onto a combined canvas and overlay of the base image
- **Sequential stitching**: merges a series of images one after another (1+2, then +3, and so on)

## How it works

1. Detect corners and compute gradient angle and magnitude
2. Suppress non-maxima and select the best keypoints
3. Build rotation-normalized descriptors for each keypoint
4. Match descriptors between image pairs using the ratio test
5. Estimate the homography with RANSAC
6. Warp and blend the images into one panorama

## Requirements

- Python 3
- NumPy
- OpenCV with contrib modules (the code uses `cv2.xfeatures2d.SIFT_create`)

```bash
pip install numpy opencv-contrib-python
```

> Note: depending on your OpenCV version, SIFT may live at `cv2.SIFT_create()` instead of `cv2.xfeatures2d`.

## Usage

Place the input images in the project folder:

- `Boxes.png`: image for the corner detection demo
- `Rainier1.png` ... `Rainier6.png`: the panorama sequence
- `userclicked1.png`, `userclicked2.png`, `userclicked3.png`: your own images (optional)

Then run:

```bash
python Project.py
```

## Output

| File | Description |
|------|-------------|
| `1a.png` | Detected corners on `Boxes.png` |
| `1b.png`, `1c.png` | Detected keypoints on the first two Rainier images |
| `2.png` | All descriptor matches between the first two images |
| `3.png` | Matches remaining after RANSAC |
| `4.png` | Stitched result of the first two images |
| `Rainier12.png` ... `Rainier123456.png` | Progressive panorama results |
| `userclicked12.png`, `userclicked123.png` | Stitched results for your own images |
