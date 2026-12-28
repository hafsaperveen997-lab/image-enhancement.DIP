"""
Unsharp Masking - Medical Image Enhancement (X-ray / MRI)
Digital Image Processing - Group 3, BS CS 5th Semester, MNSUAM

Member: Hafsa Parveen (2024-UAM-1971)
Role: Unsharp Masking (+ Report/Presentation)

What it does (simple words):
Unsharp Masking makes edges in an image look sharper. First a
blurred copy of the image is made. Subtracting the blurred copy
from the original leaves only the edge/detail part (the "mask").
This detail is then added back to the original, multiplied by
the amount value:

    sharpened = original + amount * (original - blurred)

A higher amount means stronger sharpening; too much creates
bright halos around edges. The radius controls the blur size.
In our pipeline this step runs last, after denoising and CLAHE,
so edges are sharpened without sharpening the noise.

This is the exact function used in the Group 3 desktop app
(enhancement.py). Enhancement aid only - not a diagnostic tool.

Run this file directly to test it on a sample image:
    python unsharp_masking.py
"""

import os

import cv2


def unsharp_mask(gray, amount=1.5, radius=3):
    """Unsharp masking: sharpened = original + amount * (original - blurred)."""
    r = int(radius)
    k = r if r % 2 == 1 else r + 1
    blurred = cv2.GaussianBlur(gray, (k, k), 0)
    return cv2.addWeighted(gray, 1.0 + float(amount), blurred, -float(amount), 0)


if __name__ == "__main__":
    # Try a real sample image from the project first.
    # In the repo this file lives in techniques/, samples are in ../samples.
    here = os.path.dirname(os.path.abspath(__file__))
    sample = os.path.join(here, "..", "samples", "mri-brain.jpg")
    gray = cv2.imread(sample, cv2.IMREAD_GRAYSCALE) if os.path.exists(sample) else None
    if gray is None:  # also try ../../samples (local pack layout)
        alt = os.path.join(here, "..", "..", "samples", os.path.basename(sample))
        gray = cv2.imread(alt, cv2.IMREAD_GRAYSCALE) if os.path.exists(alt) else None

    if gray is None:
        # No sample found: make a small synthetic image instead.
        import numpy as np

        gray = (np.random.default_rng(42).normal(120, 25, (256, 256))).clip(0, 255).astype("uint8")
        print("Sample image not found, using a synthetic image.")

    enhanced = unsharp_mask(gray, amount=1.5, radius=3)
    print(f"Input : shape={gray.shape}, mean={gray.mean():.1f}, std={gray.std():.1f}")
    print(f"Output: shape={enhanced.shape}, mean={enhanced.mean():.1f}, std={enhanced.std():.1f}")
    print("Unsharp Masking ran successfully.")
