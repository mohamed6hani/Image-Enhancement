"""Measure how much each step really helps. Run `python measure.py`.

A sharp picture is damaged on purpose (shrunk, or given grain), repaired, and
compared with the untouched original.
"""

import cv2
import numpy as np
from PIL import Image
from skimage import data
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from enhance import SCALE, denoise, resize, upscale

# Free sample pictures that come with scikit-image.
SAMPLES = {"cat": data.chelsea, "astronaut": data.astronaut, "coffee": data.coffee}
SIZE = 256


def sample(name):
    """Return the middle of a sample picture, in OpenCV's colour order."""
    picture = cv2.cvtColor(SAMPLES[name](), cv2.COLOR_RGB2BGR)
    top, left = ((side - SIZE) // 2 for side in picture.shape[:2])
    return picture[top : top + SIZE, left : left + SIZE].copy()


def shrink(picture):
    """Shrink with Pillow's smooth bicubic filter, the usual way to test upscaling."""
    height, width = picture.shape[:2]
    size = (width // SCALE, height // SCALE)
    return np.asarray(Image.fromarray(picture).resize(size, Image.Resampling.BICUBIC))


def add_grain(picture, amount=15):
    grain = np.random.default_rng(0).normal(0, amount, picture.shape)
    return np.clip(picture + grain, 0, 255).round().astype(np.uint8)


def score(original, repaired):
    """Return PSNR and SSIM. Higher means closer to the original."""
    if original.shape != repaired.shape:
        raise ValueError(f"Sizes differ: {original.shape} and {repaired.shape}")
    return (
        peak_signal_noise_ratio(original, repaired, data_range=255),
        structural_similarity(original, repaired, channel_axis=2, data_range=255),
    )


def old_score(small, large):
    """The 2024 method: shrink the result and compare it with its own input."""
    height, width = small.shape[:2]
    return score(small, cv2.resize(large, (width, height), interpolation=cv2.INTER_LINEAR))


def results():
    """Return {row name: (PSNR, SSIM)}, averaged over the sample pictures."""
    rows = {}
    for name in SAMPLES:
        original = sample(name)
        small, grainy = shrink(original), add_grain(original)
        plain, edsr = resize(small), upscale(small)
        for row, value in {
            "4x larger: plain resizing": score(original, plain),
            "4x larger: EDSR": score(original, edsr),
            "Grain: not cleaned": score(original, grainy),
            "Grain: denoised": score(original, denoise(grainy)),
            "2024 method: plain resizing": old_score(small, plain),
            "2024 method: EDSR": old_score(small, edsr),
        }.items():
            rows.setdefault(row, []).append(value)
    return {row: tuple(np.mean(values, axis=0)) for row, values in rows.items()}


if __name__ == "__main__":
    print(f"{'':30}{'PSNR':>8}{'SSIM':>8}")
    for row, (psnr, ssim) in results().items():
        print(f"{row:30}{psnr:>8.2f}{ssim:>8.3f}")
