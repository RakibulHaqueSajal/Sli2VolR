"""
Data augmentation and normalization utilities for slice pairs.
"""

import numpy as np
from random import uniform


def cap_image(image, low, high):
    """
    Window and normalize CT image to [0, 255] range.

    Args:
        image: numpy array (H, W) or (C, H, W)
        low: lower HU threshold
        high: upper HU threshold

    Returns:
        numpy array clipped and scaled to [0, 255]
    """
    img = image.copy()
    img = np.clip(img, low, high)
    img = (img - low) / (high - low + 1e-7)
    img *= 255.0
    return img


def cap_to_01(image, low, high):
    """
    Window and normalize CT image to [0, 1] range.

    Args:
        image: numpy array
        low: lower HU threshold
        high: upper HU threshold

    Returns:
        numpy array clipped and scaled to [0, 1]
    """
    img = np.clip(image.copy(), low, high)
    return (img - low) / (high - low + 1e-7)


def gamma_contrast(image, gamma=None):
    """
    Apply random gamma contrast augmentation.

    Args:
        image: numpy array in [0, 255] range
        gamma: gamma value. If None, randomly sampled from [0.5, 2.0]

    Returns:
        gamma-corrected image in [0, 255] range
    """
    if gamma is None:
        gamma = uniform(0.5, 2.0)
    x = np.clip(image / 255.0, 0, 1)
    return (np.power(x, gamma) * 255.0).astype(np.float32)


def random_crop_2d(a, b, crop_h, crop_w, rng=None):
    """
    Apply the same random crop to two 2D arrays.

    Args:
        a, b: (H, W) numpy arrays
        crop_h, crop_w: crop dimensions
        rng: numpy RandomState (optional)

    Returns:
        (a_cropped, b_cropped)
    """
    if rng is None:
        rng = np.random.RandomState()

    H, W = a.shape
    if H < crop_h or W < crop_w:
        pad_h = max(0, crop_h - H)
        pad_w = max(0, crop_w - W)
        a = np.pad(a, ((0, pad_h), (0, pad_w)), mode='edge')
        b = np.pad(b, ((0, pad_h), (0, pad_w)), mode='edge')
        H, W = a.shape

    y = rng.randint(0, H - crop_h + 1)
    x = rng.randint(0, W - crop_w + 1)
    return a[y:y + crop_h, x:x + crop_w], b[y:y + crop_h, x:x + crop_w]
