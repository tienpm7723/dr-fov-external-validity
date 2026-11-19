"""Fundus preprocessing options shared by all training scripts.

none   : image as provided (224x224 Roboflow export)
ben    : Ben Graham (Kaggle DR 2015 winner) local-average colour subtraction
         4*I - 4*GaussianBlur(I, sigma=size/30) + 128, then FOV mask
clahe  : CLAHE on the L channel of LAB (clip 2.0, 8x8 tiles)
"""
import cv2
import numpy as np
from PIL import Image

CHOICES = ["none", "ben", "clahe", "fovnorm", "fovnorm_ben"]


def _fov(arr):
    m = (arr.max(axis=2) > 15).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)).astype(bool)


_MASK_CACHE = {}


def _std_mask(S):
    """Identical mask for every image: inscribed circle (r = 0.47 S, which also removes the rim
    notch marker) intersected with a horizontal band (rows 10%-90%, mimicking the most cropped
    camera), so frame shape carries no information."""
    if S not in _MASK_CACHE:
        yy, xx = np.mgrid[:S, :S]
        c = (S - 1) / 2
        circ = (yy - c) ** 2 + (xx - c) ** 2 <= (0.47 * S) ** 2
        band = (yy >= 0.10 * S) & (yy <= 0.90 * S)
        _MASK_CACHE[S] = circ & band
    return _MASK_CACHE[S]


def fov_normalise(arr):
    """Crop to the FOV bounding box, resize back to the original square size, apply the standard mask."""
    S = arr.shape[0]
    m = _fov(arr)
    ys, xs = np.where(m)
    if len(ys) < 100:
        return arr
    crop = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    out = cv2.resize(crop, (S, S), interpolation=cv2.INTER_AREA)
    out[~_std_mask(S)] = 0
    return out


def ben(arr):
    sigma = arr.shape[1] / 30.0
    blur = cv2.GaussianBlur(arr, (0, 0), sigma)
    out = cv2.addWeighted(arr, 4, blur, -4, 128)
    out[~_fov(arr)] = 0
    return out


def apply(img, mode):
    if mode == "none":
        return img
    arr = np.asarray(img)
    if mode == "fovnorm":
        return Image.fromarray(fov_normalise(arr))
    if mode == "fovnorm_ben":
        f = fov_normalise(arr)
        out = ben(f)
        out[~_std_mask(f.shape[0])] = 0
        return Image.fromarray(out)
    if mode == "ben":
        sigma = arr.shape[1] / 30.0
        blur = cv2.GaussianBlur(arr, (0, 0), sigma)
        out = cv2.addWeighted(arr, 4, blur, -4, 128)
        out[~_fov(arr)] = 0
        return Image.fromarray(out)
    if mode == "clahe":
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
        return Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))
    raise ValueError(mode)
