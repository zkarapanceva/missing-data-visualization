"""Measures on the rendered images."""
import numpy as np
from skimage.metrics import structural_similarity

THRESHOLD = 64
DARK_THRESHOLD = 200


def differing_pixels(first_value, second_value):
    return int((np.abs(first_value.astype(int) - second_value.astype(int)) > THRESHOLD).sum())


def similarity(first_value, second_value):
    return float(structural_similarity(first_value, second_value, data_range=255, gaussian_weights=True,
                                       sigma=1.5, use_sample_covariance=False))


def blank_columns(image):
    return int((~(image < DARK_THRESHOLD).any(axis=0)).sum())
