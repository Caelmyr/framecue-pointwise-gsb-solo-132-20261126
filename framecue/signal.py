from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .geometry import evenly_spaced, runs


@dataclass(frozen=True)
class Profile:
    start: int
    values: np.ndarray
    support: np.ndarray

    @property
    def stop(self):
        return self.start + len(self.values)

    def restrict(self, interval):
        a = max(self.start, interval.start)
        b = min(self.stop, interval.stop)
        section = slice(a - self.start, b - self.start)
        return Profile(a, self.values[section], self.support[section])

    def points(self, limit=600, digits=5):
        picks = evenly_spaced(0, len(self.values), limit)
        return [
            [int(self.start + i), round(float(self.values[i]), digits) if self.support[i] else None]
            for i in picks
        ]


def average_axis(values, valid, axis=0, fraction=0.5):
    coverage = valid.mean(axis=axis)
    support = coverage >= fraction
    size = valid.sum(axis=axis)
    values = np.where(valid, values, 0)
    result = np.divide(values.sum(axis=axis), size, out=np.zeros(support.shape, dtype=float), where=size > 0)
    return result, support


def median_axis(values, valid, axis=0, fraction=0.5):
    if axis == 1:
        values, valid = values.T, valid.T
    support = valid.mean(axis=0) >= fraction
    result = np.zeros(values.shape[1], dtype=float)
    columns = np.flatnonzero(support)
    if len(columns):
        selected = values[:, columns]
        accepted = valid[:, columns]
        masked = np.where(accepted, selected, np.nan)
        result[columns] = np.nanmedian(masked, axis=0)
    return result, support


def dc_removed(points, width):
    return points - ndimage.uniform_filter1d(points, size=width, mode="nearest")


def masked_blur(values, support, sigma, min_weight=0.6):
    weights = ndimage.gaussian_filter(support.astype(float), sigma=sigma, mode="nearest")
    total = ndimage.gaussian_filter(np.where(support, values, 0), sigma=sigma, mode="nearest")
    filtered = np.divide(total, weights, out=np.zeros_like(weights), where=weights > 0)
    return filtered, (weights >= min_weight) & support


def weighted_center(values, weights):
    valid = weights > 0
    if not np.any(valid):
        return None
    return float(np.average(np.asarray(values)[valid], weights=weights[valid]))


def one_dim_peaks(values, min_value=0.0, separation=1, support=None):
    values = np.asarray(values)
    left = np.r_[float("-inf"), values[:-1]]
    right = np.r_[values[1:], float("-inf")]
    maximum = (values > left) & (values >= right) & (values >= min_value)
    if support is not None:
        maximum &= support
    candidates = sorted(np.flatnonzero(maximum), key=lambda i: (-values[i], i))
    kept = []
    forbidden = np.zeros(len(values), dtype=bool)
    for candidate in candidates:
        if not forbidden[candidate]:
            kept.append(int(candidate))
            forbidden[max(0, candidate - separation + 1):candidate + separation] = True
    return sorted(kept)


def robust_location(values):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if not finite.size:
        return None, None
    middle = float(np.median(finite))
    spread = float(np.median(np.abs(finite - middle)) * 1.4826)
    return middle, spread


def percentile_window(values, low=5, high=95):
    return tuple(float(value) for value in np.percentile(values, (low, high)))


def histogram(values, bins=32, lower=0.0, upper=1.0):
    frequencies, edges = np.histogram(values, bins=bins, range=(lower, upper))
    return [
        [round(float((left + right) / 2), 5), int(count)]
        for left, right, count in zip(edges, edges[1:], frequencies)
    ]


def crossing(x, y, level, first, last):
    for i in range(first, last):
        before = y[i]
        after = y[i + 1]
        if before <= level < after or after < level <= before:
            ratio = (level - before) / (after - before)
            return float(x[i] + ratio * (x[i + 1] - x[i]))
    return None


def holes_between(support, maximum):
    fill = np.zeros_like(support, dtype=bool)
    for hole in runs(~support):
        if 0 < hole.start and hole.stop < len(support) and hole.length <= maximum:
            fill[hole.selection] = True
    return fill


def safe_median(values, fallback=None):
    accepted = [value for value in values if value is not None and np.isfinite(value)]
    return float(np.median(accepted)) if accepted else fallback


def relative_contrast(p, q):
    p = np.asarray(p)
    q = np.asarray(q)
    contrast = np.maximum(np.abs(p), np.abs(q))
    return np.divide(p - q, contrast, out=np.zeros_like(contrast, dtype=float), where=contrast > 1e-8)
