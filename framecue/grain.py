from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .errors import EvidenceError
from .geometry import Box, evenly_spaced
from .results import Result, rectangle, scalar, trace
from .signal import histogram, masked_blur, percentile_window, robust_location


@dataclass(frozen=True)
class TextureCell:
    box: Box
    coverage: float
    median: float | None
    drift: float | None
    spread: float | None
    x_noise: float | None
    y_noise: float | None

    def dump(self):
        return {
            "box": self.box.dump(),
            "coverage": scalar(self.coverage, 4),
            "median": scalar(self.median, 6),
            "drift": scalar(self.drift, 5),
            "grain_rms": scalar(self.spread, 6),
            "horizontal_residue": scalar(self.x_noise, 6),
            "vertical_residue": scalar(self.y_noise, 6),
        }


def _coarse_drift(gray, valid):
    smooth, support = masked_blur(gray, valid, 3.0)
    if not np.any(support):
        return None
    lo, hi = percentile_window(smooth[support], 15, 85)
    return hi - lo


def _grain_support(picture, region, radius):
    cropped = picture.crop(region)
    blur, valid = masked_blur(cropped.gray, cropped.valid, radius)
    residual = np.where(valid, cropped.gray - blur, 0)
    return cropped.gray, residual, valid


def _rms_differential(residual, support, axis):
    if axis == 0:
        residual, support = residual.T, support.T
    valid = support[:, 1:] & support[:, :-1]
    samples = (residual[:, 1:] - residual[:, :-1])[valid]
    if len(samples) < 8:
        return None
    return float(np.sqrt(np.mean(samples ** 2) / 2))


def _tile_texture(luma, residual, support, cell, maximum_drift):
    coverage = np.mean(support)
    values = luma[support]
    if coverage < .8 or len(values) < 40:
        return TextureCell(cell, coverage, None, None, None, None, None)
    median = float(np.median(values))
    drift = _coarse_drift(luma, support)
    if drift is None or drift > maximum_drift:
        return TextureCell(cell, coverage, median, drift, None, None, None)
    centered = residual[support]
    cut = np.percentile(np.abs(centered), 96)
    clipped = np.clip(centered, -cut, cut)
    spread = np.sqrt(np.mean((clipped - np.median(clipped)) ** 2))
    return TextureCell(
        cell,
        coverage,
        median,
        drift,
        float(spread),
        _rms_differential(residual, support, 1),
        _rms_differential(residual, support, 0),
    )


def inspect_grain(picture, scan, options):
    region = scan.inspection.require_size(16, 16)
    tile_width = options.integer("tile", 40, 12, 160)
    radius = options.number("blur", 1.8, .6, 12)
    drift = options.number("max_drift", .085, .005, .6)
    luma, residual, support = _grain_support(picture, region, radius)
    cells = []
    for y in range(0, region.height, tile_width):
        for x in range(0, region.width, tile_width):
            box = Box(x, y, min(tile_width, region.width - x), min(tile_width, region.height - y))
            if min(box.width, box.height) < tile_width * .5:
                continue
            cells.append(_tile_texture(
                luma[box.slices],
                residual[box.slices],
                support[box.slices],
                box.translated(region.x, region.y),
                drift,
            ))
    return cells, residual, support


def analyze_grain(picture, scan, options):
    cells, residual, support = inspect_grain(picture, scan, options)
    result = Result("grain", "Print grain uniformity", scan.inspection)
    supported = [cell for cell in cells if cell.spread is not None]
    median, spread = robust_location([cell.spread for cell in supported])
    result.metric("Grain estimate", scalar(median, 5), "rms", "mint")
    result.metric("Dispersion", scalar(spread, 5), "rms")
    result.metric("Uniform cells", len(supported))
    result.metric("Checked cells", len(cells))
    if supported:
        labels = {id(cell): i for i, cell in enumerate(cells)}
        ranked = sorted(supported, key=lambda cell: cell.spread, reverse=True)
        for cell in ranked[:90]:
            i = labels[id(cell)] + 1
            color = "amber" if cell.spread > median + 2.0 * spread else "mint"
            result.overlays.append(rectangle(cell.box, "", color))
        result.traces.append(trace("Cell grain", [[i + 1, scalar(cell.spread, 5)] for i, cell in enumerate(cells)], "mint", "rms"))
    if np.any(support):
        response = residual[support]
        limit = max(.025, float(np.percentile(np.abs(response), 97)))
        result.traces.append(trace("High-pass histogram", histogram(response, bins=40, lower=-limit, upper=limit), "violet", "pixels"))
    sample_indices = evenly_spaced(0, len(cells), 290)
    for i in sample_indices:
        cell = cells[i]
        result.rows.append({
            "Cell": int(i + 1),
            "x": cell.box.x,
            "y": cell.box.y,
            "Grain RMS": scalar(cell.spread, 5),
            "Tone range": scalar(cell.drift, 4),
            "X residue": scalar(cell.x_noise, 5),
            "Y residue": scalar(cell.y_noise, 5),
        })
    result.payload = {"cells": [cells[i].dump() for i in sample_indices], "total": len(cells)}
    if not supported:
        result.note("No cell is uniform enough to estimate print grain. Try a flat film area or adjust tone drift.", "warn")
    return result
