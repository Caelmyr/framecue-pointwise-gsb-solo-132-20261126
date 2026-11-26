from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy import ndimage

from .errors import EvidenceError
from .geometry import Box
from .raster import encode_png
from .results import Result, dot, line, rectangle, scalar, trace
from .signal import histogram, masked_blur, robust_location


@dataclass(frozen=True)
class Defect:
    bounds: Box
    position: tuple
    area: int
    peak: float
    direction: float | None
    aspect: float
    polarity: str

    @property
    def shape(self):
        return "scratch" if self.area > 9 and self.aspect >= 3.5 else "spot" if self.area < 100 else "patch"

    def dump(self):
        return {
            "bounds": self.bounds.dump(),
            "x": scalar(self.position[0], 4),
            "y": scalar(self.position[1], 4),
            "area": self.area,
            "peak": scalar(self.peak, 6),
            "direction": scalar(self.direction, 3),
            "aspect": scalar(self.aspect, 3),
            "polarity": self.polarity,
            "shape": self.shape,
        }


def _blemish_maps(picture, region, options):
    window = picture.crop(region)
    sigma = options.number("background_radius", 3.5, 1, 18)
    threshold = options.number("floor", .067, .01, .5)
    filter_shape = options.choice("polarity", "both", ("bright", "dark", "both"))
    background, support = masked_blur(window.gray, window.valid, sigma)
    residual = np.where(support, window.gray - background, 0)
    behavior = np.abs(residual) if filter_shape == "both" else residual if filter_shape == "bright" else -residual
    binary = (behavior >= threshold) & support
    return residual, binary, support


def _defect_axes(xs, ys, weights):
    if len(xs) < 3:
        return 1.0, None
    variance = np.cov(np.stack([xs, ys]), aweights=weights)
    eigen_values, eigen_vectors = np.linalg.eigh(variance)
    v = eigen_vectors[:, -1]
    direction = (np.degrees(np.arctan2(v[1], v[0])) + 180) % 180
    aspect = np.sqrt((eigen_values[-1] + .35) / (eigen_values[0] + .35))
    return float(aspect), float(direction)


def _defect_objects(residual, mask, region, options):
    min_area = options.integer("min_area", 4, 1, 5000)
    max_area = options.integer("max_area", max(min_area, 800), min_area, 20000)
    connected, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.uint8))
    if count > 70000:
        raise EvidenceError("Too many local high-pass fragments. Raise the floor or inspect a smaller area.")
    found = []
    for i, section in enumerate(ndimage.find_objects(connected), start=1):
        y, x = section
        selected = connected[section] == i
        area = int(selected.sum())
        if not min_area <= area <= max_area:
            continue
        values = residual[section][selected]
        cy, cx = np.nonzero(selected)
        scores = np.abs(values)
        best = float(values[np.argmax(scores)])
        width, height = x.stop - x.start, y.stop - y.start
        bounds = Box(region.x + x.start, region.y + y.start, width, height)
        weights = scores + .001
        coordinates = np.average(cx, weights=weights), np.average(cy, weights=weights)
        aspect, direction = _defect_axes(cx, cy, weights)
        found.append(Defect(
            bounds,
            (bounds.x + coordinates[0], bounds.y + coordinates[1]),
            area,
            best,
            direction,
            aspect,
            "bright" if best >= 0 else "dark",
        ))
    ranked = sorted(found, key=lambda item: -abs(item.peak))
    return ranked


def analyze_blemishes(picture, scan, options):
    region = scan.inspection.require_size(12, 12)
    residual, mask, support = _blemish_maps(picture, region, options)
    objects = _defect_objects(residual, mask, region, options)
    result = Result("blemishes", "Blemish map", region)
    result.metric("Localized marks", len(objects), tone="mint")
    result.metric("Scratch-like", sum(item.shape == "scratch" for item in objects), tone="amber")
    result.metric("Peak residual", scalar(np.max(np.abs(residual)), 5), "luma")
    result.metric("Supported", scalar(np.mean(support) * 100, 2), "%")
    values = np.abs(residual[support])
    if len(values):
        result.traces.append(trace("Local departure distribution", histogram(values, bins=36, upper=max(.15, float(np.max(values)))), "mint", "pixels"))
    shown_limit = options.integer("limit", 65, 5, 130)
    kept = objects[:shown_limit]
    for index, item in enumerate(kept, start=1):
        color = "amber" if item.polarity == "bright" else "violet"
        result.overlays.append(rectangle(item.bounds.pad(2).intersect(picture.bounds), f"M{index:02d}", color))
        x, y = item.position
        if item.shape == "scratch":
            rad = np.radians(item.direction)
            half = .46 * max(item.bounds.width, item.bounds.height)
            dx, dy = np.cos(rad) * half, np.sin(rad) * half
            result.overlays.append(line([(x - dx, y - dy), (x + dx, y + dy)], "", color))
        result.rows.append({
            "Mark": index,
            "Class": item.shape,
            "x": scalar(x, 2),
            "y": scalar(y, 2),
            "Area": item.area,
            "Peak": scalar(item.peak, 4),
            "Direction": scalar(item.direction, 1),
        })
    if len(objects) > shown_limit:
        result.note(f"Showing {shown_limit} strongest localized marks. Narrow the box to inspect fine candidates.")
    if not kept:
        result.note("The selected mark floor found no localized departure in this box.")
    result.payload = {"marks": [item.dump() for item in kept], "total_found": len(objects)}
    return result


def mask_bytes(picture, scan, options):
    region = scan.inspection.require_size(12, 12)
    residual, mask, support = _blemish_maps(picture, region, options)
    objects = _defect_objects(residual, mask, region, options)
    proof = np.zeros_like(mask)
    for item in objects:
        box = item.bounds.translated(-region.x, -region.y)
        proof[box.slices] |= mask[box.slices]
    return encode_png(Image.fromarray(proof.astype(np.uint8) * 255))
