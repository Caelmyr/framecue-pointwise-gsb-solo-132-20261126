from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy import ndimage

from .errors import EvidenceError, FrameCueError
from .geometry import Box, Point, evenly_spaced
from .raster import encode_png
from .results import Result, dot, line, rectangle, scalar, trace
from .signal import Profile, average_axis, histogram, robust_location


@dataclass(frozen=True)
class Pair:
    target: Box
    reference: Box
    x: float
    y: float
    scale: float
    reference_size: tuple

    def coordinates(self, x, y):
        return x * self.scale + self.x, y * self.scale + self.y

    def dump(self):
        return {
            "target": self.target.dump(),
            "reference_window": self.reference.dump(),
            "delta_x": self.x,
            "delta_y": self.y,
            "scale": self.scale,
            "reference_width": self.reference_size[0],
            "reference_height": self.reference_size[1],
        }


@dataclass(frozen=True)
class Comparison:
    pair: Pair
    target: np.ndarray
    reference: np.ndarray
    valid: np.ndarray
    reference_x: np.ndarray
    reference_y: np.ndarray
    residual: np.ndarray
    visual_residual: np.ndarray
    shift: float


def _boundaries(box, x, y, scale, size):
    left = min(x + scale * box.x, x + scale * box.right)
    right = max(x + scale * box.x, x + scale * box.right)
    top = min(y + scale * box.y, y + scale * box.bottom)
    bottom = max(y + scale * box.y, y + scale * box.bottom)
    full = Box.full(*size)
    return Box.between(left, top, right, bottom).intersect(full)


def _find_pair(target, reference, scan, options):
    region = scan.inspection.require_size(12, 12)
    x = options.number("shift_x", 0, -target.width * 2, reference.width * 2)
    y = options.number("shift_y", 0, -target.height * 2, reference.height * 2)
    scale = options.number("scale", 1, .50, 2.0)
    window = _boundaries(region, x, y, scale, (reference.width, reference.height))
    return Pair(region, window, x, y, scale, (reference.width, reference.height))


def compare_inputs(target, reference, scan, options):
    pair = _find_pair(target, reference, scan, options)
    region = pair.target
    if region.area > 1_800_000:
        raise EvidenceError("Use an inspection box of at most 1.8 million pixels for two-original comparison.")
    source = target.crop(region)
    yy, xx = np.mgrid[region.y:region.bottom, region.x:region.right]
    query_x, query_y = pair.coordinates(xx, yy)
    other, support = reference.sample_linear(query_x, query_y)
    visible = source.valid & support
    count = int(np.sum(visible))
    if count < 40:
        raise EvidenceError("The two originals do not have enough opaque pixels in the mapped box.")
    residual = np.where(visible, source.gray - other, 0)
    centered = options.choice("balance", "none", ("none", "median"))
    offset = float(np.median(residual[visible])) if centered == "median" else 0.0
    visual = np.where(visible, residual - offset, 0)
    return Comparison(pair, source.gray, other, visible, query_x, query_y, residual, visual, offset)


def _stats(values, allow, ignore):
    samples = values[allow]
    if len(samples) < ignore:
        return None
    magnitude = np.abs(samples)
    median, mad = robust_location(samples)
    return {
        "mean": scalar(np.mean(samples), 7),
        "median": scalar(median, 7),
        "mad": scalar(mad, 7),
        "rmse": scalar(np.sqrt(np.mean(samples ** 2)), 7),
        "p90": scalar(np.percentile(magnitude, 90), 7),
        "support": int(np.sum(allow)),
    }


def _step_metrics(comparison, region, floor):
    array = comparison.visual_residual[region.slices]
    support = comparison.valid[region.slices]
    stats = _stats(array, support, 12)
    percentage = None
    if stats:
        percentage = float(np.mean(np.abs(array[support]) >= floor))
    mapped = region.translated(comparison.pair.target.x, comparison.pair.target.y)
    return {"box": mapped.dump(), "stats": stats, "difference_fraction": scalar(percentage, 6)}


def _zones(comparison, columns, floor):
    start = comparison.pair.target
    boundaries = np.rint(np.linspace(0, start.width, columns + 1)).astype(int)
    for i, (a, b) in enumerate(zip(boundaries, boundaries[1:]), start=1):
        if b - a < 1:
            continue
        region = Box(int(a), 0, int(b - a), start.height)
        yield i, _step_metrics(comparison, region, floor)


def _profile_compare(comparison):
    x0 = comparison.pair.target.x
    relative, support = average_axis(comparison.visual_residual, comparison.valid, fraction=.65)
    a, support_a = average_axis(comparison.target, comparison.valid, fraction=.65)
    b, support_b = average_axis(comparison.reference, comparison.valid, fraction=.65)
    return [
        trace("Difference after balance", Profile(x0, relative, support).points(), "amber", "luma"),
        trace("Source along common domain", Profile(x0, a, support_a).points(), "mint", "luma"),
        trace("Reference along common domain", Profile(x0, b, support_b).points(), "violet", "luma"),
    ]


def analyze_comparison(picture, reference, scan, options, reference_key):
    mapped = compare_inputs(picture, reference, scan, options)
    result = Result("compare", "Aligned original comparison", scan.inspection)
    floor = options.number("comparison_floor", .06, .005, .5)
    columns = options.integer("segments", 10, 2, 60)
    all_stats = _stats(mapped.visual_residual, mapped.valid, 40)
    raw_stats = _stats(mapped.residual, mapped.valid, 40)
    result.metric("Matched pixels", all_stats["support"])
    result.metric("Common area", scalar(np.mean(mapped.valid) * 100, 1), "%", "mint")
    result.metric("Luma offset removed", scalar(mapped.shift, 4), "luma")
    result.metric("RMSE", all_stats["rmse"], "luma", "amber")
    result.metric("Typical change", all_stats["p90"], "luma")
    result.traces.extend(_profile_compare(mapped))
    samples = mapped.visual_residual[mapped.valid]
    result.traces.append(trace("Signed difference histogram", histogram(samples, bins=42, lower=-1, upper=1), "amber", "samples"))
    detail = []
    for i, item in _zones(mapped, columns, floor):
        reading = item["stats"] or {}
        box = Box(**item["box"])
        threshold = item["difference_fraction"]
        if threshold is not None and threshold >= .25:
            result.overlays.append(rectangle(box, f"C{i:02d}", "amber"))
        else:
            result.overlays.append(rectangle(box, f"C{i:02d}", "ghost"))
        result.rows.append({
            "Zone": i,
            "Start x": box.x,
            "End x": box.right - 1,
            "Mean change": reading.get("mean"),
            "RMS change": reading.get("rmse"),
            "Different %": scalar(threshold * 100, 1) if threshold is not None else None,
            "Support": reading.get("support"),
        })
        detail.append(item)
    if np.mean(mapped.valid) < .8:
        result.note("Only shared, opaque original pixels contribute to the comparison.", "warn")
    result.payload = {
        "reference": reference_key,
        "mapping": mapped.pair.dump(),
        "common_statistics": all_stats,
        "raw_statistics": raw_stats,
        "segments": detail,
        "balance": scalar(mapped.shift),
    }
    return result


def comparison_point(picture, reference, scan, options, point):
    mapped = _find_pair(picture, reference, scan, options)
    if not mapped.target.contains(point.x, point.y):
        return {"source": point.dump(), "comparison": None, "reason": "outside inspection box"}
    x, y = mapped.coordinates(point.x, point.y)
    source, a = picture.sample_linear(np.array([point.x]), np.array([point.y]))
    value, b = reference.sample_linear(np.array([x]), np.array([y]))
    peer = Point(x, y)
    return {
        "source": point.dump(),
        "comparison": peer.dump() if b[0] else None,
        "source_luma": scalar(source[0], 6) if a[0] else None,
        "comparison_luma": scalar(value[0], 6) if b[0] else None,
        "raw_difference": scalar(source[0] - value[0], 6) if a[0] and b[0] else None,
    }


def _mapped_image(comparison, options):
    selected = options.choice("preview", "difference", ("difference", "split"))
    floor = options.number("comparison_floor", .06, .005, .5)
    structure = comparison.target[:, :, None]
    canvas = np.repeat(np.clip(structure * .42, 0, 1) + .04, 3, axis=2)
    valid = comparison.valid
    if selected == "split":
        center = options.number("wipe", .5, 0, 1)
        original = np.arange(comparison.pair.target.width) < round(center * comparison.pair.target.width)
        chosen = np.where(original, comparison.target, comparison.reference)
        canvas = np.repeat(chosen[:, :, None], 3, axis=2)
    else:
        magnitude = np.clip(np.abs(comparison.visual_residual) / max(.07, floor * 3), 0, 1)
        positive = comparison.visual_residual > 0
        palette_a = np.array([.98, .54, .19])
        palette_b = np.array([.24, .57, .95])
        spectra = np.where(positive[..., None], palette_a, palette_b)
        canvas = canvas * (1 - magnitude[..., None] * .90) + spectra * magnitude[..., None] * .85
    opacity = np.where(valid, 255, 0).astype(np.uint8)
    rgb = np.rint(np.clip(canvas, 0, 1) * 255).astype(np.uint8)
    return np.dstack((rgb, opacity))


def comparison_png(picture, reference, scan, options):
    mapped = compare_inputs(picture, reference, scan, options)
    return encode_png(Image.fromarray(_mapped_image(mapped, options)))
