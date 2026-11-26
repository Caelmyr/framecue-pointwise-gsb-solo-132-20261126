from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy import ndimage

from .errors import EvidenceError
from .frames import locate_gates
from .geometry import Box
from .results import Result, dot, line, rectangle, scalar, trace
from .signal import robust_location


@dataclass(frozen=True)
class Thumbnail:
    gate: object
    box: Box
    luma: np.ndarray
    valid: np.ndarray
    location: float | None
    variance: float | None


@dataclass(frozen=True)
class GateDifference:
    first: int
    second: int
    observed: float
    offset: tuple
    structural: float | None
    brightness: float | None
    histogram: float | None
    label: str

    def dump(self):
        return {
            "first": self.first,
            "second": self.second,
            "coverage": scalar(self.observed, 4),
            "offset": list(self.offset),
            "structure_difference": scalar(self.structural, 5),
            "luma_change": scalar(self.brightness, 5),
            "distribution_difference": scalar(self.histogram, 5),
            "class": self.label,
        }


def _reduced_area(gate, trim):
    region = gate.region
    horizontal = max(1, int(round(region.width * trim)))
    vertical = max(1, int(round(region.height * trim)))
    inset = region.inset(horizontal, vertical)
    return inset.require_size(12, 12, "Gate interior")


def _resize(field, size, method):
    return np.asarray(Image.fromarray(field).resize(size, method), dtype=np.float32)


def _reduce(picture, gate, trim):
    area = _reduced_area(gate, trim)
    raster = picture.crop(area)
    target = (86, 62)
    coverage = _resize(raster.valid.astype(np.float32), target, Image.Resampling.BOX)
    support = coverage >= .95
    masked = _resize(np.where(raster.valid, raster.gray, 0), target, Image.Resampling.BOX)
    pixels = np.divide(masked, coverage, out=np.zeros_like(masked), where=coverage > 0)
    levels = pixels[support]
    if levels.size < 40:
        return Thumbnail(gate, area, pixels, support, None, None)
    median, spread = robust_location(levels)
    return Thumbnail(gate, area, pixels, support, median, spread)


def _alignment_slices(length, delta):
    return (
        slice(max(0, -delta), min(length - delta, length)),
        slice(max(0, delta), min(length + delta, length)),
    )


def _alignment_score(first, second, dx, dy):
    first_x, second_x = _alignment_slices(first.luma.shape[1], dx)
    first_y, second_y = _alignment_slices(first.luma.shape[0], dy)
    shared = first.valid[first_y, first_x] & second.valid[second_y, second_x]
    support = np.mean(shared)
    if support < .52:
        return None
    a = first.luma[first_y, first_x][shared]
    b = second.luma[second_y, second_x][shared]
    a_centered = a - np.mean(a)
    b_centered = b - np.mean(b)
    norm = np.sqrt(float(np.dot(a_centered, a_centered)) * float(np.dot(b_centered, b_centered)))
    if norm < 1e-4:
        return None
    raw = np.clip(np.dot(a_centered, b_centered) / norm, -1, 1)
    return float(raw), float(support), a, b


def _distribution_difference(a, b):
    counts_a, _ = np.histogram(a, bins=24, range=(0, 1), density=False)
    counts_b, _ = np.histogram(b, bins=24, range=(0, 1), density=False)
    cdf_a = np.cumsum(counts_a / len(a))
    cdf_b = np.cumsum(counts_b / len(b))
    return float(np.mean(np.abs(cdf_a - cdf_b)))


def _compare(first, second, align, repeat, cut):
    raw_coverage = float(np.mean(first.valid & second.valid))
    if first.location is None or second.location is None or raw_coverage < .45:
        return GateDifference(first.gate.number, second.gate.number, raw_coverage, (0, 0), None, None, None, "insufficient coverage")
    best = None
    for dx in range(-align, align + 1):
        for dy in range(-align, align + 1):
            measured = _alignment_score(first, second, dx, dy)
            if measured is None:
                continue
            score, coverage, a, b = measured
            cost = 1 - score + .003 * np.hypot(dx, dy)
            key = (cost, -coverage, abs(dx) + abs(dy), dx, dy)
            if best is None or key < best[0]:
                best = key, measured
    if best is None:
        return GateDifference(first.gate.number, second.gate.number, raw_coverage, (0, 0), None, None, None, "no shared texture")
    (_, _, _, dx, dy), (correlation, coverage, a, b) = best
    structural = 1 - correlation
    brightness = np.median(b) - np.median(a)
    tonal = _distribution_difference(a, b)
    if structural <= repeat and abs(brightness) < .05 and tonal < .05:
        label = "possible repeat"
    elif structural >= cut:
        label = "picture break"
    elif abs(brightness) > .11:
        label = "level change"
    else:
        label = "continuous"
    return GateDifference(first.gate.number, second.gate.number, coverage, (dx, dy), structural, float(brightness), tonal, label)


def analyze_cadence(picture, scan, options):
    _, gates, _, _, _ = locate_gates(picture, scan, options)
    if len(gates) < 2:
        raise EvidenceError("Cadence requires two or more neighboring image gates.")
    if len(gates) > 50:
        raise EvidenceError("Limit cadence to 50 picture gates per inspection.")
    inset = options.number("content_inset", .10, .03, .30)
    align = options.integer("alignment", 2, 0, 4)
    repeat = options.number("repeat_floor", .036, .004, .22)
    cut = options.number("change_floor", .41, repeat + .02, 1.5)
    reduced = [_reduce(picture, gate, inset) for gate in gates]
    outcomes = []
    for first, second in zip(reduced, reduced[1:]):
        if first.gate.right.x != second.gate.left.x:
            continue
        outcomes.append(_compare(first, second, align, repeat, cut))
    result = Result("cadence", "Picture cadence", scan.inspection)
    result.metric("Adjacent pairs", len(outcomes))
    result.metric("Picture breaks", sum(outcome.label == "picture break" for outcome in outcomes), tone="amber")
    result.metric("Possible repeats", sum(outcome.label == "possible repeat" for outcome in outcomes), tone="mint")
    median, _ = robust_location([outcome.structural for outcome in outcomes if outcome.structural is not None])
    result.metric("Typical difference", scalar(median, 4))
    result.traces.append(trace("Structure difference", [[r.second, scalar(r.structural, 5)] for r in outcomes], "mint", "1–r"))
    result.traces.append(trace("Luma step", [[r.second, scalar(r.brightness, 5)] for r in outcomes], "amber", "luma"))
    for item in reduced:
        result.overlays.append(rectangle(item.box, f"G{item.gate.number:02d}", "ghost"))
    by_number = {item.gate.number: item for item in reduced}
    for row in outcomes:
        result.rows.append({
            "Before": row.first,
            "After": row.second,
            "Difference": scalar(row.structural, 4),
            "Luma step": scalar(row.brightness, 4),
            "Coverage": scalar(row.observed, 3),
            "Class": row.label,
        })
        if row.label in {"possible repeat", "picture break"}:
            second = by_number[row.second].gate
            color = "mint" if row.label == "possible repeat" else "amber"
            end = second.region.bottom
            result.overlays.append(line([(second.left.x, second.region.y), (second.left.x, end)], row.label, color))
    if len(outcomes) < len(gates) - 1:
        result.note("Only gates that share a measured divider are compared.")
    result.payload = {
        "gates": [{
            "number": item.gate.number,
            "box": item.box.dump(),
            "median": scalar(item.location, 4),
            "contrast": scalar(item.variance, 4),
        } for item in reduced],
        "pairs": [item.dump() for item in outcomes],
        "comparison_scale": [86, 62],
    }
    return result
