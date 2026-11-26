from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .errors import EvidenceError
from .geometry import Point, evenly_spaced
from .results import Result, dot, line, scalar, trace
from .signal import robust_location


@dataclass(frozen=True)
class Edge:
    x: int
    y: float
    contrast: float
    samples: int

    def dump(self):
        return {
            "x": int(self.x),
            "y": scalar(self.y, 4),
            "contrast": scalar(self.contrast),
            "samples": self.samples,
        }


def _edge_at(picture, band, x, upper, floor, span):
    left = max(band.x, x - span)
    right = min(band.right, x + span + 1)
    values = picture.gray[band.y:band.bottom, left:right]
    valid = picture.valid[band.y:band.bottom, left:right]
    selected = valid.sum(axis=1)
    luma = np.divide(
        np.where(valid, values, 0).sum(axis=1),
        selected,
        out=np.zeros(band.height),
        where=selected > 0,
    )
    smoothed = ndimage.gaussian_filter1d(luma, .68, mode="nearest")
    slope = np.diff(smoothed) * (1 if upper else -1)
    support = selected == right - left
    admissible = support[1:] & support[:-1]
    slope[~admissible] = 0
    if len(slope) < 4:
        return None
    index = int(np.argmax(slope))
    if slope[index] < floor or not 0 < index < len(slope) - 1:
        return None
    sample_median = float(np.median(slope[max(0, index - 3):index + 4]))
    if slope[index] <= sample_median * 1.15:
        return None
    before, peak, after = slope[index - 1:index + 2]
    parabola = before + after - 2 * peak
    correction = 0 if parabola >= 0 else float(np.clip((before - after) / (2 * parabola), -.5, .5))
    return Edge(int(x), float(band.y + index + .5 + correction), float(peak), int(selected[index]))


def edge_samples(picture, scan, options, positions):
    upper = scan.region("upper_edge", keep_vertical=True, minimum=(8, 6))
    lower = scan.region("lower_edge", keep_vertical=True, minimum=(8, 6))
    floor = options.number("floor", .017, .003, .45)
    span = options.integer("span", 3, 0, 20)
    for x in positions:
        a = _edge_at(picture, upper, x, True, floor, span) if upper.x <= x < upper.right else None
        b = _edge_at(picture, lower, x, False, floor, span) if lower.x <= x < lower.right else None
        yield int(x), a, b


def _edge_width(upper, lower, nominal):
    if upper is None or lower is None:
        return None, None
    target = lower.y - upper.y
    if target <= 0:
        return None, None
    shrink = None if nominal is None else (nominal - target) / nominal * 100
    return target, shrink


def width_at(picture, scan, options, x):
    nominal = options.number("nominal_width", round(picture.height * .925, 2), 2, picture.height * 2)
    x, upper, lower = next(edge_samples(picture, scan, options, [x]))
    width, shrink = _edge_width(upper, lower, nominal)
    return {
        "x": x,
        "upper": upper.dump() if upper else None,
        "lower": lower.dump() if lower else None,
        "width": scalar(width),
        "shrink_percent": scalar(shrink),
        "nominal_width": nominal,
    }


def _edge_overlay(samples, predicate, tint):
    chunks = []
    points = []
    for _, upper, lower in samples:
        edge = predicate(upper, lower)
        if edge:
            points.append((edge.x, edge.y))
        elif points:
            chunks.append(line(points, "", tint))
            points = []
    if points:
        chunks.append(line(points, "", tint))
    return chunks


def analyze_width(picture, scan, options):
    x_band = scan.inspection.require_size(12)
    count = options.integer("sample_count", 96, 8, 400)
    positions = evenly_spaced(x_band.x, x_band.right, count)
    nominal = options.number("nominal_width", round(picture.height * .925, 2), 2, picture.height * 2)
    samples = list(edge_samples(picture, scan, options, positions))
    result = Result("width", "Film width & shrinkage", scan.inspection)
    widths = []
    shrinks = []
    proof = []
    for x, upper, lower in samples:
        width, shrink = _edge_width(upper, lower, nominal)
        if width is not None:
            widths.append(width)
            shrinks.append(shrink)
        row = {
            "x": x,
            "Upper y": scalar(upper.y, 3) if upper else None,
            "Lower y": scalar(lower.y, 3) if lower else None,
            "Width": scalar(width, 3),
            "Shrink %": scalar(shrink, 3),
            "Evidence": "both" if width is not None else "partial" if upper or lower else "absent",
        }
        result.rows.append(row)
        proof.append({
            "x": x,
            "upper": upper.dump() if upper else None,
            "lower": lower.dump() if lower else None,
            "width": scalar(width),
            "shrink_percent": scalar(shrink),
        })
    width_median, width_mad = robust_location(widths)
    shrink_median, _ = robust_location(shrinks)
    result.metric("Median width", scalar(width_median, 3), "px")
    result.metric("Width variation", scalar(width_mad, 3), "px")
    result.metric("Shrinkage", scalar(shrink_median, 3), "%", "amber")
    result.metric("Paired columns", len(widths))
    result.traces.append(trace("Measured width", [[item["x"], item["Width"]] for item in result.rows], "mint", "px"))
    result.traces.append(trace("Shrinkage", [[item["x"], item["Shrink %"]] for item in result.rows], "amber", "%"))
    result.overlays.extend(_edge_overlay(samples, lambda upper, lower: upper, "mint"))
    result.overlays.extend(_edge_overlay(samples, lambda upper, lower: lower, "amber"))
    if len(widths) != len(positions):
        result.note("Some columns have only one proven outer edge. Width is undefined there.", "warn")
    if not widths:
        result.note("Move the edge bands to the two material edges.", "warn")
    result.payload = {"nominal_width": nominal, "samples": proof}
    return result
