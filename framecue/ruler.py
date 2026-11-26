from dataclasses import dataclass
from math import atan2, cos, degrees, hypot, sin

import numpy as np

from .errors import EvidenceError
from .film_edge import edge_samples
from .geometry import Box, Point, evenly_spaced
from .perforation import find_perforations
from .results import Result, dot, line, scalar, trace
from .signal import robust_location


@dataclass(frozen=True)
class Scale:
    along: float
    across: float
    rotation: float
    along_samples: int
    across_samples: int
    origin: str

    def apply(self, a, b):
        dx = b.x - a.x
        dy = b.y - a.y
        angle = self.rotation
        length = (cos(angle) * dx + sin(angle) * dy) * self.along
        width = (-sin(angle) * dx + cos(angle) * dy) * self.across
        return length, width

    def dump(self):
        return {
            "along_mm_per_px": scalar(self.along, 8),
            "across_mm_per_px": scalar(self.across, 8),
            "rotation_deg": scalar(degrees(self.rotation), 6),
            "pitch_support": self.along_samples,
            "edge_support": self.across_samples,
            "source": self.origin,
        }


def _paths(picture, scan, options):
    pitch = options.number("nominal_pitch", max(4, round(picture.width / 32, 1)), 4, 1000)
    rail_config = options.choice("calibration_rail", "both", ("both", "upper", "lower"))
    found = []
    for name in ("upper", "lower"):
        if rail_config not in {name, "both"}:
            continue
        region = scan.region(f"{name}_rail", keep_vertical=True, minimum=(25, 4))
        holes, profile, threshold = find_perforations(picture, region, name, .49, 12)
        complete = [hole for hole in holes if not hole.truncated]
        for a, b in zip(complete, complete[1:]):
            dx, dy = b.x - a.x, b.y - a.y
            if not pitch * .8 <= dx <= pitch * 1.2 or abs(dy) > 5:
                continue
            found.append((dx, dy))
    if len(found) < 2:
        raise EvidenceError("At least two consecutive hole intervals are needed to set the along-strip scale.")
    median, spread = robust_location([hypot(dx, dy) for dx, dy in found])
    use = [(dx, dy) for dx, dy in found if abs(hypot(dx, dy) - median) <= max(1.7, 2.5 * spread)]
    angle = float(np.median([atan2(dy, dx) for dx, dy in use]))
    raw_pitch = float(np.median([hypot(dx, dy) for dx, dy in use]))
    return raw_pitch, angle, len(use)


def _across_edges(picture, scan, options, rotation):
    span = scan.inspection
    samples = evenly_spaced(span.x, span.right, 70)
    measurements = []
    for x, upper, lower in edge_samples(picture, scan, options, samples):
        if upper is not None and lower is not None:
            separation = (lower.y - upper.y) * cos(rotation)
            if separation > picture.height * .25:
                measurements.append(separation)
    midpoint, drift = robust_location(measurements)
    if len(measurements) < 4:
        raise EvidenceError("Both material edges must be available in four or more original columns.")
    allowed = [value for value in measurements if abs(value - midpoint) <= max(1.5, 2.8 * drift)]
    return float(np.median(allowed)), len(allowed)


def _metric_scale(picture, scan, options):
    how = options.choice("scale_source", "manual", ("manual", "rails", "both"))
    if how == "manual":
        along = options.number("along_mm", .11, .00001, 10)
        across = options.number("across_mm", .11, .00001, 10)
        rotation = np.deg2rad(options.number("angle", 0, -70, 70))
        return Scale(along, across, float(rotation), 0, 0, "manual")
    physical = options.number("pitch_mm", 4.4, .01, 250)
    measured_pitch, rotation, support = _paths(picture, scan, options)
    along = physical / measured_pitch
    if how == "rails":
        return Scale(along, along, rotation, support, 0, "hole pitch")
    width = options.number("width_mm", 42.8, 2, 500)
    measured_width, edge_support = _across_edges(picture, scan, options, rotation)
    return Scale(along, width / measured_width, rotation, support, edge_support, "pitch and outer edges")


def _resolve_line(picture, area, options):
    y = area.y + area.height * .40
    return options.two_points(
        picture,
        {"x": area.x + area.width * .14, "y": y},
        {"x": area.x + area.width * .85, "y": y},
        minimum=4,
    )


def _ruler_points(picture, start, end, units, step):
    dx, dy = units.apply(start, end)
    length = hypot(dx, dy)
    if length <= 1e-5:
        return []
    increment = max(step, length / 145)
    distances = np.r_[np.arange(0, length, increment), length]
    portion = distances / length
    x = start.x + (end.x - start.x) * portion
    y = start.y + (end.y - start.y) * portion
    density, allowed = picture.sample_linear(x, y)
    return [{
        "distance": scalar(d, 4),
        "x": scalar(px, 4),
        "y": scalar(py, 4),
        "luma": scalar(value, 5) if valid else None,
    } for d, px, py, value, valid in zip(distances, x, y, density, allowed)]


def analyze_ruler(picture, scan, options):
    viewport = scan.inspection.require_size(16, 8)
    ruler = _metric_scale(picture, scan, options)
    a, b = _resolve_line(picture, viewport, options)
    x, y = ruler.apply(a, b)
    length = hypot(x, y)
    step = options.number("tick_mm", 2, .01, 100)
    readings = _ruler_points(picture, a, b, ruler, step)
    result = Result("ruler", "Calibrated film ruler", scan.inspection)
    result.metric("Line length", scalar(length, 3), "mm", "mint")
    result.metric("Along film", scalar(x, 3), "mm")
    result.metric("Across film", scalar(y, 3), "mm")
    result.metric("Pixels on line", scalar(a.distance(b), 3), "px")
    result.metric("Calibration", ruler.origin)
    result.overlays.append(line([(a.x, a.y), (b.x, b.y)], "ruler", "mint"))
    result.overlays.extend([dot(a.x, a.y, "A"), dot(b.x, b.y, "B", "amber")])
    result.traces.append(trace("Luma across measured distance", [[item["distance"], item["luma"]] for item in readings], "mint", "luma"))
    for index, item in enumerate(readings):
        if index % max(1, len(readings) // 50) == 0:
            result.overlays.append(dot(item["x"], item["y"], "", "ghost"))
        result.rows.append({"Distance": item["distance"], "x": item["x"], "y": item["y"], "Luma": item["luma"]})
    result.payload = {
        "scale": ruler.dump(),
        "start": a.dump(),
        "end": b.dump(),
        "distance_mm": scalar(length, 6),
        "along_mm": scalar(x, 6),
        "across_mm": scalar(y, 6),
        "unit_points": readings,
    }
    if any(item["luma"] is None for item in readings):
        result.note("The ruler measures geometry across the original. Transparent ticks have no luma reading.")
    return result
