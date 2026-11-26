from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .errors import EvidenceError
from .frames import locate_gates
from .geometry import Box, Point, evenly_spaced
from .raster import window_values
from .results import Result, dot, line, rectangle, scalar, trace
from .signal import Profile, histogram, median_axis, percentile_window


@dataclass(frozen=True)
class Exposure:
    pixels: int
    coverage: float
    middle: float | None
    low: float | None
    high: float | None
    bright: float | None
    dark: float | None
    density: float | None

    def dump(self):
        return {
            "valid_pixels": self.pixels,
            "coverage": scalar(self.coverage, 5),
            "median_luma": scalar(self.middle, 6),
            "low_luma": scalar(self.low, 6),
            "high_luma": scalar(self.high, 6),
            "bright_fraction": scalar(self.bright, 5),
            "dark_fraction": scalar(self.dark, 5),
            "relative_density": scalar(self.density, 6),
        }


def density_level(measured, reference, floor=1 / 255):
    if not np.isfinite(reference) or reference <= floor:
        return None
    return float(-np.log10(max(floor, measured) / reference))


def exposure_statistics(picture, box, reference, toe, shoulder, coverage=.60):
    values = picture.values(box)
    if len(values) < 12 or len(values) < box.area * coverage:
        return Exposure(len(values), len(values) / box.area, None, None, None, None, None, None)
    low, middle, high = (float(value) for value in np.percentile(values, [5, 50, 95]))
    return Exposure(
        len(values),
        len(values) / box.area,
        middle,
        low,
        high,
        float(np.mean(values >= shoulder)),
        float(np.mean(values <= toe)),
        density_level(middle, reference),
    )


def _reference(picture, scan, options):
    reference = options.raw.get("reference")
    if reference is None:
        return options.number("reference_luma", .82, .01, 1), None
    box = Box.parse(reference, picture.width, picture.height, "Exposure reference")
    values = window_values(picture, box, min_count=16, label="Exposure reference")
    level = float(np.median(values))
    if level <= 1 / 255:
        raise EvidenceError("The selected reference has no measurable transmitted light.")
    return level, box


def _color_fractions(picture, box, dark, light):
    image = picture.crop(box)
    pixels = image.rgba[:, :, :3][image.valid] / 255
    if not pixels.size:
        return []
    return [{
        "channel": key,
        "median": scalar(np.median(pixels[:, i]), 5),
        "bright_pixels": int(np.count_nonzero(pixels[:, i] >= light)),
        "dark_pixels": int(np.count_nonzero(pixels[:, i] <= dark)),
    } for i, key in enumerate(("red", "green", "blue"))]


def _tone_overview(picture, region, reference, dark, light, result, coverage=.6):
    metrics = exposure_statistics(picture, region, reference, dark, light, coverage)
    values = picture.values(region)
    result.metric("Median luma", scalar(metrics.middle, 4))
    result.metric("Relative density", scalar(metrics.density, 4), "D", "mint")
    result.metric("Bright area", scalar(metrics.bright * 100, 3) if metrics.bright is not None else None, "%", "amber")
    result.metric("Dark area", scalar(metrics.dark * 100, 3) if metrics.dark is not None else None, "%")
    result.metric("Pixel coverage", scalar(metrics.coverage * 100, 1), "%")
    if len(values):
        result.traces.append(trace("Luma distribution", histogram(values, bins=40), "mint", "samples", "integer"))
    result.payload = {
        "selected": metrics.dump(),
        "colors": _color_fractions(picture, region, dark, light),
        "reference_luma": scalar(reference),
        "toe": dark,
        "shoulder": light,
    }
    if metrics.density is None:
        result.note("This area has too little opaque original coverage for a density reading.", "warn")
    return metrics


def _gate_rows(picture, scan, options, ref, dark, light, result):
    _, gates, _, _, _ = locate_gates(picture, scan, options)
    by_gate = []
    for gate in gates:
        box = gate.region.inset(max(1, gate.region.width // 12), max(1, gate.region.height // 14))
        stats = exposure_statistics(picture, box, ref, dark, light)
        by_gate.append({"gate": gate.number, "box": box.dump(), **stats.dump()})
        result.rows.append({
            "Gate": gate.number,
            "Original x": box.x,
            "D": scalar(stats.density, 4),
            "P05 luma": scalar(stats.low, 4),
            "P95 luma": scalar(stats.high, 4),
            "Bright %": scalar(stats.bright * 100, 2) if stats.bright is not None else None,
        })
        result.overlays.append(rectangle(box, f"D{gate.number:02d}", "mint"))
    result.payload["gates"] = by_gate
    if by_gate:
        result.traces.append(trace("Per-gate density", [[item["gate"], item["relative_density"]] for item in by_gate], "amber", "D"))
    else:
        result.note("Gate-level density is unavailable with the current divider settings.", "warn")


def analyze_exposure(picture, scan, options):
    region = scan.inspection.require_size(8, 8)
    result = Result("exposure", "Relative exposure & density", region)
    reference, reference_box = _reference(picture, scan, options)
    dark = options.number("toe", .055, 0, .90)
    light = options.number("shoulder", .78, dark + .01, 1)
    basis = options.choice("basis", "gate", ("gate", "box"))
    _tone_overview(picture, region, reference, dark, light, result)
    if reference_box is not None:
        result.overlays.append(rectangle(reference_box, "Ref", "amber"))
        result.payload["reference_box"] = reference_box.dump()
    if basis == "gate":
        _gate_rows(picture, scan, options, reference, dark, light, result)
    else:
        result.overlays.append(rectangle(region, "Density area"))
        for item in result.payload["colors"]:
            result.rows.append({
                "Channel": item["channel"],
                "Median": item["median"],
                "Bright pixels": item["bright_pixels"],
                "Dark pixels": item["dark_pixels"],
            })
    return result


def probe_exposure(picture, scan, options, point):
    from .geometry import centered_box

    reference, reference_box = _reference(picture, scan, options)
    radius = options.integer("radius", 8, 1, 100)
    region = centered_box(point, 2 * radius + 1).intersect(picture.bounds)
    lower = options.number("toe", .055, 0, .9)
    upper = options.number("shoulder", .78, lower + .01, 1)
    stats = exposure_statistics(picture, region, reference, lower, upper)
    return {
        "point": point.dump(),
        "box": region.dump(),
        "stats": stats.dump(),
        "reference": scalar(reference),
        "reference_box": reference_box.dump() if reference_box else None,
    }
