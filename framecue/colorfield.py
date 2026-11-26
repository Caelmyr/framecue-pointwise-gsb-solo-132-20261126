from dataclasses import dataclass

import numpy as np

from .errors import EvidenceError
from .frames import locate_gates
from .geometry import Box, evenly_spaced
from .results import Result, rectangle, scalar, trace
from .signal import robust_location


@dataclass(frozen=True)
class ColorPopulation:
    label: str
    red: float | None
    green: float | None
    blue: float | None
    rg: float | None
    bg: float | None
    rg_spread: float | None
    bg_spread: float | None
    count: int

    def dump(self):
        return {
            "tone": self.label,
            "r": scalar(self.red),
            "g": scalar(self.green),
            "b": scalar(self.blue),
            "rg": scalar(self.rg),
            "bg": scalar(self.bg),
            "rg_spread": scalar(self.rg_spread),
            "bg_spread": scalar(self.bg_spread),
            "count": self.count,
        }


@dataclass(frozen=True)
class ColorArea:
    box: Box
    name: str
    rows: tuple

    def dump(self):
        return {"name": self.name, "box": self.box.dump(), "tones": [sample.dump() for sample in self.rows]}


def linearize(rgb):
    return np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)


def _source_pixels(picture, area, calibrated, maximum):
    cropped = picture.crop(area)
    kept = cropped.valid.flatten()
    linear = cropped.rgba[:, :, :3].reshape(-1, 3)[kept].astype(np.float32) / 255
    luma = cropped.gray.flatten()[kept]
    if len(luma) > maximum:
        take = evenly_spaced(0, len(luma), maximum)
        linear, luma = linear[take], luma[take]
    rgb = linearize(linear) if calibrated else linear
    return rgb, luma


def _chromatic_values(pixels):
    guarded = np.maximum(pixels, .004)
    log_values = np.log2(guarded)
    uv = log_values[:, 0] - log_values[:, 1]
    vv = log_values[:, 2] - log_values[:, 1]
    return uv, vv


def _population(label, pixels, minimum):
    count = len(pixels)
    if count < minimum:
        return ColorPopulation(label, None, None, None, None, None, None, None, count)
    r, g, b = np.median(pixels, axis=0)
    a, b_measure = _chromatic_values(pixels)
    median_a, spread_a = robust_location(a)
    median_b, spread_b = robust_location(b_measure)
    return ColorPopulation(label, float(r), float(g), float(b), median_a, median_b, spread_a, spread_b, count)


def _groups(rgb, luma, limits, count):
    split_a, split_b = limits
    clipped = (luma >= .01) & (luma <= .985)
    groups = {
        "low": clipped & (luma < split_a),
        "mid": clipped & (luma >= split_a) & (luma < split_b),
        "high": clipped & (luma >= split_b),
    }
    out = []
    for label, selected in groups.items():
        out.append(_population(label, rgb[selected], count))
    return tuple(out)


def _single_area(picture, box, title, options, reference_limits):
    maximum = options.integer("sample_budget", 40_000, 800, 200000)
    linear = options.flag("linear", False)
    count = options.integer("min_population", 16, 6, 500)
    pixels, luma = _source_pixels(picture, box, linear, maximum)
    return ColorArea(box, title, _groups(pixels, luma, reference_limits, count))


def _select_chromatic_reference(picture, scan, options, limits):
    ref = options.raw.get("reference")
    if ref is None:
        return None
    box = Box.parse(ref, picture.width, picture.height, "Chromatic reference")
    return _single_area(picture, box, "Reference", options, limits)


def _channel_delta(row, reference, position):
    if reference is None:
        return row.rg if position == 0 else row.bg
    if position == 0:
        delta, base = row.rg, reference.rg
    else:
        delta, base = row.bg, reference.bg
    if delta is None or base is None:
        return None
    return delta - base


def _color_readings(picture, scan, options, limits):
    origin = scan.inspection.require_size(8, 8)
    use = options.choice("region_basis", "gates", ("gates", "box"))
    if use == "box":
        return (_single_area(picture, origin, "Inspection", options, limits),)
    _, gates, _, _, _ = locate_gates(picture, scan, options)
    if not gates:
        return (_single_area(picture, origin, "Inspection", options, limits),)
    samples = []
    for gate in gates[:60]:
        box = gate.region.inset(gate.region.width // 11, gate.region.height // 12)
        samples.append(_single_area(picture, box, f"G{gate.number:02d}", options, limits))
    return tuple(samples)


def _append_metrics(result, areas, reference):
    red, blue = [], []
    number = 0
    for area in areas:
        for index, reading in enumerate(area.rows):
            row = reference.rows[index] if reference else None
            a, b = _channel_delta(reading, row, 0), _channel_delta(reading, row, 1)
            if a is not None and b is not None:
                red.append(a)
                blue.append(b)
            number += reading.count
    match_red, _ = robust_location(red)
    match_blue, _ = robust_location(blue)
    result.metric("Red / green", scalar(match_red, 4), "stops", "amber")
    result.metric("Blue / green", scalar(match_blue, 4), "stops", "violet")
    result.metric("Tone populations", len(red))
    result.metric("Sampled pixels", number)


def _chroma_traces(areas, reference):
    curves = []
    for position, label in enumerate(("Red–green", "Blue–green")):
        points = []
        for ai, area in enumerate(areas):
            for ti, population in enumerate(area.rows):
                item = reference.rows[ti] if reference else None
                points.append([3 * ai + ti + 1, scalar(_channel_delta(population, item, position))])
        curves.append(trace(label, points, "amber" if position == 0 else "violet", "stops"))
    return curves


def analyze_colorfield(picture, scan, options):
    low = options.number("low_split", .16, .025, .82)
    high = options.number("high_split", .41, low + .05, .96)
    cut = (low, high)
    areas = _color_readings(picture, scan, options, cut)
    reference = _select_chromatic_reference(picture, scan, options, cut)
    result = Result("colorfield", "Color balance populations", scan.inspection)
    _append_metrics(result, areas, reference)
    result.traces.extend(_chroma_traces(areas, reference))
    if reference:
        result.overlays.append(rectangle(reference.box, "Color reference", "ghost"))
    for area in areas:
        result.overlays.append(rectangle(area.box, area.name, "mint"))
        for index, item in enumerate(area.rows):
            base = reference.rows[index] if reference else None
            result.rows.append({
                "Area": area.name,
                "Tone": item.label,
                "R/G": scalar(_channel_delta(item, base, 0), 4),
                "B/G": scalar(_channel_delta(item, base, 1), 4),
                "R/G spread": scalar(item.rg_spread, 4),
                "Samples": item.count,
            })
    if not any(row.rg is not None for area in areas for row in area.rows):
        result.note("No tone group has enough usable color samples.", "warn")
    result.payload = {
        "regions": [area.dump() for area in areas],
        "reference": reference.dump() if reference else None,
        "tone_breaks": list(cut),
        "space": "linear RGB" if options.flag("linear", False) else "scan RGB",
    }
    return result
