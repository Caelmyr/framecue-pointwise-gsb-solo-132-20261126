from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .errors import EvidenceError
from .geometry import Box, Point, evenly_spaced, pixel_index
from .results import Result, dot, line, rectangle, scalar, trace
from .signal import Profile, average_axis, one_dim_peaks, robust_location


@dataclass(frozen=True)
class BandEvidence:
    band: Box
    values: np.ndarray
    support: np.ndarray
    response: np.ndarray

    def peak(self, x, distance):
        left = max(0, int(round(x - self.band.x)) - distance)
        right = min(len(self.values), int(round(x - self.band.x)) + distance + 1)
        if right <= left:
            return None
        window = np.where(self.support[left:right], self.response[left:right], 0)
        index = int(np.argmax(window))
        if window[index] <= 0:
            return None
        return (left + index + self.band.x, float(window[index]))


@dataclass(frozen=True)
class Splice:
    x: float
    slope: float
    strength: float
    bands: tuple
    clearance: float | None

    def dump(self):
        return {
            "x": scalar(self.x, 5),
            "slope": scalar(self.slope, 6),
            "strength": scalar(self.strength, 6),
            "clearance": scalar(self.clearance, 4),
            "bands": [{
                "x": int(x),
                "y": scalar(y, 2),
                "strength": scalar(strength),
            } for x, y, strength in self.bands],
        }


def _lateral_response(picture, band, polarity):
    cropped = picture.crop(band)
    light, support = average_axis(cropped.gray, cropped.valid, fraction=.70)
    smooth = ndimage.gaussian_filter1d(light, .8, mode="nearest")
    surround = ndimage.uniform_filter1d(smooth, size=11, mode="nearest")
    valley = surround - smooth
    if polarity == "dark":
        response = np.maximum(valley, 0)
    elif polarity == "light":
        response = np.maximum(-valley, 0)
    else:
        response = np.abs(valley)
    trustworthy = ndimage.minimum_filter1d(support.astype(np.int8), 5, mode="nearest") > 0
    return BandEvidence(band, light, trustworthy, response)


def _analysis_bands(picture, scan, polarity):
    region = scan.inspection.require_size(28, 35)
    if region.height < 75:
        band_count = 3
    else:
        band_count = 7
    centers = np.rint(np.linspace(.09 * region.height, .91 * region.height, band_count)).astype(int)
    height = max(3, int(round(region.height * .045)))
    return [
        _lateral_response(picture, Box(region.x, region.y + int(center) - height // 2, region.width, height), polarity)
        for center in centers
    ]


def _predict_offset(x_positions, y_positions, center_y):
    if len(x_positions) < 2:
        return 0.0, float(x_positions[0])
    differences = np.diff(y_positions)
    increments = np.diff(x_positions)
    slope = float(np.median(increments / differences))
    middle = float(np.median(x_positions - slope * (y_positions - center_y)))
    return slope, middle


def _splice_candidates(evidence, scan, floor, max_drift, minimum_bands):
    source = scan.inspection
    midpoint = source.center.y
    values = np.stack([item.response for item in evidence])
    support = np.stack([item.support for item in evidence])
    valid = support.sum(axis=0) >= 2
    combined = np.where(support, values, 0).max(axis=0)
    peaks = one_dim_peaks(combined, min_value=floor, separation=8, support=valid)
    accepted = []
    for rel_x in peaks:
        absolute = source.x + rel_x
        peak_matches = []
        for band in evidence:
            hit = band.peak(absolute, max_drift)
            if hit is None or hit[1] < floor:
                continue
            peak_matches.append((hit[0], band.band.center.y, hit[1]))
        if len(peak_matches) < minimum_bands:
            continue
        xs, ys, strength = (np.asarray(items) for items in zip(*peak_matches))
        slope, center = _predict_offset(xs, ys, midpoint)
        delta = np.abs(xs - (center + slope * (ys - midpoint)))
        keep = delta <= max(3, max_drift * .47)
        if int(np.sum(keep)) < minimum_bands:
            continue
        kept_band = tuple(item for item, allowed in zip(peak_matches, keep) if allowed)
        edge_strength = min(float(np.median(strength[keep])), .5)
        rating = edge_strength * len(kept_band) / len(evidence)
        accepted.append(Splice(center, slope, rating, kept_band, None))
    return accepted, combined, valid


def _deduplicate(lines, distance):
    chosen = []
    for candidate in sorted(lines, key=lambda c: (-c.strength, c.x)):
        if all(abs(c.x - candidate.x) >= distance for c in chosen):
            chosen.append(candidate)
    return sorted(chosen, key=lambda c: c.x)


def analyze_splices(picture, scan, options):
    result = Result("splices", "Splice survey", scan.inspection)
    floor = options.number("contrast", .029, .005, .3)
    drift = options.integer("drift", 16, 3, 100)
    polarity = options.choice("polarity", "both", ("light", "dark", "both"))
    bands = _analysis_bands(picture, scan, polarity)
    band_minimum = options.integer("band_minimum", max(3, len(bands) // 2), 2, len(bands))
    candidates, response, support = _splice_candidates(bands, scan, floor, drift, band_minimum)
    kept = _deduplicate(candidates, max(5, drift * .72))
    result.metric("Splice indications", len(kept), tone="mint")
    result.metric("Bands checked", len(bands))
    result.metric("Strongest score", scalar(max((item.strength for item in kept), default=0), 4))
    result.traces.append(trace("Peak side-band response", Profile(scan.inspection.x, response, support).points(), "amber", "luma"))
    y0, y1 = scan.inspection.y, scan.inspection.bottom - 1
    ycenter = scan.inspection.center.y
    for index, item in enumerate(kept, start=1):
        bounds = [(item.x + item.slope * (y - ycenter), y) for y in (y0, y1)]
        number = f"S{index:02d}"
        result.overlays.append(line(bounds, number, "amber"))
        for x, y, _ in item.bands:
            result.overlays.append(dot(x, y, "", "amber"))
        result.rows.append({
            "Splice": number,
            "Middle x": scalar(item.x, 2),
            "Drift": scalar(item.slope * (y1 - y0), 2),
            "Band support": len(item.bands),
            "Rating": scalar(item.strength, 4),
        })
    if not kept:
        result.note("No line is supported across enough selected bands.", "warn")
    result.payload = {"candidates": [item.dump() for item in kept], "bands": [band.band.dump() for band in bands]}
    return result


def probe_splice(picture, point, half_width, radius):
    x = pixel_index(point.x, 0, picture.width)
    y = pixel_index(point.y, 0, picture.height)
    region = Box.between(x - half_width, y - radius, x + half_width + 1, y + radius + 1).intersect(picture.bounds)
    region.require_size(5, 3)
    band = _lateral_response(picture, region, "both")
    peak = band.peak(x, half_width // 2)
    return {
        "point": Point(x, y).dump(),
        "window": region.dump(),
        "peak": {"x": peak[0], "strength": scalar(peak[1])} if peak else None,
        "profile": Profile(region.x, band.values, band.support).points(),
    }
