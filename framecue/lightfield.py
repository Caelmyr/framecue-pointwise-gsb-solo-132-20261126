from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .errors import EvidenceError
from .geometry import Box, Interval, runs
from .results import Result, line, rectangle, scalar, trace
from .signal import Profile, average_axis, median_axis, robust_location


@dataclass(frozen=True)
class LightBand:
    region: Box
    raw: np.ndarray
    base: np.ndarray
    support: np.ndarray
    corrected: np.ndarray
    intervals: tuple
    kind: str

    @property
    def reference(self):
        if not np.any(self.support):
            return None
        return float(np.median(self.raw[self.support]))

    @property
    def noise(self):
        _, spread = robust_location(self.corrected[self.support])
        return spread

    def dump(self):
        return {
            "kind": self.kind,
            "region": self.region.dump(),
            "reference_level": scalar(self.reference),
            "residual_spread": scalar(self.noise),
            "supported_count": int(np.count_nonzero(self.support)),
        }


def _subband(inspection, anchor, stop, fraction_a, fraction_b):
    y0 = int(round(anchor + (stop - anchor) * fraction_a))
    y1 = int(round(anchor + (stop - anchor) * fraction_b))
    if y1 <= y0:
        return None
    return Box(inspection.x, y0, inspection.width, y1 - y0)


def _base_bands(scan):
    span = scan.inspection.require_size(32)
    upper = scan.upper_rail
    lower = scan.lower_rail
    film_top = scan.upper_edge.center.y
    film_base = scan.lower_edge.center.y
    first = _subband(span, film_top, upper.y, .62, 1)
    second = _subband(span, lower.bottom, film_base, 0, .52)
    return first, second


def _approximate_trend(values, support, window):
    repair = np.asarray(values, dtype=float).copy()
    visible = np.flatnonzero(support)
    if len(visible) < 4:
        return None, None
    targets = np.arange(len(values))
    repair[~support] = np.interp(targets[~support], visible, values[visible])
    span = min(len(values) | 1, window)
    high = ndimage.percentile_filter(repair, 38, size=span, mode="nearest")
    trend = ndimage.gaussian_filter1d(high, max(.8, window * .075), mode="nearest")
    stable = ndimage.uniform_filter1d(support.astype(float), size=max(3, span // 3), mode="nearest") >= .44
    return trend, stable & support


def _one_band(picture, region, window, kind, statistic):
    if region is None or region.height < 3:
        raise EvidenceError(f"Set the {kind} material-edge and hole bands farther apart.")
    cropped = picture.crop(region)
    axis = median_axis if statistic == "median" else average_axis
    row, support = axis(cropped.gray, cropped.valid, fraction=.72)
    trend, stable = _approximate_trend(row, support, window)
    if trend is None:
        zeros = np.zeros_like(row)
        return LightBand(region, row, zeros, support & False, zeros, (), kind)
    corrected = np.where(stable, row - trend, 0)
    return LightBand(region, row, trend, stable, corrected, runs(stable, region.x), kind)


def _single_runs(index, band, floor, minimum):
    amber = (band.corrected >= floor) & band.support
    dark = (band.corrected <= -floor) & band.support
    for target, status in [(amber, "bright"), (dark, "dark")]:
        for interval in runs(target, band.region.x):
            if interval.length < minimum:
                continue
            group = interval.shifted(-band.region.x)
            values = band.corrected[group.selection]
            max_id = int(np.argmax(np.abs(values)))
            yield {
                "origin": band.kind,
                "first": interval.start,
                "stop": interval.stop,
                "peak": scalar(values[max_id], 6),
                "peak_x": interval.start + max_id,
                "type": status,
            }


def _common_regions(top, lower):
    if top.region.x != lower.region.x or top.region.width != lower.region.width:
        return np.asarray([], dtype=bool)
    return top.support & lower.support


def _combine_bands(top, lower, floor, minimum):
    share = _common_regions(top, lower)
    hot = (top.corrected >= floor) & (lower.corrected >= floor) & share
    dark = (top.corrected <= -floor) & (lower.corrected <= -floor) & share
    groups = []
    for mask, tag in ((hot, "paired bright"), (dark, "paired dark")):
        for area in runs(mask, top.region.x):
            if area.length < minimum:
                continue
            source = area.shifted(-top.region.x).selection
            a, b = top.corrected[source], lower.corrected[source]
            weights = np.minimum(np.abs(a), np.abs(b))
            offset = np.argmax(weights)
            groups.append({
                "origin": "both",
                "first": area.start,
                "stop": area.stop,
                "peak": scalar((a[offset] + b[offset]) / 2),
                "upper": scalar(a[offset]),
                "lower": scalar(b[offset]),
                "peak_x": area.start + int(offset),
                "type": tag,
            })
    return groups


def _trend_ratio(a, b):
    support = a.support & b.support
    values_a, values_b = a.raw[support], b.raw[support]
    if not len(values_a):
        return None
    denominator = np.median(values_b)
    if denominator <= 0:
        return None
    return float(np.median(values_a) / denominator)


def analyze_lightfield(picture, scan, options):
    result = Result("lightfield", "Base illumination", scan.inspection)
    target = options.integer("trend_length", 121, 15, 481) | 1
    method = options.choice("statistic", "median", ("median", "mean"))
    upper, lower = (
        _one_band(picture, box, target, kind, method)
        for box, kind in zip(_base_bands(scan), ("upper", "lower"))
    )
    floor = options.number("floor", .026, .003, .30)
    minimum = options.integer("min_length", 4, 1, 100)
    photometry = [
        *_single_runs(0, upper, floor, minimum),
        *_single_runs(1, lower, floor, minimum),
        *_combine_bands(upper, lower, floor, minimum),
    ]
    photometry.sort(key=lambda entry: (entry["first"], entry["origin"], entry["stop"]))
    result.metric("Upper base luma", scalar(upper.reference, 4), tone="mint")
    result.metric("Lower base luma", scalar(lower.reference, 4))
    result.metric("Rail balance", scalar(_trend_ratio(upper, lower), 4))
    result.metric("Irregular spans", len(photometry), tone="amber" if photometry else "")
    shared = _common_regions(upper, lower)
    result.metric("Common support", scalar(np.mean(shared) * 100, 2) if len(shared) else None, "%")
    result.overlays.extend([rectangle(upper.region, "upper base", "mint"), rectangle(lower.region, "lower base", "violet")])
    for band, label, color in [(upper, "Upper", "mint"), (lower, "Lower", "violet")]:
        offset = band.region.x
        result.traces.append(trace(f"{label} base luma", Profile(offset, band.raw, band.support).points(), color, "luma"))
        result.traces.append(trace(f"{label} base deviation", Profile(offset, band.corrected, band.support).points(), color, "luma"))
    for item in photometry[:85]:
        result.rows.append({
            "Rail": item["origin"],
            "Start x": item["first"],
            "End x": item["stop"] - 1,
            "Peak x": item["peak_x"],
            "Deviation": item["peak"],
            "Type": item["type"],
        })
        band = lower if item["origin"] == "lower" else upper
        box = Box(item["first"], band.region.y - 3, item["stop"] - item["first"], band.region.height + 6).intersect(picture.bounds)
        result.overlays.append(rectangle(box, "", "amber"))
    if not photometry:
        result.note("The selected base bands have no sustained deviations above the current floor.")
    result.payload = {
        "bands": [upper.dump(), lower.dump()],
        "intervals": photometry[:400],
        "total_intervals": len(photometry),
    }
    return result
