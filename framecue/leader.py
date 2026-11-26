from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .errors import EvidenceError
from .frames import locate_gates
from .geometry import Box, Interval, runs
from .results import Result, line, rectangle, scalar, trace
from .signal import Profile, average_axis, median_axis, robust_location


@dataclass(frozen=True)
class BlankBand:
    region: Box
    values: np.ndarray
    variation: np.ndarray
    support: np.ndarray
    clear: np.ndarray


@dataclass(frozen=True)
class LeadSpan:
    interval: Interval
    band: Box
    classification: str
    dark: float
    detail: float
    covered: float

    def dump(self):
        return {
            "first": self.interval.start,
            "stop": self.interval.stop,
            "class": self.classification,
            "median_luma": scalar(self.dark, 6),
            "detail": scalar(self.detail, 5),
            "coverage": scalar(self.covered, 4),
            "box": self.band.dump(),
        }


def _edge_density(crop):
    edge = np.abs(np.diff(crop.gray, axis=0))
    has_pair = crop.valid[1:, :] & crop.valid[:-1, :]
    measured, accepted = average_axis(edge, has_pair, fraction=.75)
    return measured, accepted


def _blankness(picture, region, contrast, smooth):
    crop = picture.crop(region)
    median, allowed = median_axis(crop.gray, crop.valid, fraction=.75)
    variation, edge_support = _edge_density(crop)
    support = allowed & edge_support
    weights = ndimage.uniform_filter1d(support.astype(float), smooth, mode="nearest")
    response = ndimage.uniform_filter1d(np.where(support, variation, 0), size=smooth, mode="nearest")
    averaging = np.divide(response, weights, out=np.full_like(response, 1), where=weights > 0)
    safe = (averaging < contrast) & support & (weights >= .92)
    return BlankBand(region, median, averaging, support, safe)


def _ambiguous_zone(picture_band, gates, clearance):
    included = np.ones(picture_band.region.width, dtype=bool)
    for gate in gates:
        x0 = gate.left.x - clearance - picture_band.region.x
        x1 = gate.right.x + clearance - picture_band.region.x
        start, stop = max(0, x0), min(len(included), x1)
        if start < stop:
            included[start:stop] = False
    return included


def _stable_span(band, acceptance, minimum, low, high):
    entries = []
    for interval in runs(acceptance):
        if interval.length < minimum:
            continue
        section = interval.selection
        middle, spread = robust_location(band.values[section])
        noise = float(np.median(band.variation[section]))
        support = float(np.mean(band.support[section]))
        if middle <= low:
            label = "dark leader"
        elif middle >= high:
            label = "clear leader"
        else:
            label = "base only" if spread <= .04 else "uneven leader"
        natural = interval.shifted(band.region.x)
        box = Box(natural.start, band.region.y, natural.length, band.region.height)
        entries.append(LeadSpan(natural, box, label, middle, noise, support))
    return entries


def _risk_distance(span, gates):
    if not gates:
        return None
    gates_min = min(gate.left.x for gate in gates)
    gates_max = max(gate.right.x for gate in gates)
    if span.stop <= gates_min:
        return gates_min - span.stop
    if span.start >= gates_max:
        return span.start - gates_max
    distances = []
    for gate in gates:
        a, b = gate.left.x, gate.right.x
        if span.stop <= a:
            distances.append(a - span.stop)
        elif span.start >= b:
            distances.append(span.start - b)
        else:
            return 0
    return min(distances) if distances else None


def _start_stop(spans, overall):
    if not spans:
        return [], []
    prefix = [span for span in spans if span.interval.start <= overall.x + max(4, overall.width // 10)]
    suffix = [span for span in spans if span.interval.stop >= overall.right - max(4, overall.width // 10)]
    return prefix, suffix


def analyze_leader(picture, scan, options):
    source = scan.region("picture", keep_vertical=True, minimum=(24, 14))
    inset = min(10, source.height // 8)
    source = source.inset(0, inset)
    smoothing = options.integer("smoothing", 9, 3, 101)
    contrast = options.number("texture_floor", .018, .003, .18)
    minimum = options.integer("min_length", 24, 6, 500)
    dark = options.number("dark_limit", .10, .01, .6)
    clear = options.number("clear_limit", .55, dark + .04, .98)
    clearance = options.integer("clearance", 3, 0, 60)
    reference = _blankness(picture, source, contrast, smoothing)
    _, gates, _, _, _ = locate_gates(picture, scan, options)
    exclude_picture = _ambiguous_zone(reference, gates, clearance)
    spans = _stable_span(reference, reference.clear & exclude_picture, minimum, dark, clear)
    front, end = _start_stop(spans, source)
    result = Result("leader", "Leader and tail survey", scan.inspection)
    result.metric("Leading blank spans", len(front), tone="mint")
    result.metric("Trailing blank spans", len(end), tone="mint")
    result.metric("All blank spans", len(spans))
    result.metric("Protected gates", len(gates))
    result.traces.append(trace("Picture band luma", Profile(source.x, reference.values, reference.support).points(), "mint", "luma"))
    result.traces.append(trace("Picture texture", Profile(source.x, reference.variation, reference.support).points(), "violet", "luma"))
    proof = []
    for item in spans:
        category = "Lead" if item in front else "Tail" if item in end else "Internal"
        closest = _risk_distance(item.interval, gates)
        result.overlays.append(rectangle(item.band, category, "mint" if category != "Internal" else "violet"))
        result.rows.append({
            "Position": category,
            "Start x": item.interval.start,
            "End x": item.interval.stop - 1,
            "Length": item.interval.length,
            "Clearance": closest,
            "Appearance": item.classification,
        })
        proof.append({**item.dump(), "position": category, "clearance": closest})
    for gate in gates:
        result.overlays.append(rectangle(gate.region, "", "ghost"))
    if not gates:
        result.note("Blankness is measured, but no protected image gates were detected. Confirm boundaries manually.", "warn")
    if not spans:
        result.note("No blank run long enough for the selected minimum remains outside measured gates.")
    result.payload = {"spans": proof, "protected": [gate.dump() for gate in gates]}
    return result
