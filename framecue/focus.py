from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .errors import EvidenceError
from .geometry import Box, Point
from .results import Result, dot, line, scalar, trace
from .signal import average_axis, crossing, robust_location


@dataclass(frozen=True)
class EdgeProfile:
    offsets: np.ndarray
    levels: np.ndarray
    valid: np.ndarray
    contrast: float | None
    lower: float | None
    upper: float | None
    count: int
    method: str

    @property
    def spread(self):
        if self.lower is None or self.upper is None:
            return None
        return abs(self.upper - self.lower)


def _strip_coordinates(start, stop, half_width, samples):
    dx, dy = stop.x - start.x, stop.y - start.y
    length = start.distance(stop)
    u = np.linspace(0, 1, samples)
    xs, ys = start.x + dx * u, start.y + dy * u
    offsets = np.arange(-half_width, half_width + .25, .5)
    return offsets, xs[:, None] - dy / length * offsets, ys[:, None] + dx / length * offsets


def _edge_profile(offsets, levels, support, count):
    selector = max(2, len(offsets) // 6)
    outer_1 = levels[:selector][support[:selector]]
    outer_2 = levels[-selector:][support[-selector:]]
    if min(len(outer_1), len(outer_2)) < max(2, selector // 2):
        return EdgeProfile(offsets, levels, support, None, None, None, count, "no plateau support")
    a, b = (float(np.median(values)) for values in (outer_1, outer_2))
    dark, light = sorted((a, b))
    if light - dark < .03:
        return EdgeProfile(offsets, levels, support, light - dark, None, None, count, "low contrast")
    softened = ndimage.gaussian_filter1d(levels, .85, mode="nearest")
    selection = min(len(softened) - 2, int(np.argmax(np.abs(np.diff(softened)))))
    lower, upper = None, None
    search = tuple(range(max(0, selection - 13), min(len(levels) - 1, selection + 14)))
    for p in sorted(search, key=lambda p: abs(p - selection)):
        if not support[p] or not support[p + 1]:
            continue
        if lower is None:
            lower = crossing(offsets, softened, dark + .1 * (light - dark), p, p + 1)
        if upper is None:
            upper = crossing(offsets, softened, dark + .9 * (light - dark), p, p + 1)
    method = "line spread" if lower is not None and upper is not None else "partial edge"
    return EdgeProfile(offsets, softened, support, light - dark, lower, upper, count, method)


def sample_edge(picture, start, stop, half_width, count):
    offsets, xs, ys = _strip_coordinates(start, stop, half_width, count)
    values, valid = picture.sample_linear(xs, ys)
    levels, support = average_axis(values, valid, fraction=.64)
    profiles = int(np.count_nonzero(valid.mean(axis=1) > .8))
    return _edge_profile(offsets, levels, support, profiles)


def _response(profile):
    if profile.spread is None or not np.all(profile.valid):
        return [], None
    derivative = np.gradient(profile.levels, profile.offsets)
    sign = 1 if profile.levels[-1] >= profile.levels[0] else -1
    derivative = np.maximum(0, sign * derivative) * np.hanning(len(profile.offsets))
    if np.max(derivative) <= 0:
        return [], None
    length = max(128, 4 * len(derivative))
    frequency = np.fft.rfftfreq(length, d=.5)
    transfer = np.abs(np.fft.rfft(derivative, n=length))
    transfer /= max(1e-10, transfer[0])
    usable = frequency <= .5
    frequency, transfer = frequency[usable], transfer[usable]
    cutoff = crossing(frequency, transfer, .5, 0, len(transfer) - 1)
    return [[scalar(a, 5), scalar(b, 4)] for a, b in zip(frequency, transfer)], cutoff


def analyze_focus(picture, scan, options):
    region = scan.inspection.require_size(12, 12)
    width = options.integer("half_width", 11, 4, 45)
    count = options.integer("samples", 115, 12, 500)
    x = region.x + region.width * .22
    y0, y1 = region.y + region.height * .25, region.y + region.height * .65
    start, stop = options.two_points(picture, {"x": x, "y": y0}, {"x": x, "y": y1})
    profile = sample_edge(picture, start, stop, width, count)
    frequencies, cutoff = _response(profile)
    result = Result("focus", "Edge response & sharpness", region)
    result.metric("10–90% spread", scalar(profile.spread, 3), "px", "mint")
    result.metric("Half-response", scalar(cutoff, 4), "cycles/px")
    result.metric("Plateau contrast", scalar(profile.contrast, 4), "luma")
    result.metric("Cross sections", profile.count)
    values = [[scalar(offset, 2), scalar(level, 5) if keep else None] for offset, level, keep in zip(profile.offsets, profile.levels, profile.valid)]
    result.traces.append(trace("Across-edge profile", values, "mint", "luma"))
    if frequencies:
        result.traces.append(trace("Approximate MTF", frequencies, "violet", "relative"))
    result.overlays.extend([
        line([(start.x, start.y), (stop.x, stop.y)], "edge", "mint"),
        dot(start.x, start.y, "A", "mint"),
        dot(stop.x, stop.y, "B", "amber"),
    ])
    for i, alpha in enumerate(np.linspace(.08, .92, 9)):
        dx, dy = stop.x - start.x, stop.y - start.y
        middle = start.moved(dx * alpha, dy * alpha)
        span = start.distance(stop)
        a = middle.moved(dy / span * width, -dx / span * width)
        b = middle.moved(-dy / span * width, dx / span * width)
        result.overlays.append(line([(a.x, a.y), (b.x, b.y)], "", "ghost"))
    result.rows = [
        {"Position": "10%", "Offset px": scalar(profile.lower, 4), "Method": profile.method},
        {"Position": "90%", "Offset px": scalar(profile.upper, 4), "Method": profile.method},
    ]
    if profile.spread is None:
        result.note("Set A and B along a long, isolated transition with two visible plateaus.", "warn")
    result.payload = {
        "start": start.dump(),
        "stop": stop.dump(),
        "half_width": width,
        "measure": {"spread": scalar(profile.spread), "contrast": scalar(profile.contrast), "half_response": scalar(cutoff)},
        "offset_lower": scalar(profile.lower),
        "offset_upper": scalar(profile.upper),
    }
    return result
