from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .errors import EvidenceError
from .geometry import Point
from .results import Result, dot, line, scalar, trace
from .signal import average_axis, crossing, robust_location

CHANNEL_NAMES = ("Red", "Green", "Blue")
CHANNEL_TONES = ("amber", "mint", "violet")


@dataclass(frozen=True)
class ChannelTransition:
    crossing: float | None
    low: float | None
    high: float | None
    contrast: float | None
    along: float

    @property
    def width(self):
        if self.low is None or self.high is None:
            return None
        return abs(self.high - self.low)

    def dump(self):
        return {
            "offset": scalar(self.crossing, 5),
            "low": scalar(self.low, 5),
            "high": scalar(self.high, 5),
            "spread": scalar(self.width, 5),
            "contrast": scalar(self.contrast, 5),
            "along": scalar(self.along, 4),
        }


@dataclass(frozen=True)
class ColorRead:
    offset: np.ndarray
    profiles: np.ndarray
    support: np.ndarray
    hits: tuple
    samples: tuple
    start: Point
    stop: Point


def _segment_grid(start, stop, positions, radius):
    along_x = stop.x - start.x
    along_y = stop.y - start.y
    length = start.distance(stop)
    u = np.linspace(0, 1, positions)
    offset = np.linspace(-radius, radius, radius * 4 + 1)
    origin_x = start.x + along_x * u
    origin_y = start.y + along_y * u
    x = origin_x[:, None] - along_y / length * offset
    y = origin_y[:, None] + along_x / length * offset
    return offset, x, y


def _normalized_rgb(picture, x, y, support):
    samples = []
    safe_x, safe_y = np.where(support, x, 0), np.where(support, y, 0)
    for channel in range(3):
        field = picture.rgba[:, :, channel]
        value = ndimage.map_coordinates(field, [safe_y, safe_x], order=1, mode="nearest", output=np.float32)
        samples.append(value / 255)
    return np.stack(samples, axis=0)


def _plateaus(profile, support):
    size = max(4, len(profile) // 6)
    first = profile[:size][support[:size]]
    second = profile[-size:][support[-size:]]
    if min(len(first), len(second)) < size // 2:
        return None
    return float(np.median(first)), float(np.median(second))


def _transition(offset, profile, support, floor, along):
    plateaus = _plateaus(profile, support)
    if plateaus is None:
        return ChannelTransition(None, None, None, None, along)
    start, stop = plateaus
    contrast = abs(stop - start)
    if contrast < floor:
        return ChannelTransition(None, None, None, contrast, along)
    allowed = support[:-1] & support[1:]
    direction = 1 if stop > start else -1
    derivative = np.diff(profile) * direction
    noise = np.where(allowed, derivative, 0)
    winner = int(np.argmax(noise))
    if noise[winner] < .0025:
        return ChannelTransition(None, None, None, contrast, along)
    causal = sorted(range(max(0, winner - 21), min(len(allowed), winner + 22)), key=lambda index: abs(index - winner))
    found = []
    for q in (.5, .1, .9):
        level = start + (stop - start) * q
        location = None
        for i in causal:
            if not allowed[i] or derivative[i] <= 0:
                continue
            location = crossing(offset, profile, level, i, i + 1)
            if location is not None:
                break
        found.append(location)
    median, low, high = found
    return ChannelTransition(median, low, high, contrast, along)


def _read_segments(data, support, offset, groups, floor):
    points = np.arange(data.shape[1])
    rows = []
    for items in np.array_split(points, groups):
        if items.size < 4:
            continue
        supported = support[items]
        positions = np.mean(items) / max(1, len(points) - 1)
        tris = []
        for channel in range(3):
            average, covered = average_axis(data[channel, items], supported, fraction=.66)
            filtered = ndimage.gaussian_filter1d(average, .72, mode="nearest")
            tris.append(_transition(offset, filtered, covered, floor, float(positions)))
        rows.append(tuple(tris))
    return tuple(rows)


def read_fringe(picture, scan, options):
    box = scan.inspection.require_size(14, 14)
    x = box.x + .222 * box.width
    start, stop = options.two_points(
        picture,
        {"x": x, "y": box.y + .26 * box.height},
        {"x": x, "y": box.y + .59 * box.height},
        minimum=12,
    )
    radius = options.integer("radius", 12, 5, 40)
    floor = options.number("contrast_floor", .035, .005, .5)
    groups = options.integer("groups", 6, 2, 14)
    along_count = min(480, max(groups * 8, int(round(start.distance(stop)))))
    offset, x, y = _segment_grid(start, stop, along_count, radius)
    _, support = picture.sample_linear(x, y)
    channel_data = _normalized_rgb(picture, x, y, support)
    rows = _read_segments(channel_data, support, offset, groups, floor)
    profiles, peaks = [], []
    for channel in range(3):
        means, coverage = average_axis(channel_data[channel], support, fraction=.65)
        filtered = ndimage.gaussian_filter1d(means, .72, mode="nearest")
        peaks.append(_transition(offset, filtered, coverage, floor, .5))
        profiles.append(np.where(coverage, filtered, np.nan))
    return ColorRead(offset, np.stack(profiles), support, tuple(peaks), rows, start, stop)


def _pair_drift(samples, reference, observed):
    deltas = []
    for rgb in samples:
        a, b = rgb[reference].crossing, rgb[observed].crossing
        if a is not None and b is not None:
            deltas.append(b - a)
    middle, spread = robust_location(deltas)
    return middle, spread, len(deltas)


def analyze_fringe(picture, scan, options):
    sampled = read_fringe(picture, scan, options)
    result = Result("fringe", "Channel edge displacement", scan.inspection)
    reference = options.choice("reference", "green", ("red", "green", "blue"))
    index = tuple(name.lower() for name in CHANNEL_NAMES).index(reference)
    result.metric("Reference channel", CHANNEL_NAMES[index])
    result.metric("Sample coverage", scalar(np.mean(sampled.support) * 100, 1), "%")
    start, stop = sampled.start, sampled.stop
    result.overlays.append(line([(start.x, start.y), (stop.x, stop.y)], "selected edge", "ghost"))
    result.overlays.extend([dot(start.x, start.y, "A"), dot(stop.x, stop.y, "B", "amber")])
    guesses = []
    dx, dy = stop.x - start.x, stop.y - start.y
    length = start.distance(stop)
    for i, name in enumerate(CHANNEL_NAMES):
        pair, spread, count = _pair_drift(sampled.samples, index, i)
        measured = sampled.hits[i]
        guesses.append({
            "channel": name,
            "offset": scalar(measured.crossing, 5),
            "reference_delta": scalar(pair, 5),
            "variation": scalar(spread, 5),
            "supported_groups": count,
            **measured.dump(),
        })
        if i != index:
            result.metric(f"{name} offset", scalar(pair, 3), "px", CHANNEL_TONES[i])
        values = [[scalar(x, 2), scalar(v, 5)] for x, v in zip(sampled.offset, sampled.profiles[i])]
        result.traces.append(trace(f"{name} edge", values, CHANNEL_TONES[i], "channel"))
        result.rows.append({
            "Channel": name,
            "Edge offset": scalar(measured.crossing, 3),
            "Relative px": scalar(pair, 3),
            "Variation": scalar(spread, 3),
            "Contrast": scalar(measured.contrast, 3),
            "Sections": count,
        })
        for rgb in sampled.samples:
            hit = rgb[i]
            if hit.crossing is None:
                continue
            x = start.x + dx * hit.along - hit.crossing * dy / length
            y = start.y + dy * hit.along + hit.crossing * dx / length
            result.overlays.append(dot(x, y, "", CHANNEL_TONES[i]))
    if all(record["supported_groups"] == 0 for record in guesses):
        result.note("Choose a strongly contrasting edge with room for a plateau on both sides.", "warn")
    result.payload = {
        "start": start.dump(),
        "end": stop.dump(),
        "reference": reference,
        "channels": guesses,
        "segments": [[channel.dump() for channel in entry] for entry in sampled.samples],
    }
    return result
