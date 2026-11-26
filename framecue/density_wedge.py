from dataclasses import dataclass

import numpy as np

from .errors import EvidenceError, FrameCueError
from .geometry import Box, Point, evenly_spaced, number
from .raster import window_values
from .results import Result, dot, line, rectangle, scalar, trace
from .signal import robust_location


@dataclass(frozen=True)
class Step:
    measurement: Box
    signal: float | None
    reference: float
    coverage: float
    spread: float | None
    darkness: float | None
    count: int

    def dump(self):
        return {
            "box": self.measurement.dump(),
            "nominal": self.reference,
            "signal": scalar(self.signal, 6),
            "darkness": scalar(self.darkness, 6),
            "coverage": scalar(self.coverage, 5),
            "dispersion": scalar(self.spread, 6),
            "count": self.count,
        }


def _labels(options, count):
    values = options.raw.get("standard_steps")
    if values is None:
        interval = options.number("step_size", .15, .01, .5)
        start = options.number("nominal_start", 0, 0, 3)
        return [scalar(start + index * interval) for index in range(count)]
    if not isinstance(values, list) or len(values) != count:
        raise FrameCueError("One nominal density is required per wedge cell.")
    return [number(value, f"Nominal step {i + 1}", 0, 5.0) for i, value in enumerate(values)]


def _wedge_box(scan, options):
    box = scan.inspection.require_size(16, 6)
    if options.choice("basis", "box", ("box", "edge")) == "edge":
        return scan.region("edge_mark", keep_vertical=True, minimum=(16, 6))
    return box


def _steps(span, count, direction, trim):
    along_x = direction in {"right", "left"}
    total = span.width if along_x else span.height
    boundaries = np.rint(np.linspace(0, total, count + 1)).astype(int)
    areas = []
    for low, high in zip(boundaries, boundaries[1:]):
        width = int(high - low)
        within = int(round(width * trim))
        if width - 2 * within < 2:
            raise EvidenceError("The selected wedge does not have enough pixels per cell.")
        section = int(low) + within
        if along_x:
            box = Box(span.x + section, span.y, width - 2 * within, span.height)
        else:
            box = Box(span.x, span.y + section, span.width, width - 2 * within)
        areas.append(box)
    return areas if direction in {"right", "down"} else list(reversed(areas))


def _dimension_density(signal, maximum, dark):
    base = maximum - dark
    measured = signal - dark
    if base < .01 or measured <= .003:
        return None
    return float(-np.log10(measured / base))


def _sample_light(pixels, name):
    if name == "luma":
        return pixels.gray[pixels.valid]
    idx = ("red", "green", "blue").index(name)
    return pixels.rgba[:, :, idx][pixels.valid] / 255


def _collect_step(picture, areas, names, channel, gap, reference):
    readout = []
    for box, label in zip(areas, names):
        pixels = _sample_light(picture.crop(box), channel)
        coverage = len(pixels) / box.area
        if coverage < .75 or len(pixels) < 9:
            readout.append(Step(box, None, label, coverage, None, None, len(pixels)))
            continue
        location, spread = robust_location(pixels)
        readout.append(Step(box, location, label, coverage, spread, None, len(pixels)))
    if reference == "brightest":
        positive = [item.signal for item in readout if item.signal is not None]
        max_level = max(positive, default=0)
    elif reference == "first":
        max_level = readout[0].signal or 0
    else:
        max_level = 1.0
    return [
        Step(item.measurement, item.signal, item.reference, item.coverage, item.spread,
            _dimension_density(item.signal, max_level, gap) if item.signal is not None else None, item.count)
        for item in readout
    ], max_level


def _regress(measurements):
    good = [item for item in measurements if item.darkness is not None]
    x = np.array([item.reference for item in good])
    y = np.array([item.darkness for item in good])
    if len(x) < 3 or np.ptp(x) < 1e-5:
        return None, None, None
    A = np.column_stack([x, np.ones(len(x))])
    slope, intercept = np.linalg.lstsq(A, y, rcond=None)[0]
    error = np.sqrt(np.mean((slope * x + intercept - y) ** 2))
    return float(slope), float(intercept), float(error)


def _step_order(measured):
    count = 0
    for first, second in zip(measured, measured[1:]):
        if first.darkness is None or second.darkness is None:
            continue
        if second.reference > first.reference and second.darkness < first.darkness - .006:
            count += 1
    return count


def _local_slopes(measured):
    segments = []
    for i, (first, second) in enumerate(zip(measured, measured[1:]), start=1):
        expected = second.reference - first.reference
        if first.darkness is None or second.darkness is None or abs(expected) < 1e-6:
            actual, slope = None, None
        else:
            actual = second.darkness - first.darkness
            slope = actual / expected
        segments.append({
            "between": [i, i + 1],
            "step_center": scalar((first.reference + second.reference) / 2),
            "expected_change": scalar(expected),
            "observed_change": scalar(actual),
            "slope": scalar(slope),
        })
    return segments


def read_wedge(picture, scan, options):
    box = _wedge_box(scan, options)
    count = options.integer("count", 7, 3, 20)
    direction = options.choice("direction", "right", ("right", "left", "down", "up"))
    trim = options.number("trim", .18, 0, .4)
    channel = options.choice("channel", "luma", ("luma", "red", "green", "blue"))
    dark = options.number("sensor_dark", .014, 0, .45)
    reference = options.choice("reference_level", "brightest", ("brightest", "first", "white"))
    cells = _steps(box, count, direction, trim)
    steps, measured_white = _collect_step(picture, cells, _labels(options, count), channel, dark, reference)
    return box, steps, measured_white


def analyze_wedge(picture, scan, options):
    area, steps, white = read_wedge(picture, scan, options)
    slope, intercept, error = _regress(steps)
    result = Result("wedge", "Densitometer step wedge", scan.inspection)
    result.metric("Wedge slope", scalar(slope, 4), tone="mint")
    result.metric("Intercept", scalar(intercept, 4), "D")
    result.metric("RMS fit error", scalar(error, 4), "D")
    result.metric("Reference light", scalar(white, 4))
    ordering = _step_order(steps)
    result.metric("Reversed steps", ordering, tone="amber" if ordering else "")
    result.traces.append(trace("Observed density vs nominal", [[item.reference, scalar(item.darkness)] for item in steps], "mint", "D"))
    if slope is not None:
        model = [[item.reference, scalar(item.reference * slope + intercept)] for item in steps]
        result.traces.append(trace("Linear wedge fit", model, "violet", "D"))
    segments = _local_slopes(steps)
    valid_slopes = [span["slope"] for span in segments if span["slope"] is not None]
    result.metric("Local slopes", len(valid_slopes))
    if valid_slopes:
        samples = [[span["step_center"], span["slope"]] for span in segments]
        result.traces.append(trace("Adjacent step slope", samples, "amber", "D / D"))
    result.overlays.append(rectangle(area, "wedge selection", "ghost"))
    for i, item in enumerate(steps, start=1):
        result.overlays.append(rectangle(item.measurement, f"W{i:02d}", "mint" if item.darkness is not None else "amber"))
        result.rows.append({
            "Step": i,
            "Expected D": item.reference,
            "Measured D": scalar(item.darkness, 4),
            "Error": scalar(item.darkness - item.reference, 4) if item.darkness is not None else None,
            "Light": scalar(item.signal, 4),
            "Support": item.count,
        })
    if any(item.darkness is None for item in steps):
        result.note("Empty cells lack enough transmitted light or original support.", "warn")
    if ordering > 0:
        result.note("Selected cells include an order reversal. Check wedge direction and image placement.", "warn")
    result.payload = {
        "wedge_box": area.dump(),
        "steps": [item.dump() for item in steps],
        "local_slopes": segments,
        "measured_white": scalar(white),
        "fit": {"slope": scalar(slope), "intercept": scalar(intercept), "rms": scalar(error)},
    }
    return result


def wedge_point(picture, scan, options, point):
    _, steps, white = read_wedge(picture, scan, options)
    for index, reading in enumerate(steps, start=1):
        if reading.measurement.contains(point.x, point.y):
            return {
                "step": index,
                "reference": scalar(white),
                "density": scalar(reading.darkness, 6),
                "nominal": reading.reference,
                "box": reading.measurement.dump(),
            }
    return {"step": None, "density": None, "reference": scalar(white)}
