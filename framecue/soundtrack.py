from dataclasses import dataclass
from io import BytesIO
import wave

import numpy as np
from scipy import ndimage

from .errors import EvidenceError
from .geometry import Point, evenly_spaced, runs
from .results import Result, line, rectangle, scalar, trace
from .signal import Profile, average_axis, percentile_window, robust_location, weighted_center


@dataclass(frozen=True)
class SoundPrint:
    region: object
    support: np.ndarray
    occupancy: np.ndarray
    center: np.ndarray
    strength: np.ndarray
    samples: np.ndarray
    phase: np.ndarray
    threshold: float

    def spans(self):
        return [{"start": interval.start, "stop": interval.stop} for interval in runs(self.support, self.region.x)]

    def point(self, x):
        index = x - self.region.x
        if index < 0 or index >= self.region.width:
            return None
        allowed = self.support[index]
        return {
            "x": x,
            "track_y": scalar(self.center[index], 3) if allowed else None,
            "occupancy": scalar(self.occupancy[index], 4) if allowed else None,
            "sample": scalar(self.samples[index], 6) if allowed else None,
            "strength": scalar(self.strength[index], 5),
        }


def _track_levels(cropped, value):
    gray = cropped.gray[cropped.valid]
    if len(gray) < 16:
        raise EvidenceError("The sound band has insufficient opaque pixels.")
    low, high = percentile_window(gray, 15, 85)
    if high - low < .035:
        raise EvidenceError("The sound band has too little contrast to separate print from base.")
    return low + (high - low) * value, high - low


def _variable_area(cropped, region, threshold, polarity, contrast):
    level = cropped.gray >= threshold
    if polarity == "dark":
        level = ~level
    ink = level & cropped.valid
    totals = cropped.valid.sum(axis=0)
    usable = totals > 0
    count = ink.sum(axis=0)
    occupied = np.divide(count, totals, out=np.zeros(region.width, dtype=float), where=usable)
    indices = np.arange(region.y, region.bottom)
    vertical_centers = (ink * indices[:, None]).sum(axis=0)
    center = np.divide(vertical_centers, count, out=np.zeros(region.width), where=count > 0)
    response = np.abs(cropped.gray - threshold)
    excitation = np.divide(
        np.where(ink, response, 0).sum(axis=0),
        count,
        out=np.zeros(region.width),
        where=count > 0,
    )
    strength = np.clip(excitation / contrast, 0, 1)
    support = (totals >= np.ceil(region.height * .73)) & (count > 0) & (count < totals * .92)
    return occupied, center, strength, support


def _balance_widths(cropped, region, threshold, polarity):
    pivot = region.height // 2
    i, j = cropped.gray[:pivot], cropped.gray[pivot:]
    va, vb = cropped.valid[:pivot], cropped.valid[pivot:]
    a, b = (i >= threshold) & va, (j >= threshold) & vb
    if polarity == "dark":
        a, b = ~a & va, ~b & vb
    a, b = a.sum(axis=0), b.sum(axis=0)
    total = a + b
    return np.divide(b - a, total, where=total > 0, out=np.zeros_like(total, dtype=float))


def _normalize(samples, support, smoothing):
    centered = samples.copy().astype(float)
    if int(support.sum()) < 2:
        return np.zeros_like(centered)
    for span in runs(support):
        raw = centered[span.selection]
        baseline = np.median(raw)
        raw -= baseline
        if smoothing > 0 and len(raw) > 3:
            raw[:] = ndimage.gaussian_filter1d(raw, smoothing, mode="nearest")
    limit = np.percentile(np.abs(centered[support]), 98)
    samples = np.clip(centered / max(limit, .012), -1, 1)
    return np.where(support, samples, 0)


def read_soundprint(picture, scan, options):
    region = scan.region("sound", keep_vertical=True, minimum=(8, 8))
    cropped = picture.crop(region)
    threshold = options.number("threshold", .48, .04, .96)
    polarity = options.choice("polarity", "light", ("light", "dark"))
    sample_type = options.choice("sample_type", "area", ("area", "density"))
    smoothing = options.number("smoothing", .35, 0, 4)
    level, contrast = _track_levels(cropped, threshold)
    occupancy, center, strength, support = _variable_area(cropped, region, level, polarity, contrast)
    if sample_type == "density":
        signal, allowed = average_axis(cropped.gray, cropped.valid, fraction=.83)
        support &= allowed
    else:
        signal = occupancy
    phase = _balance_widths(cropped, region, level, polarity)
    output = _normalize(signal, support, smoothing)
    return SoundPrint(region, support, occupancy, center, strength, output, phase, level)


def _overlay_segments(sound):
    overlays = [rectangle(sound.region, "sound band", "violet")]
    for segment in runs(sound.support, sound.region.x):
        points = []
        for x in evenly_spaced(segment.start, segment.stop, 160):
            row = sound.point(int(x))
            points.append((x, row["track_y"]))
        if len(points) > 1:
            overlays.append(line(points, "", "mint"))
    return overlays


def analyze_soundtrack(picture, scan, options):
    sound = read_soundprint(picture, scan, options)
    result = Result("sound", "Optical sound reading", scan.inspection)
    count = int(sound.support.sum())
    result.metric("Sound columns", count, "px", "mint")
    result.metric("Supported", scalar(count / sound.region.width * 100, 2), "%")
    result.metric("Breaks", len(runs(~sound.support)))
    result.metric("Track threshold", scalar(sound.threshold, 4), "luma")
    result.traces.append(trace("Audition waveform", Profile(sound.region.x, sound.samples, sound.support).points(1200), "violet", "normalized"))
    result.traces.append(trace("Occupied width", Profile(sound.region.x, sound.occupancy, sound.support).points(800), "mint", "fraction"))
    result.traces.append(trace("Cross-band balance", Profile(sound.region.x, sound.phase, sound.support).points(800), "amber", "fraction"))
    for span in runs(sound.support, sound.region.x):
        before = span.start - sound.region.x
        after = span.stop - sound.region.x
        region = slice(before, after)
        rms = np.sqrt(np.mean(sound.samples[region] ** 2))
        result.rows.append({
            "Start x": span.start,
            "End x": span.stop - 1,
            "Length": span.length,
            "RMS": scalar(rms, 4),
            "Median y": scalar(np.median(sound.center[region]), 2),
        })
    result.overlays.extend(_overlay_segments(sound))
    result.payload = {
        "band": sound.region.dump(),
        "support": sound.spans(),
        "threshold": scalar(sound.threshold),
        "readings": [sound.point(int(x)) for x in evenly_spaced(sound.region.x, sound.region.right, 260)],
    }
    if count < sound.region.width:
        result.note("Audition inserts silence in unsupported columns. An edge pixel never fills a gap.")
    if not count:
        result.note("The selected band has no usable optical sound evidence.", "warn")
    return result


def sound_point(picture, scan, options, point):
    sound = read_soundprint(picture, scan, options)
    x = int(round(point.x))
    result = sound.point(x)
    if result is None:
        return {"x": x, "sample": None, "reason": "outside sound span"}
    return {**result, "normalization": "per supported span"}


def audio_bytes(picture, scan, options):
    sound = read_soundprint(picture, scan, options)
    if int(sound.support.sum()) < 2:
        raise EvidenceError("No supported optical samples are available for playback.")
    original_rate = options.integer("scan_rate", 720, 32, 8000)
    audio_rate = 16000
    count = max(1, int(round(len(sound.samples) * audio_rate / original_rate)))
    positions = np.arange(count, dtype=float) * original_rate / audio_rate
    output = np.zeros(count, dtype=np.float32)
    for span in runs(sound.support):
        inside = (positions >= span.start) & (positions < span.stop)
        output[inside] = np.interp(positions[inside], np.arange(span.start, span.stop), sound.samples[span.selection])
    output = np.rint(output * 29490).astype("<i2")
    buffer = BytesIO()
    with wave.open(buffer, "wb") as exported:
        exported.setnchannels(1)
        exported.setsampwidth(2)
        exported.setframerate(audio_rate)
        exported.writeframes(output.tobytes())
    return buffer.getvalue()
