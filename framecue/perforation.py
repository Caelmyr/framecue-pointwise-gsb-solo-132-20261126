from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .errors import EvidenceError
from .geometry import Box, Interval
from .results import Result, dot, line, rectangle, scalar, trace
from .signal import Profile, average_axis, one_dim_peaks, percentile_window, robust_location


@dataclass(frozen=True)
class Perforation:
    label: str
    x: float
    y: float
    size: int
    box: Box
    fill: float
    brightness: float
    truncated: bool

    def dump(self):
        return {
            "rail": self.label,
            "x": scalar(self.x, 3),
            "y": scalar(self.y, 3),
            "area": self.size,
            "width": self.box.width,
            "height": self.box.height,
            "fill": scalar(self.fill, 3),
            "intensity": scalar(self.brightness, 4),
            "bounds": self.box.dump(),
            "edge": self.truncated,
        }


def _foreground(crop, threshold):
    values = crop.gray[crop.valid]
    if len(values) < 24:
        raise EvidenceError("The selected rail has insufficient original pixels.")
    dark, light = percentile_window(values, 25, 95)
    if light - dark < .025:
        return np.zeros_like(crop.valid), light, dark
    level = dark + threshold * (light - dark)
    return (crop.gray >= level) & crop.valid, level, dark


def find_perforations(picture, region, label, threshold, minimum_area):
    cropped = picture.crop(region)
    components, threshold_level, _ = _foreground(cropped, threshold)
    labelled, count = ndimage.label(components)
    regions = ndimage.find_objects(labelled)
    if count > 20000:
        raise EvidenceError("The selected rail contains too many bright fragments. Narrow the rail or change its threshold.")
    holes = []
    for i, bounds in enumerate(regions, start=1):
        yy, xx = bounds
        selected = labelled[bounds] == i
        area = int(selected.sum())
        w = xx.stop - xx.start
        h = yy.stop - yy.start
        if area < minimum_area or min(w, h) < 2 or w > 3 * region.height:
            continue
        y, x = np.nonzero(selected)
        bounds_original = Box(region.x + xx.start, region.y + yy.start, w, h)
        weights = cropped.gray[bounds][selected] - threshold_level + .01
        xcenter = region.x + xx.start + np.average(x, weights=weights)
        ycenter = region.y + yy.start + np.average(y, weights=weights)
        touches = min(xx.start, yy.start) == 0 or xx.stop == region.width or yy.stop == region.height
        holes.append(Perforation(
            label,
            float(xcenter),
            float(ycenter),
            area,
            bounds_original,
            area / (w * h),
            float(np.mean(cropped.gray[bounds][selected])),
            bool(touches),
        ))
    holes.sort(key=lambda hole: hole.x)
    track, support = average_axis(cropped.gray, cropped.valid)
    return holes, Profile(region.x, track, support), threshold_level


def _pitch_from_centers(holes, expected, tolerance):
    if len(holes) < 2:
        return None, None, [], 0
    center = np.asarray([hole.x for hole in holes])
    intervals = np.diff(center)
    plausible = intervals[(intervals >= expected * (1 - tolerance)) & (intervals <= expected * (1 + tolerance))]
    median, mad = robust_location(plausible)
    rows = []
    missing = 0
    for first, second, dx in zip(holes, holes[1:], intervals):
        multiple = max(1, int(round(dx / expected)))
        per = dx / multiple
        accepted = expected * (1 - tolerance) <= per <= expected * (1 + tolerance)
        classification = "regular" if accepted and multiple == 1 else "gap" if accepted else "irregular"
        if classification == "gap":
            missing += multiple - 1
        rows.append({
            "left": scalar(first.x, 3),
            "right": scalar(second.x, 3),
            "gap": scalar(dx, 4),
            "pitch": scalar(per, 4) if accepted else None,
            "missing": multiple - 1 if accepted else None,
            "status": classification,
        })
    return median, mad, rows, missing


def _pair_correspondence(first, second, tolerance):
    if not first or not second:
        return []
    unmatched = set(range(len(second)))
    pairs = []
    for hole in first:
        if not unmatched:
            break
        index = min(unmatched, key=lambda i: abs(hole.x - second[i].x))
        other = second[index]
        dx = other.x - hole.x
        if abs(dx) <= tolerance:
            unmatched.remove(index)
            pairs.append((hole, other, dx))
    return pairs


def analyze_perforations(picture, scan, options):
    result = Result("perforation", "Transport hole pitch", scan.inspection)
    expected = options.number("nominal_pitch", max(8, picture.width / 32), 4, 1024)
    threshold = options.number("threshold", .49, .1, .95)
    tolerance = options.number("tolerance", .24, .04, .5)
    minimum_area = options.integer("min_area", 16, 4, 10000)
    selection = options.choice("rail", "both", ("upper", "lower", "both"))
    result.payload["nominal_pitch"] = expected
    all_holes = {}
    all_pitch = {}
    for label, key, color in [("upper", "upper_rail", "mint"), ("lower", "lower_rail", "amber")]:
        if selection not in {"both", label}:
            continue
        region = scan.region(key, keep_vertical=True, minimum=(12, 4))
        holes, profile, level = find_perforations(picture, region, label, threshold, minimum_area)
        usable = [hole for hole in holes if not hole.truncated]
        pitch, mad, gaps, missing = _pitch_from_centers(usable, expected, tolerance)
        all_holes[label] = usable
        all_pitch[label] = pitch
        result.traces.append(trace(f"{label.capitalize()} rail intensity", profile.points(), color, "luma"))
        result.metric(f"{label.capitalize()} pitch", scalar(pitch), "px")
        result.metric(f"{label.capitalize()} holes", len(usable))
        result.metric(f"{label.capitalize()} missed slots", missing, tone="amber" if missing else "")
        result.payload[label] = {"holes": [hole.dump() for hole in holes], "gaps": gaps, "threshold": scalar(level), "pitch_mad": scalar(mad)}
        result.rows.extend({
            "Rail": label,
            "Center x": scalar(hole.x, 2),
            "Center y": scalar(hole.y, 2),
            "Area": hole.size,
            "Fill": scalar(hole.fill, 2),
            "Usable": "clipped" if hole.truncated else "yes",
        } for hole in holes)
        result.overlays.append(rectangle(region, f"{label} rail", color))
        result.overlays.extend(
            dot(hole.x, hole.y, f"{label[0].upper()}{index + 1:02d}", color)
            for index, hole in enumerate(holes)
        )
    if selection == "both":
        pairs = _pair_correspondence(all_holes["upper"], all_holes["lower"], expected / 3)
        skew, spread = robust_location([item[2] for item in pairs])
        result.metric("Rail offset", scalar(skew), "px")
        result.payload["rail_pairs"] = [
            {"upper": a.dump(), "lower": b.dump(), "offset": scalar(dx)} for a, b, dx in pairs
        ]
        result.payload["rail_offset_mad"] = scalar(spread)
        if pairs:
            for a, b, _ in pairs:
                result.overlays.append(line([(a.x, a.y), (b.x, b.y)], "", "ghost"))
    if not any(value is not None for value in all_pitch.values()):
        result.note("No consecutive supported holes match the selected nominal pitch.", "warn")
    return result
