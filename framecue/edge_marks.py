from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .errors import EvidenceError
from .geometry import Box, Interval, runs
from .results import Result, dot, line, rectangle, scalar, trace
from .signal import Profile, median_axis, robust_location


@dataclass(frozen=True)
class Impression:
    span: Interval
    depth: float
    ink_width: float
    support: float

    def dump(self):
        return {
            "start": self.span.start,
            "stop": self.span.stop,
            "depth": scalar(self.depth, 5),
            "ink_width": scalar(self.ink_width, 4),
            "support": scalar(self.support, 4),
        }


def _mark_signal(picture, band, polarity, scale):
    cropped = picture.crop(band)
    profile, support = median_axis(cropped.gray, cropped.valid, fraction=.78)
    fill = profile.copy()
    usable = np.flatnonzero(support)
    if len(usable) < 12:
        raise EvidenceError("The edge-mark band has insufficient opaque pixels.")
    if len(usable) < len(fill):
        fill = np.interp(np.arange(len(fill)), usable, profile[usable])
    trend = ndimage.percentile_filter(fill, 72 if polarity == "dark" else 28, size=scale, mode="nearest")
    departure = trend - profile if polarity == "dark" else profile - trend
    return departure, support, profile


def _mark_impressions(values, support, band, floor, minimum):
    mask = (values >= floor) & support
    out = []
    for interval in runs(mask):
        if interval.length < minimum:
            continue
        segment = values[interval.selection]
        depth = np.max(segment)
        equivalent = np.sum(segment) / depth
        local = interval.shifted(band.x)
        proof = float(np.mean(support[max(0, interval.start - 3):interval.stop + 3]))
        out.append(Impression(local, float(depth), float(equivalent), proof))
    return tuple(out)


def _arrange_groups(impressions, gap):
    if not impressions:
        return ()
    groups = [[impressions[0]]]
    for item in impressions[1:]:
        if item.span.start - groups[-1][-1].span.stop <= gap:
            groups[-1].append(item)
        else:
            groups.append([item])
    return groups


def _group_descriptor(group):
    first, last = group[0].span.start, group[-1].span.stop
    gaps = [
        group[i].span.start - group[i - 1].span.stop
        for i in range(1, len(group))
    ]
    median_gap, _ = robust_location(gaps)
    score = sum(item.depth * item.ink_width for item in group)
    sequence = [
        {"width": item.span.length, "gap": gaps[i - 1] if i else 0}
        for i, item in enumerate(group)
    ]
    return {
        "start": first,
        "stop": last,
        "bars": len(group),
        "mean_gap": scalar(median_gap, 4),
        "signal": scalar(score, 5),
        "sequence": sequence,
        "evidence": [item.dump() for item in group],
    }


def analyze_edge_marks(picture, scan, options):
    source = scan.region("edge_mark", keep_vertical=True, minimum=(16, 3))
    floor = options.number("depth", .031, .005, .5)
    polarity = options.choice("polarity", "dark", ("dark", "light"))
    min_width = options.integer("min_width", 1, 1, 30)
    max_gap = options.integer("group_gap", 8, 1, 120)
    background = options.integer("background", 19, 5, 101) | 1
    departure, supported, light = _mark_signal(picture, source, polarity, background)
    impressions = _mark_impressions(departure, supported, source, floor, min_width)
    groups = _arrange_groups(impressions, max_gap)
    result = Result("marks", "Edge print reader", scan.inspection)
    result.metric("Mark groups", len(groups), tone="mint")
    result.metric("Impressions", len(impressions))
    result.metric("Band coverage", scalar(np.mean(supported) * 100, 2), "%")
    result.traces.append(trace("Side-band luma", Profile(source.x, light, supported).points(), "amber", "luma"))
    result.traces.append(trace("Impression depth", Profile(source.x, departure, supported).points(), "mint", "luma"))
    result.overlays.append(rectangle(source, "edge print", "ghost"))
    description = []
    for number, group in enumerate(groups, start=1):
        info = _group_descriptor(group)
        description.append(info)
        box = Box(info["start"], source.y, info["stop"] - info["start"], source.height)
        result.overlays.append(rectangle(box, f"E{number:02d}", "mint"))
        result.rows.append({
            "Group": number,
            "Start x": info["start"],
            "End x": info["stop"] - 1,
            "Bars": info["bars"],
            "Median gap": info["mean_gap"],
            "Signal": info["signal"],
        })
    result.payload = {"groups": description, "band": source.dump()}
    if not groups:
        result.note("No measurable edge print crosses the selected depth.")
    return result
