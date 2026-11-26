from dataclasses import dataclass
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage

from .errors import EvidenceError, FrameCueError
from .geometry import Box, Interval, Point, integer, runs
from .raster import encode_png
from .results import Result, line, rectangle, scalar, trace
from .signal import Profile, average_axis, dc_removed, median_axis, one_dim_peaks, robust_location


@dataclass(frozen=True)
class Divider:
    x: int
    contrast: float
    support: float
    matte: float = 0.0

    def dump(self):
        return {
            "x": self.x,
            "contrast": scalar(self.contrast),
            "support": scalar(self.support),
            "matte": scalar(self.matte),
        }


@dataclass(frozen=True)
class Gate:
    number: int
    region: Box
    left: Divider
    right: Divider
    expected: float

    @property
    def width_error(self):
        return (self.right.x - self.left.x) - self.expected

    def dump(self):
        return {
            "number": self.number,
            "box": self.region.dump(),
            "left": self.left.dump(),
            "right": self.right.dump(),
            "width_error": scalar(self.width_error, 2),
        }


def _gate_window(picture, scan, options):
    source = scan.region("picture", keep_vertical=True, minimum=(24, 12))
    top = options.integer("gate_top", source.y + max(1, source.height // 25), 0, picture.height - 4)
    bottom = options.integer("gate_bottom", source.bottom - max(1, source.height // 25), top + 4, picture.height)
    return Box(source.x, top, source.width, bottom - top)


def _matte_columns(cropped):
    transparent = cropped.valid
    levels = cropped.gray[transparent]
    if levels.size < 12:
        zeros = np.zeros(cropped.width, dtype=float)
        return zeros, zeros
    low_tone = float(np.percentile(levels, 38))
    matte_limit = float(np.clip(.66 * low_tone, .025, .16))
    matte = (cropped.gray <= matte_limit) & transparent
    coverage = np.sum(transparent, axis=0)
    concentration = np.divide(
        np.sum(matte, axis=0),
        coverage,
        out=np.zeros(cropped.width, dtype=float),
        where=coverage > 0,
    )
    # Straight dividers usually carry matte evidence beyond the center of the image.
    sections = np.array_split(matte, min(6, cropped.height), axis=0)
    contrast = np.stack([np.mean(section, axis=0) for section in sections])
    split = np.sort(contrast, axis=0)
    persistence = np.mean(split[1:-1], axis=0) if len(sections) > 3 else concentration
    concentration = ndimage.gaussian_filter1d(concentration, 1, mode="nearest")
    persistence = ndimage.gaussian_filter1d(persistence, .8, mode="nearest")
    return concentration, persistence


def divider_candidates(picture, region, expected, floor):
    cropped = picture.crop(region)
    levels, support = median_axis(cropped.gray, cropped.valid, fraction=.6)
    softened = ndimage.gaussian_filter1d(levels, sigma=1.25, mode="nearest")
    interval = max(9, min(33, int(expected * 0.31) | 1))
    valley = -dc_removed(softened, interval)
    matte, persistence = _matte_columns(cropped)
    contrast = .46 * valley + .32 * dc_removed(matte, interval) + .22 * dc_removed(persistence, interval)
    positions = one_dim_peaks(contrast, floor, separation=max(4, int(expected * .29)), support=support)
    valid_fraction = cropped.valid.mean(axis=0)
    dividers = tuple(
        Divider(region.x + x, float(contrast[x]), float(valid_fraction[x]), float(matte[x]))
        for x in positions if 3 <= x < region.width - 3
    )
    return dividers, Profile(region.x, levels, support), Profile(region.x, contrast, support)


def _pick_gate_dividers(candidates, expected, tolerance, region):
    if len(candidates) < 2:
        return []
    windows = []
    for i, first in enumerate(candidates[:-1]):
        for second in candidates[i + 1:]:
            gap = second.x - first.x
            if gap > expected * (1 + tolerance):
                break
            if gap < expected * (1 - tolerance):
                continue
            offset = abs(gap - expected) / expected
            strength = min(first.contrast, second.contrast) + .5 * (first.contrast + second.contrast)
            matte = min(first.matte, second.matte)
            windows.append((float(strength + .24 * matte - .44 * offset), first, second))
    chosen = []
    for score, left, right in sorted(windows, key=lambda item: (-item[0], item[1].x)):
        claimed = Interval(left.x, right.x)
        if any(claimed.intersect(Interval(a.x, b.x)).length > 4 for a, b in chosen):
            continue
        if region.x <= left.x < right.x < region.right:
            chosen.append((left, right))
    return sorted(chosen, key=lambda item: item[0].x)


def locate_gates(picture, scan, options):
    region = _gate_window(picture, scan, options)
    expected = options.number("frame_pitch", max(24, picture.width / 8.5), 24, picture.width * 2)
    tolerance = options.number("tolerance", .26, .08, .48)
    floor = options.number("divider_floor", .025, .005, .4)
    margin = options.integer("margin", 5, 0, max(0, int(expected * .25)))
    candidates, profile, contrast = divider_candidates(picture, region, expected, floor)
    pairs = _pick_gate_dividers(candidates, expected, tolerance, region)
    gates = []
    for i, (left, right) in enumerate(pairs, start=1):
        width = right.x - left.x - 2 * margin
        if width <= 4:
            continue
        box = Box(left.x + margin, region.y, width, region.height)
        gates.append(Gate(i, box, left, right, expected))
    return region, gates, candidates, profile, contrast


def select_gate(gates, frame=None, point=None):
    if frame is not None:
        for gate in gates:
            if gate.number == frame:
                return gate
        raise EvidenceError("This gate number is absent from the current inspection.")
    if point is not None:
        for gate in gates:
            if gate.region.contains(point.x, point.y):
                return gate
        raise EvidenceError("Click inside a measured gate.")
    if not gates:
        raise EvidenceError("No gate can be extracted from this area.")
    return gates[0]


def analyze_frames(picture, scan, options):
    working, gates, candidates, profile, contrast = locate_gates(picture, scan, options)
    result = Result("frames", "Picture gate survey", scan.inspection)
    result.metric("Measured gates", len(gates), tone="mint")
    result.metric("Divider candidates", len(candidates))
    center, spread = robust_location([gate.region.width for gate in gates])
    result.metric("Median gate width", scalar(center, 2), "px")
    result.metric("Width spread", scalar(spread, 2), "px")
    result.traces.append(trace("Gate-band luma", profile.points(), "mint", "luma"))
    result.traces.append(trace("Divider contrast", contrast.points(), "amber", "luma"))
    result.payload = {
        "gates": [gate.dump() for gate in gates],
        "divider_candidates": [candidate.dump() for candidate in candidates],
        "gate_band": working.dump(),
    }
    result.overlays.append(rectangle(working, "picture band", "ghost"))
    for candidate in candidates:
        points = [(candidate.x, working.y), (candidate.x, working.bottom)]
        result.overlays.append(line(points, "", "ghost"))
    for gate in gates:
        number = gate.number
        result.overlays.append(rectangle(gate.region, f"G{number:02d}"))
        pixels = picture.values(gate.region)
        result.rows.append({
            "Gate": number,
            "Start x": gate.region.x,
            "End x": gate.region.right - 1,
            "Width": gate.region.width,
            "Mean luma": scalar(np.mean(pixels)) if len(pixels) else None,
            "Pitch error": scalar(gate.width_error, 2),
        })
    if not gates:
        result.note("No neighboring divider pair matches the current image pitch.", "warn")
    return result


def render_gate(picture, gate, view="original"):
    image = picture.as_image(gate.region)
    if view == "negative":
        alpha = image.getchannel("A")
        image = ImageOps.invert(image.convert("RGB")).convert("RGBA")
        image.putalpha(alpha)
    elif view != "original":
        raise FrameCueError("The gate image can be extracted as original or negative.")
    return image


def gate_png(picture, gate, view="original"):
    return encode_png(render_gate(picture, gate, view))


def contact_sheet(picture, gates, columns=4, image_width=240):
    if not gates:
        raise EvidenceError("No supported gates to place on a contact sheet.")
    columns = min(columns, len(gates))
    thumbs = []
    for gate in gates:
        proof = render_gate(picture, gate)
        scale = min(image_width / proof.width, 280 / proof.height, 1.0)
        size = (max(1, round(proof.width * scale)), max(1, round(proof.height * scale)))
        thumbs.append(proof.resize(size, Image.Resampling.LANCZOS))
    inner_height = max(thumb.height for thumb in thumbs) + 38
    inner_width = max(thumb.width for thumb in thumbs) + 22
    total_rows = (len(thumbs) + columns - 1) // columns
    sheet = Image.new("RGBA", (columns * inner_width + 22, total_rows * inner_height + 34), "#121921")
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 8), "FRAMECUE  /  PICTURE GATES", fill="#d0ddd8")
    for index, (thumb, gate) in enumerate(zip(thumbs, gates)):
        x = 12 + (index % columns) * inner_width
        y = 28 + (index // columns) * inner_height
        sheet.alpha_composite(thumb, (x, y))
        draw.text((x, y + thumb.height + 6), f"G{gate.number:02d} / x {gate.region.x}..{gate.region.right - 1}", fill="#b8e9d6")
    return encode_png(sheet)
