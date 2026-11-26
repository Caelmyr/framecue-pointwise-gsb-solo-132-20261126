from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from .errors import EvidenceError
from .geometry import Box, Point, centered_box
from .raster import encode_png
from .results import Result, dot, rectangle, scalar, trace
from .signal import histogram, robust_location


@dataclass(frozen=True)
class Loupe:
    original: Point
    box: Box
    rgba: np.ndarray
    luma: np.ndarray
    valid: np.ndarray
    unit: int
    labels: bool

    @property
    def target(self):
        return int(round(self.original.x)) - self.box.x, int(round(self.original.y)) - self.box.y

    @property
    def raster(self):
        return Image.fromarray(self.rgba)

    def sample(self, x, y):
        active = bool(self.valid[y, x])
        rgba = self.rgba[y, x].tolist()
        return {
            "x": self.box.x + x,
            "y": self.box.y + y,
            "rgba": rgba,
            "luma": scalar(self.luma[y, x], 6) if active else None,
            "valid": active,
        }


def read_loupe(picture, scan, options):
    area = scan.inspection
    point = options.point("probe", picture, area.center.dump())
    size = options.integer("radius", 7, 1, 13)
    unit = options.integer("magnification", 22, 8, 58)
    fixed = options.choice("cell_labels", "auto", ("auto", "on", "off"))
    bounds = centered_box(point, 2 * size + 1).intersect(picture.bounds)
    if not bounds.area:
        raise EvidenceError("Place the loupe over a source pixel.")
    settings = fixed == "on" or fixed == "auto" and unit >= 20 and bounds.area <= 289
    window = picture.crop(bounds)
    return Loupe(point, bounds, window.rgba, window.gray, window.valid, unit, settings)


def _color_at(piece, x, y, proof):
    width = piece.box.width
    if not piece.valid[y, x]:
        return "·"
    if width > 15 and proof != "luma":
        return ""
    if proof == "alpha":
        return str(int(piece.rgba[y, x, 3]))
    if proof == "luma":
        return str(int(round(piece.luma[y, x] * 255)))
    if proof == "red":
        return str(int(piece.rgba[y, x, 0]))
    if proof == "green":
        return str(int(piece.rgba[y, x, 1]))
    return str(int(piece.rgba[y, x, 2]))


def _background(w, h):
    result = Image.new("RGBA", (w + 48, h + 58), "#151e27")
    fade = ImageDraw.Draw(result)
    block = 12
    for y in range(0, h, block):
        for x in range(0, w, block):
            tint = "#25313a" if (x // block + y // block) % 2 else "#353e47"
            fade.rectangle((27 + x, 33 + y, 27 + min(w - 1, x + block - 1), 33 + min(h - 1, y + block - 1)), fill=tint)
    return result


def loupe_png(picture, scan, options):
    piece = read_loupe(picture, scan, options)
    unit = piece.unit
    size = piece.box.width * unit, piece.box.height * unit
    plate = _background(*size)
    raw = piece.raster.resize(size, Image.Resampling.NEAREST)
    plate.alpha_composite(raw, (27, 33))
    draw = ImageDraw.Draw(plate)
    grid = "#829095"
    for x in range(piece.box.width + 1):
        left = 27 + unit * x
        draw.line((left, 33, left, 33 + size[1]), fill=grid)
        if x < piece.box.width and (piece.box.width < 15 or x % 2 == 0):
            draw.text((left + 2, 17), str(piece.box.x + x), fill="#a6beb5")
    for y in range(piece.box.height + 1):
        top = 33 + unit * y
        draw.line((27, top, 27 + size[0], top), fill=grid)
        if y < piece.box.height and (piece.box.height < 15 or y % 2 == 0):
            draw.text((3, top + 3), str(piece.box.y + y), fill="#a6beb5")
    proof = options.choice("label_channel", "luma", ("luma", "red", "green", "blue", "alpha"))
    if piece.labels:
        for y in range(piece.box.height):
            for x in range(piece.box.width):
                fill = "#ffffff" if piece.luma[y, x] < .50 else "#202622"
                location = 28 + unit * x, 35 + unit * y
                draw.text(location, _color_at(piece, x, y, proof), fill=fill)
    x, y = piece.target
    draw.rectangle((27 + unit * x, 33 + unit * y, 27 + unit * (x + 1), 33 + unit * (y + 1)), outline="#bdf1d6", width=2)
    note = f"{piece.box.width}×{piece.box.height} original pixels; cell labels {proof}"
    draw.text((27, 40 + size[1]), note, fill="#a6beb5")
    return encode_png(plate)


def _pixel_stats(window):
    readings = window.luma[window.valid]
    if not readings.size:
        return None, None, 0, 0
    level, variability = robust_location(readings)
    channels = window.rgba[:, :, :3][window.valid]
    clipped_dark = np.sum(np.any(channels <= 1, axis=1))
    clipped_light = np.sum(np.any(channels >= 254, axis=1))
    return level, variability, int(clipped_dark), int(clipped_light)


def _flat_readouts(window):
    out = []
    for y in range(window.box.height):
        for x in range(window.box.width):
            sample = window.sample(x, y)
            r, g, b, a = sample["rgba"]
            out.append({
                "x": sample["x"],
                "y": sample["y"],
                "R": r,
                "G": g,
                "B": b,
                "A": a,
                "Luma": sample["luma"],
            })
    return out


def analyze_loupe(picture, scan, options):
    window = read_loupe(picture, scan, options)
    result = Result("loupe", "Original pixel loupe", scan.inspection)
    x, y = window.target
    center = window.sample(x, y)
    middle, dispersion, dark, light = _pixel_stats(window)
    result.metric("Center luma", center["luma"], tone="mint")
    result.metric("Median luma", scalar(middle, 5))
    result.metric("Luma spread", scalar(dispersion, 5))
    result.metric("Shadow clips", dark)
    result.metric("Highlight clips", light, tone="amber" if light else "")
    result.metric("Opaque pixels", int(np.sum(window.valid)))
    if np.any(window.valid):
        result.traces.append(trace("Local luma distribution", histogram(window.luma[window.valid], bins=25), "mint", "pixels"))
    result.rows = _flat_readouts(window)
    result.overlays.extend([rectangle(window.box, "loupe", "mint"), dot(window.original.x, window.original.y, "", "amber")])
    result.payload = {
        "center": center,
        "box": window.box.dump(),
        "magnification": window.unit,
        "clipped_dark": dark,
        "clipped_light": light,
    }
    return result
