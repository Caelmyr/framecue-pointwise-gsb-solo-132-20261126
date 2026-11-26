import hashlib
import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from scipy import ndimage

from .errors import EvidenceError, FrameCueError
from .geometry import Box, Point, centered_box

MAX_BYTES = 32 * 1024 * 1024
MAX_PIXELS = 12_000_000
MAX_SIDE = 8192
PERMITTED = {"PNG", "JPEG", "TIFF", "WEBP"}
LUMA = np.asarray([0.2126, 0.7152, 0.0722], dtype=np.float32) / 255


@dataclass(frozen=True)
class ImageInfo:
    width: int
    height: int
    format: str
    source_mode: str


@dataclass(frozen=True)
class Raster:
    rgba: np.ndarray
    gray: np.ndarray
    valid: np.ndarray

    @classmethod
    def from_image(cls, image):
        pixels = np.asarray(image.convert("RGBA"), dtype=np.uint8)
        gray = np.sum(pixels[..., :3] * LUMA, axis=-1, dtype=np.float32)
        valid = pixels[..., 3] >= 250
        for array in (pixels, gray, valid):
            array.setflags(write=False)
        return cls(pixels, gray, valid)

    @property
    def width(self):
        return self.gray.shape[1]

    @property
    def height(self):
        return self.gray.shape[0]

    @property
    def bounds(self):
        return Box.full(self.width, self.height)

    def values(self, box):
        return self.gray[box.slices][self.valid[box.slices]]

    def crop(self, box):
        return Raster(self.rgba[box.slices], self.gray[box.slices], self.valid[box.slices])

    def as_image(self, box=None):
        pixels = self.rgba if box is None else self.rgba[box.slices]
        return Image.fromarray(pixels)

    def point_sample(self, point, radius=0):
        box = centered_box(point, 2 * radius + 1).intersect(self.bounds)
        values = self.values(box)
        x = int(np.clip(round(point.x), 0, self.width - 1))
        y = int(np.clip(round(point.y), 0, self.height - 1))
        transparent = not bool(self.valid[y, x])
        rgba = self.rgba[y, x].tolist()
        return {
            "point": Point(x, y).dump(),
            "pixel": None if transparent else rgba,
            "luma": None if transparent else round(float(self.gray[y, x]), 6),
            "window": box.dump(),
            "support": int(values.size),
            "mean": round(float(np.mean(values)), 6) if values.size else None,
            "std": round(float(np.std(values)), 6) if values.size else None,
        }

    def sample_linear(self, x, y):
        xs = np.asarray(x, dtype=float)
        ys = np.asarray(y, dtype=float)
        if xs.shape != ys.shape:
            raise ValueError("Sample coordinate arrays must have the same shape.")
        inside = (xs >= 0) & (xs <= self.width - 1) & (ys >= 0) & (ys <= self.height - 1)
        safe_x = np.where(inside, xs, 0)
        safe_y = np.where(inside, ys, 0)
        coords = np.stack([safe_y, safe_x])
        value = ndimage.map_coordinates(self.gray, coords, order=1, mode="nearest", prefilter=False)
        left = np.floor(safe_x).astype(int)
        top = np.floor(safe_y).astype(int)
        right = np.ceil(safe_x).astype(int)
        bottom = np.ceil(safe_y).astype(int)
        supported = inside & self.valid[top, left] & self.valid[top, right]
        supported &= self.valid[bottom, left] & self.valid[bottom, right]
        return value, supported


def image_digest(raw_bytes):
    return hashlib.sha256(raw_bytes).hexdigest()


def _check_description(image):
    fmt = image.format
    width, height = image.size
    if fmt not in PERMITTED:
        raise FrameCueError("Use a PNG, JPEG, TIFF, or WebP original.")
    if getattr(image, "n_frames", 1) != 1:
        raise FrameCueError("Select one raster page or frame per original.")
    if min(width, height) < 16:
        raise FrameCueError("An original must be at least 16 × 16 pixels.")
    if max(width, height) > MAX_SIDE or width * height > MAX_PIXELS:
        raise FrameCueError("The original exceeds the 8192-pixel side or 12-megapixel limit.", 413)


def _to_rgba(image):
    if image.mode.startswith("I;16") or image.mode == "I":
        pixels = np.asarray(image, dtype=np.float32)
        upper = 65535.0 if image.mode.startswith("I;16") or np.max(pixels) > 255 else 255.0
        scaled = np.rint(np.clip(pixels, 0, upper) * (255 / upper)).astype(np.uint8)
        return Image.fromarray(scaled).convert("RGBA")
    if image.mode == "F":
        raise FrameCueError("Floating point input needs conversion to an 8-bit or 16-bit raster.")
    return image.convert("RGBA")


def decode_image(raw_bytes):
    if not raw_bytes:
        raise FrameCueError("Select an original image file.")
    if len(raw_bytes) > MAX_BYTES:
        raise FrameCueError("Originals up to 32 MiB can be imported.", 413)
    try:
        with Image.open(io.BytesIO(raw_bytes)) as image:
            _check_description(image)
            fmt = image.format
            mode = image.mode
            oriented = ImageOps.exif_transpose(image)
            oriented.load()
            rgba = _to_rgba(oriented)
    except (UnidentifiedImageError, OSError, CacheError) as err:
        raise FrameCueError("The original could not be decoded.") from err
    except Image.DecompressionBombError as err:
        raise FrameCueError("The original exceeds the raster capacity.", 413) from err
    width, height = rgba.size
    return rgba, ImageInfo(width, height, fmt, mode)


class CacheError(Exception):
    """A generated image could not be opened from its cache."""


def encode_png(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", compress_level=5)
    return buffer.getvalue()


def read_normalized(path):
    try:
        with Image.open(path) as image:
            image.load()
            return Raster.from_image(image)
    except (UnidentifiedImageError, OSError) as err:
        raise CacheError("Stored raster could not be loaded.") from err


def display_original(picture, tone, orientation, scale):
    if orientation not in {"normal", "flip", "mirror", "rotate"}:
        raise FrameCueError("Choose a supported inspection orientation.")
    if tone not in {"original", "negative", "luma", "proof"}:
        raise FrameCueError("Choose a supported inspection view.")
    image = picture.as_image()
    if tone == "negative":
        alpha = image.getchannel("A")
        image = ImageOps.invert(image.convert("RGB")).convert("RGBA")
        image.putalpha(alpha)
    elif tone == "luma":
        gray = Image.fromarray(np.rint(picture.gray * 255).astype(np.uint8))
        image = Image.merge("RGBA", (gray, gray, gray, image.getchannel("A")))
    elif tone == "proof":
        transparency = image.getchannel("A")
        rgb = ImageOps.autocontrast(image.convert("RGB"), cutoff=(1, 1), mask=transparency)
        image = rgb.convert("RGBA")
        image.putalpha(transparency)
    transpose = {
        "flip": Image.Transpose.FLIP_TOP_BOTTOM,
        "mirror": Image.Transpose.FLIP_LEFT_RIGHT,
        "rotate": Image.Transpose.ROTATE_180,
    }
    if orientation in transpose:
        image = image.transpose(transpose[orientation])
    if scale < 1:
        size = tuple(max(1, int(round(side * scale))) for side in image.size)
        image = image.resize(size, Image.Resampling.LANCZOS)
    return image


def window_values(picture, box, min_count=8, label="Selected area"):
    values = picture.values(box)
    if len(values) < min_count:
        raise EvidenceError(f"{label} has insufficient opaque original pixels.")
    return values
