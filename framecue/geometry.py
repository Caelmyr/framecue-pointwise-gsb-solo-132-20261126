from dataclasses import dataclass
from math import ceil, floor, hypot, isfinite

import numpy as np

from .errors import EvidenceError, FrameCueError


def number(value, label, low=None, high=None):
    if isinstance(value, bool):
        raise FrameCueError(f"{label} must be a number.")
    try:
        result = float(value)
    except (TypeError, ValueError) as err:
        raise FrameCueError(f"{label} must be a number.") from err
    if not isfinite(result):
        raise FrameCueError(f"{label} must be finite.")
    if low is not None and result < low:
        raise FrameCueError(f"{label} must be at least {low}.")
    if high is not None and result > high:
        raise FrameCueError(f"{label} must be at most {high}.")
    return result


def integer(value, label, low=None, high=None):
    result = number(value, label, low, high)
    if result != int(result):
        raise FrameCueError(f"{label} must be a whole number.")
    return int(result)


@dataclass(frozen=True)
class Point:
    x: float
    y: float

    @classmethod
    def parse(cls, value, width, height, name="Point"):
        if not isinstance(value, dict):
            raise FrameCueError(f"{name} needs original x and y coordinates.")
        return cls(
            number(value.get("x"), f"{name} x", 0, width - 1),
            number(value.get("y"), f"{name} y", 0, height - 1),
        )

    def distance(self, other):
        return hypot(self.x - other.x, self.y - other.y)

    def moved(self, x=0, y=0):
        return Point(self.x + x, self.y + y)

    def dump(self):
        return {"x": round(float(self.x), 4), "y": round(float(self.y), 4)}


@dataclass(frozen=True)
class Box:
    x: int
    y: int
    width: int
    height: int

    @classmethod
    def full(cls, width, height):
        return cls(0, 0, width, height)

    @classmethod
    def parse(cls, value, width, height, name="Inspection box"):
        if value is None:
            return cls.full(width, height)
        if not isinstance(value, dict):
            raise FrameCueError(f"{name} must include x, y, width, and height.")
        x = integer(value.get("x"), f"{name} x", 0, width - 1)
        y = integer(value.get("y"), f"{name} y", 0, height - 1)
        w = integer(value.get("width"), f"{name} width", 1, width - x)
        h = integer(value.get("height"), f"{name} height", 1, height - y)
        return cls(x, y, w, h)

    @classmethod
    def between(cls, x0, y0, x1, y1):
        left = floor(min(x0, x1))
        top = floor(min(y0, y1))
        right = ceil(max(x0, x1))
        bottom = ceil(max(y0, y1))
        return cls(left, top, max(0, right - left), max(0, bottom - top))

    @property
    def right(self):
        return self.x + self.width

    @property
    def bottom(self):
        return self.y + self.height

    @property
    def area(self):
        return max(0, self.width) * max(0, self.height)

    @property
    def center(self):
        return Point(self.x + (self.width - 1) / 2, self.y + (self.height - 1) / 2)

    @property
    def slices(self):
        return slice(self.y, self.bottom), slice(self.x, self.right)

    def dump(self):
        return {"x": int(self.x), "y": int(self.y), "width": int(self.width), "height": int(self.height)}

    def intersect(self, other):
        left = max(self.x, other.x)
        top = max(self.y, other.y)
        right = min(self.right, other.right)
        bottom = min(self.bottom, other.bottom)
        return Box(left, top, max(0, right - left), max(0, bottom - top))

    def union(self, other):
        if not self.area:
            return other
        if not other.area:
            return self
        left = min(self.x, other.x)
        top = min(self.y, other.y)
        return Box(left, top, max(self.right, other.right) - left, max(self.bottom, other.bottom) - top)

    def contains(self, x, y):
        return self.x <= x < self.right and self.y <= y < self.bottom

    def translated(self, dx, dy):
        return Box(self.x + dx, self.y + dy, self.width, self.height)

    def inset(self, along, across=None):
        across = along if across is None else across
        return Box(self.x + along, self.y + across, max(0, self.width - 2 * along), max(0, self.height - 2 * across))

    def pad(self, along, across=None):
        across = along if across is None else across
        return self.inset(-along, -across)

    def require_size(self, width=1, height=1, label="Inspection box"):
        if self.width < width or self.height < height:
            raise EvidenceError(f"{label} needs at least {width} × {height} original pixels.")
        return self

    def clamp_to(self, width, height):
        return self.intersect(Box.full(width, height))

    def overlap_fraction(self, other):
        area = self.intersect(other).area
        return area / self.area if self.area else 0.0


@dataclass(frozen=True)
class Interval:
    start: int
    stop: int

    @property
    def length(self):
        return max(0, self.stop - self.start)

    @property
    def midpoint(self):
        return (self.start + self.stop - 1) / 2

    @property
    def selection(self):
        return slice(self.start, self.stop)

    def shifted(self, amount):
        return Interval(self.start + amount, self.stop + amount)

    def intersect(self, other):
        start = max(self.start, other.start)
        stop = max(start, min(self.stop, other.stop))
        return Interval(start, stop)

    def dump(self):
        return {"start": int(self.start), "stop": int(self.stop)}


def runs(mask, offset=0):
    changes = np.flatnonzero(np.diff(np.asarray(mask, dtype=np.int8), prepend=0, append=0))
    return tuple(Interval(int(a) + offset, int(b) + offset) for a, b in zip(changes[::2], changes[1::2]))


def evenly_spaced(start, stop, maximum):
    length = max(0, stop - start)
    if length <= maximum:
        return np.arange(start, stop, dtype=np.int32)
    return np.rint(np.linspace(start, stop - 1, num=maximum)).astype(np.int32)


def centered_box(point, width, height=None):
    height = width if height is None else height
    x = int(round(point.x - (width - 1) / 2))
    y = int(round(point.y - (height - 1) / 2))
    return Box(x, y, width, height)


def pixel_index(value, lower, upper):
    return int(np.clip(round(float(value)), lower, upper - 1))


def parse_span(value, limit, label):
    if not isinstance(value, dict):
        raise FrameCueError(f"{label} must specify a start and stop.")
    start = integer(value.get("start"), f"{label} start", 0, limit - 1)
    stop = integer(value.get("stop"), f"{label} stop", start + 1, limit)
    return Interval(start, stop)
