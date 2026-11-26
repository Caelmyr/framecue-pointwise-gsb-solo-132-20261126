from dataclasses import dataclass

from .errors import EvidenceError, FrameCueError
from .geometry import Box, Point, integer, number

SCHEMA_VERSION = 1


@dataclass(frozen=True)
class ScanZones:
    original: Box
    inspection: Box
    upper_rail: Box
    lower_rail: Box
    picture: Box
    sound: Box
    edge_mark: Box
    upper_edge: Box
    lower_edge: Box

    def dump(self):
        return {
            "upper_rail": self.upper_rail.dump(),
            "lower_rail": self.lower_rail.dump(),
            "picture": self.picture.dump(),
            "sound": self.sound.dump(),
            "edge_mark": self.edge_mark.dump(),
            "upper_edge": self.upper_edge.dump(),
            "lower_edge": self.lower_edge.dump(),
        }

    @classmethod
    def define(cls, width, height, inspection=None, zones=None):
        original = Box.full(width, height)
        inspection = inspection or original
        zones = zones or {}
        if not isinstance(zones, dict):
            raise FrameCueError("Scan bands must be original-coordinate boxes.")

        def box(key, fraction_0, fraction_1):
            if key in zones:
                return Box.parse(zones[key], width, height, key.replace("_", " "))
            y0 = int(round(height * fraction_0))
            y1 = int(round(height * fraction_1))
            return Box(0, y0, width, max(1, y1 - y0))

        return cls(
            original=original,
            inspection=inspection,
            upper_rail=box("upper_rail", 0.054, 0.113),
            lower_rail=box("lower_rail", 0.878, 0.941),
            picture=box("picture", 0.145, 0.751),
            sound=box("sound", 0.763, 0.863),
            edge_mark=box("edge_mark", 0.105, 0.151),
            upper_edge=box("upper_edge", 0.008, 0.059),
            lower_edge=box("lower_edge", 0.941, 0.994),
        )

    def region(self, key, keep_vertical=False, minimum=(1, 1)):
        value = getattr(self, key)
        selection = (
            Box(self.inspection.x, 0, self.inspection.width, self.original.height)
            if keep_vertical else self.inspection
        )
        return value.intersect(selection).require_size(*minimum, label=key.replace("_", " ").capitalize())


class Options:
    def __init__(self, raw):
        self.raw = raw if raw is not None else {}
        if not isinstance(self.raw, dict):
            raise FrameCueError("Tool settings must be an object.")

    def number(self, key, default, low=None, high=None):
        return number(self.raw.get(key, default), key.replace("_", " ").capitalize(), low, high)

    def integer(self, key, default, low=None, high=None):
        return integer(self.raw.get(key, default), key.replace("_", " ").capitalize(), low, high)

    def choice(self, key, default, choices):
        value = self.raw.get(key, default)
        if value not in choices:
            raise FrameCueError(f"Choose a valid {key.replace('_', ' ')}.")
        return value

    def flag(self, key, default=False):
        value = self.raw.get(key, default)
        if isinstance(value, bool):
            return value
        raise FrameCueError(f"{key.replace('_', ' ').capitalize()} must be on or off.")

    def point(self, key, picture, default=None):
        value = self.raw.get(key, default)
        if value is None:
            raise EvidenceError(f"Set the {key.replace('_', ' ')} on the original.")
        return Point.parse(value, picture.width, picture.height, key.replace("_", " ").capitalize())

    def two_points(self, picture, default_start=None, default_end=None, minimum=8):
        start = self.point("start", picture, default_start)
        end = self.point("end", picture, default_end)
        if start.distance(end) < minimum:
            raise EvidenceError(f"The line needs to span at least {minimum} original pixels.")
        return start, end
