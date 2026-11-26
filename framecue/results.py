from dataclasses import dataclass, field

import numpy as np

from .geometry import Box, Point


def scalar(value, digits=5):
    if value is None or not np.isfinite(value):
        return None
    return round(float(value), digits)


def primitive(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (Box, Point)):
        return value.dump()
    if isinstance(value, dict):
        return {key: primitive(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [primitive(item) for item in value]
    return value


def rectangle(box, label, tone="mint"):
    return {"kind": "rect", "box": box.dump(), "label": label, "tone": tone}


def dot(x, y, label="", tone="mint"):
    return {"kind": "point", "x": scalar(x, 4), "y": scalar(y, 4), "label": label, "tone": tone}


def line(points, label="", tone="mint"):
    return {"kind": "line", "points": [[scalar(x, 4), scalar(y, 4)] for x, y in points], "label": label, "tone": tone}


def trace(title, points, tone="mint", unit="", y_format=None):
    out = {"title": title, "points": points, "tone": tone, "unit": unit}
    if y_format:
        out["format"] = y_format
    return out


@dataclass
class Result:
    key: str
    heading: str
    box: Box
    metrics: list = field(default_factory=list)
    rows: list = field(default_factory=list)
    traces: list = field(default_factory=list)
    overlays: list = field(default_factory=list)
    notices: list = field(default_factory=list)
    payload: dict = field(default_factory=dict)

    def metric(self, label, value, unit="", tone=""):
        self.metrics.append({"label": label, "value": primitive(value), "unit": unit, "tone": tone})

    def note(self, message, tone="info"):
        self.notices.append({"message": message, "tone": tone})

    def dump(self):
        return primitive({
            "tool": self.key,
            "heading": self.heading,
            "box": self.box.dump(),
            "metrics": self.metrics,
            "rows": self.rows,
            "traces": self.traces,
            "overlays": self.overlays,
            "notices": self.notices,
            "payload": self.payload,
        })
