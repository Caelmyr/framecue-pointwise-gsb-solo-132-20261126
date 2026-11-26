from dataclasses import dataclass

import numpy as np
from scipy import signal

from .errors import EvidenceError
from .frames import locate_gates, select_gate
from .geometry import Box, Point, centered_box
from .results import Result, dot, line, rectangle, scalar, trace


@dataclass(frozen=True)
class Reference:
    box: Box
    relative_x: float
    relative_y: float
    values: np.ndarray
    contrast: float


@dataclass(frozen=True)
class Match:
    frame: int
    location: Point | None
    expected: Point
    score: float | None
    rival: float | None
    coverage: float

    @property
    def certainty(self):
        if self.score is None or self.rival is None:
            return None
        return self.score - self.rival

    def dump(self):
        return {
            "gate": self.frame,
            "location": self.location.dump() if self.location else None,
            "expected": self.expected.dump(),
            "score": scalar(self.score, 5),
            "rival": scalar(self.rival, 5),
            "certainty": scalar(self.certainty, 5),
            "coverage": scalar(self.coverage, 4),
        }


def _make_reference(picture, gate, location, size):
    box = centered_box(location, size)
    if box.intersect(gate.region) != box:
        raise EvidenceError("The reference patch has to fit inside the selected gate.")
    cropped = picture.crop(box)
    if not np.all(cropped.valid):
        raise EvidenceError("The reference patch crosses unsupported original pixels.")
    centered = cropped.gray - np.mean(cropped.gray)
    contrast = np.sqrt(np.mean(centered ** 2))
    if contrast < .012:
        raise EvidenceError("Choose texture or a high-contrast subject for registration.")
    relative_x = (location.x - gate.region.x) / (gate.region.width - 1)
    relative_y = (location.y - gate.region.y) / (gate.region.height - 1)
    return Reference(box, relative_x, relative_y, centered, float(contrast))


def _score_windows(patch, region):
    height, width = patch.shape
    template_energy = float(np.sum(patch ** 2))
    box_filter = np.ones((height, width), dtype=np.float32)
    candidate = region.gray.astype(np.float32, copy=False)
    dot_product = signal.correlate2d(candidate, patch, mode="valid")
    count = signal.correlate2d(region.valid.astype(np.float32), box_filter, mode="valid")
    p_sum = signal.correlate2d(candidate, box_filter, mode="valid")
    p_squared_sum = signal.correlate2d(candidate * candidate, box_filter, mode="valid")
    samples = height * width
    energy = np.maximum(0, p_squared_sum - p_sum ** 2 / samples)
    factor = np.sqrt(energy * template_energy)
    scored = np.divide(dot_product, factor, where=factor > 1e-7, out=np.zeros_like(dot_product))
    admissible = (count >= samples) & (energy / samples >= .0001)
    return np.where(admissible, scored, -2.0), count / samples


def _gate_location(picture, gate, ref, radius_x, radius_y, score_floor):
    expected = Point(
        gate.region.x + ref.relative_x * (gate.region.width - 1),
        gate.region.y + ref.relative_y * (gate.region.height - 1),
    )
    box = centered_box(expected, ref.box.width + 2 * radius_x, ref.box.height + 2 * radius_y)
    candidate = box.intersect(gate.region)
    if candidate.width < ref.box.width or candidate.height < ref.box.height:
        return Match(gate.number, None, expected, None, None, 0)
    area = picture.crop(candidate)
    scores, coverage = _score_windows(ref.values, area)
    winner_flat = int(np.argmax(scores))
    y, x = np.unravel_index(winner_flat, scores.shape)
    best = float(scores[y, x])
    other = scores.copy()
    kill = max(2, ref.box.width // 3)
    other[max(0, y - kill):y + kill + 1, max(0, x - kill):x + kill + 1] = -2
    rival = float(np.max(other))
    match = Point(candidate.x + x + (ref.box.width - 1) / 2, candidate.y + y + (ref.box.height - 1) / 2)
    return Match(
        gate.number,
        match if best >= score_floor else None,
        expected,
        best if best > -2 else None,
        rival if rival > -2 else None,
        float(coverage[y, x]),
    )


def track_motion(picture, scan, options):
    _, gates, _, _, _ = locate_gates(picture, scan, options)
    if len(gates) < 2:
        raise EvidenceError("Motion search needs two or more registered picture gates.")
    anchor = options.point("anchor", picture)
    anchor_gate = select_gate(gates, point=anchor)
    size = options.integer("patch_size", 13, 5, 35)
    size |= 1
    radius_x = options.integer("radius_x", 34, 2, 75)
    radius_y = options.integer("radius_y", 27, 2, 65)
    floor = options.number("match_floor", .53, .05, 1)
    reference = _make_reference(picture, anchor_gate, anchor, size)
    matches = [
        _gate_location(picture, gate, reference, radius_x, radius_y, floor)
        for gate in gates[:45]
    ]
    return reference, anchor_gate, matches


def analyze_motion(picture, scan, options):
    result = Result("motion", "Motion patch tracking", scan.inspection)
    ref, gate, matches = track_motion(picture, scan, options)
    total = sum(item.location is not None for item in matches)
    result.metric("Matched gates", total, tone="mint")
    result.metric("Reference gate", gate.number)
    result.metric("Reference contrast", scalar(ref.contrast, 4), "luma")
    result.overlays.append(rectangle(ref.box, "reference", "amber"))
    for match in matches:
        x, y, dx, dy = None, None, None, None
        if match.location is not None:
            x, y = match.location.x, match.location.y
            dx, dy = x - match.expected.x, y - match.expected.y
            result.overlays.append(dot(x, y, f"T{match.frame:02d}", "mint"))
            result.overlays.append(line([(match.expected.x, match.expected.y), (x, y)], "", "ghost"))
        result.rows.append({
            "Gate": match.frame,
            "x": scalar(x, 2),
            "y": scalar(y, 2),
            "Shift x": scalar(dx, 2),
            "Shift y": scalar(dy, 2),
            "Match": scalar(match.score, 4),
            "Runner margin": scalar(match.certainty, 4),
        })
    result.traces.append(trace("Horizontal displacement", [[r["Gate"], r["Shift x"]] for r in result.rows], "mint", "px"))
    result.traces.append(trace("Vertical displacement", [[r["Gate"], r["Shift y"]] for r in result.rows], "violet", "px"))
    result.payload = {"reference": ref.box.dump(), "reference_gate": gate.number, "matches": [match.dump() for match in matches]}
    if total < len(matches):
        result.note("Gate rows without sufficient patch evidence remain blank.", "warn")
    return result
