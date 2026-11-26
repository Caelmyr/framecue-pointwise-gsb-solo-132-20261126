from dataclasses import dataclass

import numpy as np
from scipy import signal

from .errors import EvidenceError
from .frames import locate_gates, select_gate
from .geometry import Box, Point, centered_box
from .results import Result, dot, line, rectangle, scalar, trace

MAX_SPAN = 16
MAX_CANDIDATES = 64


@dataclass(frozen=True)
class Reference:
    box: Box
    values: np.ndarray
    contrast: float


@dataclass(frozen=True)
class GatePoint:
    gate: int
    region: Box
    rel_x: float
    rel_y: float
    score: float | None
    anchored: bool

    @property
    def x(self):
        return self.region.x + self.rel_x

    @property
    def y(self):
        return self.region.y + self.rel_y

    def dump(self):
        return {
            "gate": self.gate,
            "region": self.region.dump(),
            "rel_x": scalar(self.rel_x, 2),
            "rel_y": scalar(self.rel_y, 2),
            "score": scalar(self.score, 5),
            "anchored": self.anchored,
        }


def _make_reference(picture, region, location, size):
    box = centered_box(location, size)
    if box.intersect(region) != box:
        raise EvidenceError("The reference patch has to fit inside the clicked gate.")
    cropped = picture.crop(box)
    if not np.all(cropped.valid):
        raise EvidenceError("The reference patch crosses unsupported original pixels.")
    centered = cropped.gray - np.mean(cropped.gray)
    contrast = np.sqrt(np.mean(centered ** 2))
    if contrast < .012:
        raise EvidenceError("Choose texture or a high-contrast subject for registration.")
    return Reference(box, centered, float(contrast))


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
    return np.where(admissible, scored, -2.0)


def _point_score(picture, ref, region, point):
    box = centered_box(point, ref.box.width, ref.box.height)
    if box.intersect(region) != box:
        return None
    cropped = picture.crop(box)
    if not np.all(cropped.valid):
        return None
    centered = cropped.gray - np.mean(cropped.gray)
    denominator = float(np.sqrt(np.sum(centered ** 2) * np.sum(ref.values ** 2)))
    return None if denominator < 1e-9 else float(np.sum(centered * ref.values) / denominator)


def _window_scores(picture, region, ref, low, high):
    half_x, half_y = ref.box.width // 2, ref.box.height // 2
    cx0 = int(np.ceil(max(low[0], half_x)))
    cx1 = int(np.floor(min(high[0], region.width - 1 - half_x)))
    cy0 = int(np.ceil(max(low[1], half_y)))
    cy1 = int(np.floor(min(high[1], region.height - 1 - half_y)))
    if cx0 > cx1 or cy0 > cy1:
        return None
    crop = Box(
        region.x + cx0 - half_x, region.y + cy0 - half_y,
        cx1 - cx0 + ref.box.width, cy1 - cy0 + ref.box.height,
    )
    return _score_windows(ref.values, picture.crop(crop)), cx0, cy0


def _candidates(picture, gate, ref, low, high, floor):
    scored = _window_scores(picture, gate.region, ref, low, high)
    if scored is None:
        return []
    scores, cx0, cy0 = scored
    ys, xs = np.nonzero(scores >= floor)
    order = np.argsort(-scores[ys, xs], kind="stable")
    kill = max(2, ref.box.width // 3)
    suppressed = np.zeros(scores.shape, dtype=bool)
    found = []
    for index in order:
        y, x = int(ys[index]), int(xs[index])
        if suppressed[y, x]:
            continue
        found.append((cx0 + x, cy0 + y, float(scores[y, x])))
        suppressed[max(0, y - kill):y + kill + 1, max(0, x - kill):x + kill + 1] = True
        if len(found) >= MAX_CANDIDATES:
            break
    return found


def _link(layers, step_x, step_y, weight):
    final = len(layers) - 1

    def hop_ok(a, b):
        return abs(b[0] - a[0]) <= step_x + 1e-9 and abs(b[1] - a[1]) <= step_y + 1e-9

    origin = layers[0][0][:2]
    states = {
        (origin, c[:2]): (0.0 if final == 1 else 1.0 - c[2])
        for c in layers[1] if hop_ok(origin, c)
    }
    backs = {}
    for index in range(2, final + 1):
        follow, back = {}, {}
        for (prev, cur), cost in states.items():
            vx, vy = cur[0] - prev[0], cur[1] - prev[1]
            for cand in layers[index]:
                if not hop_ok(cur, cand):
                    continue
                turn = abs(cand[0] - cur[0] - vx) / step_x + abs(cand[1] - cur[1] - vy) / step_y
                node = 1.0 - cand[2] if index < final else 0.0
                total = cost + node + weight * turn
                key = (cur, cand[:2])
                if key not in follow or total < follow[key]:
                    follow[key], back[key] = total, prev
        if not follow:
            return None
        states, backs[index] = follow, back
    if not states:
        return None
    key = min(states, key=lambda item: states[item])
    path = {final: key[1]}
    current = key
    for index in range(final, 1, -1):
        path[index - 1] = current[0]
        current = (backs[index][current], current[0])
    path[0] = origin
    return [path[index] for index in range(final + 1)]


def analyze_motion(picture, scan, options):
    _, gates, _, _, _ = locate_gates(picture, scan, options)
    if len(gates) < 2:
        raise EvidenceError("Motion review needs at least two registered picture gates.")
    anchor = options.point("anchor", picture)
    anchor_end = options.point("anchor_end", picture)
    first = select_gate(gates, point=anchor)
    last = select_gate(gates, point=anchor_end)
    if first.number == last.number:
        raise EvidenceError("Click the subject in two different gates to bound the segment.")
    size = options.integer("patch_size", 13, 5, 35) | 1
    floor = options.number("match_floor", .92, .5, .995)
    step_x = options.integer("step_x", 20, 1, 60)
    step_y = options.integer("step_y", 32, 1, 80)
    weight = options.number("smoothness", .12, 0, 1)
    low_gate, high_gate = sorted((first.number, last.number))
    span = [gate for gate in gates if low_gate <= gate.number <= high_gate]
    if len(span) > MAX_SPAN:
        raise EvidenceError(f"Narrow the segment to at most {MAX_SPAN} consecutive gates.")
    reference = _make_reference(picture, first.region, anchor, size)
    rel = {
        first.number: (anchor.x - first.region.x, anchor.y - first.region.y),
        last.number: (anchor_end.x - last.region.x, anchor_end.y - last.region.y),
    }
    start, stop = rel[span[0].number], rel[span[-1].number]
    final = len(span) - 1
    layers, obstacles = [], []
    for index, gate in enumerate(span):
        if index in (0, final):
            layers.append([(*rel[gate.number], None)])
            continue
        reach = final - index
        low = (
            max(start[0] - index * step_x, stop[0] - reach * step_x),
            max(start[1] - index * step_y, stop[1] - reach * step_y),
        )
        high = (
            min(start[0] + index * step_x, stop[0] + reach * step_x),
            min(start[1] + index * step_y, stop[1] + reach * step_y),
        )
        found = _candidates(picture, gate, reference, low, high, floor)
        obstacles += [] if found else [gate.number]
        layers.append(found)
    endpoint_scores = {
        first.number: _point_score(picture, reference, first.region, anchor),
        last.number: _point_score(picture, reference, last.region, anchor_end),
    }
    points = None
    if not obstacles:
        path = _link(layers, step_x, step_y, weight)
        if path is not None:
            points = tuple(
                GatePoint(
                    gate.number, gate.region, pos[0], pos[1],
                    endpoint_scores[gate.number] if index in (0, final)
                    else next(c[2] for c in layers[index] if c[:2] == pos),
                    index in (0, final),
                )
                for index, (gate, pos) in enumerate(zip(span, path))
            )
    result = Result("motion", "Motion trajectory review", scan.inspection)
    result.metric("Reference gate", first.number)
    result.metric("Reference contrast", scalar(reference.contrast, 4), "luma")
    result.overlays.append(rectangle(reference.box, "reference", "amber"))
    if points is None:
        result.metric("Linked gates", 0, tone="amber")
        if final > 1:
            result.metric("Gates over floor", f"{final - 1 - len(obstacles)} / {final - 1}")
        missing = ", ".join(f"G{number:02d}" for number in obstacles)
        detail = (
            f"No position reaches the match floor in: {missing}." if obstacles
            else "The qualifying positions cannot be linked within the step limits."
        )
        result.note(
            f"No continuous trajectory links the two clicks. {detail} "
            "Nothing is pieced together by skipping a gate.",
            "warn",
        )
    else:
        hops = [
            (b.rel_x - a.rel_x, b.rel_y - a.rel_y)
            for a, b in zip(points, points[1:])
        ]
        scored = [point.score for point in points if point.score is not None]
        result.metric("Linked gates", len(points), tone="mint")
        result.metric("Lowest match", scalar(min(scored), 4))
        result.metric("Largest step x", scalar(max(abs(dx) for dx, _ in hops), 2), "px")
        result.metric("Largest step y", scalar(max(abs(dy) for _, dy in hops), 2), "px")
        result.overlays.append(line([(point.x, point.y) for point in points], "trajectory", "mint"))
        for index, point in enumerate(points):
            dx, dy = hops[index - 1] if index else (None, None)
            result.overlays.append(dot(point.x, point.y, f"G{point.gate:02d}", "amber" if point.anchored else "mint"))
            result.rows.append({
                "Gate": point.gate,
                "x": scalar(point.x, 2),
                "y": scalar(point.y, 2),
                "Match": scalar(point.score, 4),
                "Step x": scalar(dx, 2),
                "Step y": scalar(dy, 2),
            })
        result.traces += [
            trace("Horizontal step", [[row["Gate"], row["Step x"]] for row in result.rows], "mint", "px"),
            trace("Vertical step", [[row["Gate"], row["Step y"]] for row in result.rows], "violet", "px"),
            trace("Match score", [[row["Gate"], row["Match"]] for row in result.rows], "amber"),
        ]
        for point in (points[0], points[-1]):
            if point.score is not None and point.score < floor:
                result.note(
                    f"The G{point.gate:02d} click matches the reference at {point.score:.3f}, "
                    "below the floor; the clicked position still anchors the trajectory."
                )
    result.payload = {
        "reference": reference.box.dump(),
        "reference_gate": first.number,
        "anchor": anchor.dump(),
        "anchor_end": anchor_end.dump(),
        "anchor_region": first.region.dump(),
        "patch_size": size,
        "match_floor": floor,
        "step_x": step_x,
        "step_y": step_y,
        "smoothness": weight,
        "gates": [gate.number for gate in span],
        "obstacles": obstacles,
        "trajectory": {"points": [point.dump() for point in points]} if points else None,
    }
    return result


def retest_motion(picture, options, document, point, posted_payload=None):
    def blank(detail):
        return {"gate": None, "x": None, "y": None, "score": None, "step_x": None, "step_y": None, "detail": detail}

    payload = ((document or {}).get("result") or {}).get("payload") or posted_payload or {}
    trajectory = payload.get("trajectory")
    if not trajectory:
        return blank("No continuous trajectory is available to retest against.")
    points = trajectory["points"]
    anchor = Point(**payload["anchor"])
    anchor_region = Box(**payload["anchor_region"])
    size = int(payload["patch_size"])
    floor = float(payload["match_floor"])
    step_x, step_y = float(payload["step_x"]), float(payload["step_y"])
    radius = options.integer("retest_radius", 5, 2, 12)
    reference = _make_reference(picture, anchor_region, anchor, size)
    index = next(
        (i for i, item in enumerate(points) if Box(**item["region"]).contains(point.x, point.y)),
        None,
    )
    if index is None:
        return blank("Click inside a gate of the reviewed segment.")
    if index in (0, len(points) - 1):
        return blank("The anchored end gates are not retested; choose an intermediate gate.")
    region = Box(**points[index]["region"])
    previous = (points[index - 1]["rel_x"], points[index - 1]["rel_y"])
    following = (points[index + 1]["rel_x"], points[index + 1]["rel_y"])
    half = size // 2
    low = (point.x - radius - region.x, point.y - radius - region.y)
    high = (point.x + radius - region.x, point.y + radius - region.y)
    scored = _window_scores(picture, region, reference, low, high)
    if scored is None:
        return blank("The retest neighborhood does not fit inside the gate.")
    scores, cx0, cy0 = scored
    best = None
    ys, xs = np.nonzero(scores >= floor)
    for y, x in zip(ys, xs):
        rel = (cx0 + x, cy0 + y)
        if abs(rel[0] - previous[0]) > step_x or abs(rel[1] - previous[1]) > step_y:
            continue
        if abs(following[0] - rel[0]) > step_x or abs(following[1] - rel[1]) > step_y:
            continue
        turn = (
            abs(following[0] - 2 * rel[0] + previous[0]) / step_x
            + abs(following[1] - 2 * rel[1] + previous[1]) / step_y
        )
        distance = float(np.hypot(region.x + rel[0] - point.x, region.y + rel[1] - point.y))
        key = (float(scores[y, x]), -turn, -distance)
        if best is None or key > best[0]:
            best = (key, rel)
    if best is None:
        return blank("No position near the click reaches the match floor within the step limits.")
    (score, _, _), rel = best
    return {
        "gate": points[index]["gate"],
        "x": scalar(region.x + rel[0], 2),
        "y": scalar(region.y + rel[1], 2),
        "score": scalar(score, 5),
        "step_x": scalar(rel[0] - previous[0], 2),
        "step_y": scalar(rel[1] - previous[1], 2),
        "detail": None,
    }
