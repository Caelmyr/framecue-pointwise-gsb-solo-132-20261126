import numpy as np

from .geometry import Point
from .results import Result, dot, line, scalar, trace
from .signal import average_axis, robust_location


def _track(start, stop, count, half_width):
    direction = stop.x - start.x, stop.y - start.y
    distance = start.distance(stop)
    sampled = np.linspace(0, 1, count)
    center_x = (start.x + sampled * direction[0])[:, None]
    center_y = (start.y + sampled * direction[1])[:, None]
    offsets = np.arange(-half_width, half_width + 1)[None, :]
    xs = center_x - direction[1] * offsets / distance
    ys = center_y + direction[0] * offsets / distance
    return np.arange(count) / (count - 1) * distance, xs, ys


def _surface(picture, start, stop, half_width, count):
    distances, xs, ys = _track(start, stop, count, half_width)
    values, valid = picture.sample_linear(xs, ys)
    average, support = average_axis(values, valid, axis=1, fraction=.50)
    middle = xs.shape[1] // 2
    center = [Point(x, y) for x, y in zip(xs[:, middle], ys[:, middle])]
    return distances, average, support, center


def analyze_profile(picture, scan, options):
    area = scan.inspection.require_size(8, 6)
    start, stop = options.two_points(
        picture,
        {"x": area.x + area.width * .11, "y": area.y + area.height * .43},
        {"x": area.x + area.width * .89, "y": area.y + area.height * .43},
        minimum=4,
    )
    count = options.integer("count", min(500, max(12, int(round(start.distance(stop))))), 4, 1800)
    half_width = options.integer("half_width", 2, 0, 28)
    positions, values, valid, centers = _surface(picture, start, stop, half_width, count)
    result = Result("profile", "Original line density", area)
    median, spread = robust_location(values[valid])
    result.metric("Length", scalar(start.distance(stop), 2), "px")
    result.metric("Median luma", scalar(median, 4), tone="mint")
    result.metric("Spread", scalar(spread, 4))
    result.metric("Samples", int(np.sum(valid)))
    points = [[scalar(x, 4), scalar(value, 5) if support else None] for x, value, support in zip(positions, values, valid)]
    result.traces.append(trace("Line luma across original", points, "mint", "luma"))
    result.overlays.extend([
        line([(start.x, start.y), (stop.x, stop.y)], "Density line"),
        dot(start.x, start.y, "A", "mint"),
        dot(stop.x, stop.y, "B", "amber"),
    ])
    result.payload = {
        "start": start.dump(),
        "stop": stop.dump(),
        "half_width": half_width,
        "readings": [{
            "coordinate": point.dump(),
            "distance": p[0],
            "luma": p[1],
        } for point, p in zip(centers, points)],
    }
    step = max(1, len(points) // 28)
    for record in result.payload["readings"][::step]:
        result.rows.append({
            "Position": record["distance"],
            "x": record["coordinate"]["x"],
            "y": record["coordinate"]["y"],
            "Luma": record["luma"],
        })
    if not np.all(valid):
        result.note("Some line positions have no original support.")
    return result
