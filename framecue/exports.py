import csv
import hashlib
from io import BytesIO, StringIO
import json
import re
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image, ImageDraw

from .raster import encode_png

MAX_PROOF_EDGE = 1800
MAX_LABELS = 400
COLORS = {
    "mint": (133, 248, 203, 238),
    "amber": (248, 183, 107, 238),
    "violet": (207, 175, 255, 238),
    "ghost": (218, 226, 227, 132),
}


def object_json(document):
    return (json.dumps(document, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")


def write_payload(archive, filename, payload, media_type, records):
    archive.writestr(filename, payload)
    records.append({
        "path": filename,
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "media_type": media_type,
    })


def write_source(archive, source, filename, records):
    digest = hashlib.sha256()
    size = 0
    with source.open("rb") as raw, archive.open(filename, "w") as member:
        while True:
            block = raw.read(256 * 1024)
            if not block:
                break
            digest.update(block)
            member.write(block)
            size += len(block)
    records.append({
        "path": filename,
        "bytes": size,
        "sha256": digest.hexdigest(),
        "media_type": "application/octet-stream",
    })


def export_manifest(asset, records, reference, source_included):
    return {
        "format": "framecue.artifact-index.v1",
        "observation": reference,
        "original_sha256": asset.key,
        "original_coordinates": {
            "origin": "top-left",
            "width": asset.width,
            "height": asset.height,
            "box_max": "exclusive",
        },
        "original_included": source_included,
        "items": records,
    }


def _safe_spreadsheet_cell(value):
    if value is None:
        return ""
    if isinstance(value, (int, float)):
        return value
    text = str(value)
    return f"'{text}" if text and text[0] in "=+-@\t\r" else text


def result_csv(reading):
    rows = reading.document["result"]["rows"]
    keys = list(dict.fromkeys(key for row in rows for key in row))
    if not keys:
        keys = ["Metric", "Value", "Unit"]
        rows = [
            {"Metric": item["label"], "Value": item["value"], "Unit": item["unit"]}
            for item in reading.document["result"]["metrics"]
        ]
    text = StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=keys, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: _safe_spreadsheet_cell(value) for key, value in row.items()})
    return text.getvalue().encode("utf-8")


def series_csv(reading):
    output = StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["trace", "unit", "position", "value"])
    for trace in reading.document["result"]["traces"]:
        title = _safe_spreadsheet_cell(trace["title"])
        unit = _safe_spreadsheet_cell(trace["unit"])
        for location, value in trace["points"]:
            writer.writerow([title, unit, location, value])
    return output.getvalue().encode("utf-8")


def _colored_frame(picture):
    scale = min(1.0, MAX_PROOF_EDGE / max(picture.width, picture.height))
    width = max(1, round(scale * picture.width))
    height = max(1, round(scale * picture.height))
    source = picture.as_image()
    if source.size != (width, height):
        source = source.resize((width, height), Image.Resampling.LANCZOS)
    base = Image.new("RGBA", (width + 32, height + 76), "#121a22")
    base.alpha_composite(source, (16, 44))
    return base, scale


def _dashed_rectangle(draw, x0, y0, x1, y1, color):
    spacing = 6
    for x in range(round(x0), round(x1), spacing * 2):
        draw.line((x, y0, min(x + spacing, x1), y0), fill=color, width=1)
        draw.line((x, y1, min(x + spacing, x1), y1), fill=color, width=1)
    for y in range(round(y0), round(y1), spacing * 2):
        draw.line((x0, y, x0, min(y + spacing, y1)), fill=color, width=1)
        draw.line((x1, y, x1, min(y + spacing, y1)), fill=color, width=1)


def _tag(draw, point, symbol, color, max_width):
    x, y = point
    if not symbol:
        return
    text = symbol[:45]
    text_box = draw.textbbox((0, 0), text)
    width = min(max_width, text_box[2] - text_box[0] + 6)
    y = max(20, y - 17)
    draw.rectangle((x, y, x + width, y + 13), fill=(14, 19, 24, 225))
    draw.text((x + 3, y), text, fill=color)


def proof_image(picture, reading, asset):
    base, scale = _colored_frame(picture)
    overlay = Image.new("RGBA", base.size)
    draw = ImageDraw.Draw(overlay)
    result = reading.document["result"]

    def project(x, y):
        return x * scale + 16, y * scale + 44

    for item in result["overlays"][:MAX_LABELS]:
        kind = item["kind"]
        color = COLORS.get(item.get("tone"), COLORS["mint"])
        label = item.get("label", "")
        if kind == "rect":
            rectangle = item["box"]
            a = project(rectangle["x"], rectangle["y"])
            b = project(rectangle["x"] + rectangle["width"], rectangle["y"] + rectangle["height"])
            if item.get("tone") == "ghost":
                _dashed_rectangle(draw, *a, *b, color)
            else:
                draw.rectangle((*a, *b), outline=color, width=1)
            _tag(draw, a, label, color, 140)
        elif kind == "line":
            points = [project(*point) for point in item["points"]]
            if len(points) >= 2:
                draw.line(points, fill=color, width=2)
                _tag(draw, points[0], label, color, 140)
        elif kind == "point":
            x, y = project(item["x"], item["y"])
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), outline=color, width=2)
            _tag(draw, (x + 4, y), label, color, 120)
    draw.text((16, 12), f"{asset.title}  /  {result['heading']}", fill="#d7e9e3")
    stamp = f"{asset.width}×{asset.height} original  •  {asset.key[:16]}  •  {reading.id if hasattr(reading, 'id') else reading.key}"
    draw.text((16, base.height - 22), stamp, fill="#88ab9e")
    return encode_png(Image.alpha_composite(base, overlay))


def _safe_original_name(asset):
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", asset.filename)
    return clean.strip(".") or "original.bin"


def build_package(workspace, picture, asset, reading, include_source=False, secondary=None):
    metadata = {
        "format": "framecue.evidence.v1",
        "original": asset.dump(),
        "reading": reading.dump(),
        "secondary": secondary[0] if secondary else None,
    }
    guidance = (
        "FrameCue evidence package\n"
        "reading.json binds the extracted result to the original SHA-256 and coordinates.\n"
        "measurements.csv has the rows shown on the workbench.\n"
        "profiles.csv contains the plotted measurements, with gaps retained as empty cells.\n"
        "inspection.png is a display-sized copy with annotations; measurements use the original.\n"
    )
    buffer = BytesIO()
    files = []
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED, compresslevel=5) as archive:
        write_payload(archive, "README.txt", guidance.encode("utf-8"), "text/plain", files)
        write_payload(archive, "reading.json", object_json(metadata), "application/json", files)
        write_payload(archive, "measurements.csv", result_csv(reading), "text/csv", files)
        write_payload(archive, "profiles.csv", series_csv(reading), "text/csv", files)
        write_payload(archive, "inspection.png", proof_image(picture, reading, asset), "image/png", files)
        if secondary is not None:
            output_name = secondary[0]
            kind = "audio/wav" if output_name.endswith(".wav") else "image/png"
            write_payload(archive, f"outputs/{output_name}", secondary[1], kind, files)
        if include_source:
            original_name = f"original/{_safe_original_name(asset)}"
            write_source(archive, workspace.source_path(asset), original_name, files)
        manifest = export_manifest(asset, files, reading.key, include_source)
        archive.writestr("manifest.json", object_json(manifest))
    return buffer.getvalue()
