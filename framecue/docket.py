from datetime import datetime, timezone
import hashlib
from io import BytesIO
import math
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image, ImageDraw, ImageFont

from .errors import EvidenceError, FrameCueError
from .exports import export_manifest, object_json, proof_image, result_csv, series_csv, write_payload, write_source

PAGE = (1238, 1754)
BACKGROUND = "#11171d"
PANEL = "#19232d"
FOREGROUND = "#f1f5f3"
MUTED = "#adbdb8"
ACCENT = "#92e0bf"
AMBER = "#e2af84"
MAX_RECORDS = 24


def _font(size, mono=False):
    preferred = "DejaVuSansMono.ttf" if mono else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(preferred, size=size)
    except OSError:
        return ImageFont.load_default(size=size)


def _display(value, unit=""):
    if value is None:
        return "—"
    return f"{value} {unit}".rstrip()


def _row(draw, xy, text, size=20, color=FOREGROUND, mono=False, maximum=None):
    font = _font(size, mono)
    shown = str(text)
    if maximum is not None and draw.textlength(shown, font=font) > maximum:
        while shown and draw.textlength(shown + "…", font=font) > maximum:
            shown = shown[:-1]
        shown += "…"
    draw.text(xy, shown, fill=color, font=font)


def _paragraph(draw, xy, text, width, size=19, max_lines=6):
    font = _font(size)
    x, y = xy
    lines = []
    for paragraph in str(text).splitlines():
        current = ""
        for word in paragraph.split():
            trial = (current + " " + word).strip()
            if current and draw.textlength(trial, font=font) > width:
                lines.append(current)
                current = word
            else:
                current = trial
        lines.append(current)
    visible = lines[:max_lines]
    if len(lines) > max_lines and visible:
        visible[-1] += "…"
    for line in visible:
        _row(draw, (x, y), line, size, MUTED, maximum=width)
        y += round(size * 1.38)
    return y


def _document_stamps(asset, headline, index=None, count=None):
    page = Image.new("RGB", PAGE, BACKGROUND)
    draw = ImageDraw.Draw(page)
    draw.rectangle((0, 0, PAGE[0], 12), fill=ACCENT)
    _row(draw, (75, 61), "FRAMECUE / FILM INSPECTION", 22, ACCENT, True)
    _row(draw, (75, 108), headline, 47, FOREGROUND, maximum=1090)
    _row(draw, (76, 185), asset.title, 26, MUTED, maximum=1080)
    draw.line((74, 236, PAGE[0] - 74, 236), fill="#44515a", width=2)
    if index is None:
        footer = "LOCAL INSPECTION DOCKET"
    else:
        footer = f"READING {index:02d} / {count:02d}"
    _row(draw, (75, PAGE[1] - 92), footer, 18, ACCENT, True)
    _row(draw, (430, PAGE[1] - 92), "Original SHA256  " + asset.key[:28], 17, MUTED, True)
    return page, draw


def _asset_preview(page, picture, top):
    work = picture.as_image()
    scale = min(1088 / work.width, 332 / work.height)
    width = max(1, round(work.width * scale))
    height = max(1, round(work.height * scale))
    image = work.resize((width, height), Image.Resampling.LANCZOS)
    left = max(74, (PAGE[0] - width) // 2)
    page.paste(image, (left, top), image)
    return top + height


def _summary_page(picture, asset, readings, stamp):
    page, draw = _document_stamps(asset, "Inspection docket")
    bottom = _asset_preview(page, picture, 269)
    _row(draw, (75, bottom + 30), f"{asset.width} × {asset.height} px   {asset.format}   {len(readings)} retained readings", 19, MUTED, True)
    if asset.metadata.get("simulated"):
        _row(draw, (75, bottom + 62), "SIMULATED ORIGINAL", 18, AMBER, True)
    y = bottom + 125
    _row(draw, (75, y), "Retained readings", 32, FOREGROUND)
    y += 60
    for i, reading in enumerate(readings[:14], start=1):
        _row(draw, (75, y), f"{i:02d}", 19, ACCENT, True)
        _row(draw, (135, y), reading.title, 21, FOREGROUND, maximum=785)
        flag = "Adopted" if reading.adopted else reading.tool
        _row(draw, (970, y + 2), flag, 16, MUTED, True, 193)
        y += 41
    if len(readings) > 14:
        _row(draw, (136, y), f"and {len(readings) - 14} more readings", 18, MUTED)
    _row(draw, (76, PAGE[1] - 143), stamp, 18, MUTED, True)
    return page


def _metric_card(draw, at, item, width):
    x, y = at
    draw.rounded_rectangle((x, y, x + width, y + 104), radius=9, fill=PANEL)
    _row(draw, (x + 15, y + 13), item["label"], 17, MUTED, maximum=width - 30)
    _row(draw, (x + 15, y + 43), _display(item.get("value"), item.get("unit", "")), 27, ACCENT, maximum=width - 30)


def _put_reading_proof(page, picture, reading, asset, top):
    with Image.open(BytesIO(proof_image(picture, reading, asset))) as raw:
        ratio = min(1088 / raw.width, 340 / raw.height)
        size = max(1, round(raw.width * ratio)), max(1, round(raw.height * ratio))
        scaled = raw.resize(size, Image.Resampling.LANCZOS)
    left = (PAGE[0] - size[0]) // 2
    page.paste(scaled, (left, top), scaled)
    return top + size[1]


def _reading_page(picture, asset, reading, index, count):
    result = reading.document["result"]
    page, draw = _document_stamps(asset, reading.title, index, count)
    top = _put_reading_proof(page, picture, reading, asset, 273)
    y = top + 35
    _row(draw, (75, y), result["heading"], 30, FOREGROUND, maximum=1080)
    y += 53
    for i, item in enumerate(result["metrics"][:12]):
        left = 75 + (i % 4) * 274
        _metric_card(draw, (left, y + i // 4 * 120), item, 254)
    y += min(3, math.ceil(len(result["metrics"]) / 4)) * 120 + 18
    area = result["box"]
    _row(draw, (75, y), f"Original area x {area['x']}  y {area['y']}  {area['width']} × {area['height']} px", 19, ACCENT, True)
    _row(draw, (75, y + 29), reading.updated, 17, MUTED, True)
    y += 77
    if reading.note:
        _row(draw, (75, y), "Inspection note", 24, FOREGROUND)
        y = _paragraph(draw, (75, y + 34), reading.note, 1082, max_lines=7) + 25
    if result["notices"] and y < PAGE[1] - 190:
        messages = "\n".join(entry["message"] for entry in result["notices"])
        _paragraph(draw, (75, y), messages, 1082, max_lines=4)
    return page


def _deduplicate_in_order(values):
    return list(dict.fromkeys(values))


def _get_readings(workspace, asset, identifiers, adopted_only):
    if identifiers is None:
        items = workspace.observations(asset.key)
    else:
        if not isinstance(identifiers, list) or not all(isinstance(key, str) for key in identifiers):
            raise FrameCueError("Select saved reading identifiers for this original.")
        if len(identifiers) > MAX_RECORDS:
            raise FrameCueError("A docket can include up to 24 readings.")
        items = [workspace.observation(key) for key in _deduplicate_in_order(identifiers)]
    if adopted_only:
        items = [item for item in items if item.adopted]
    if any(item.asset != asset.key for item in items):
        raise FrameCueError("Select only readings saved from this original.")
    if not items:
        raise EvidenceError("Save a reading on this original before building a docket.")
    if len(items) > MAX_RECORDS:
        raise EvidenceError("Select up to 24 individual readings for this docket.")
    return items


def _bundle_pdf(picture, asset, readings, stamp):
    pages = [_summary_page(picture, asset, readings, stamp)]
    pages.extend(_reading_page(picture, asset, reading, i, len(readings)) for i, reading in enumerate(readings, start=1))
    data = BytesIO()
    pages[0].save(
        data,
        format="PDF",
        save_all=True,
        append_images=pages[1:],
        resolution=150.0,
        title="FrameCue inspection docket",
        author="FrameCue",
    )
    return data.getvalue()


def create_docket(workspace, picture, asset, body):
    adopted = body.get("adopted_only", False)
    source = body.get("include_source", False)
    if not isinstance(adopted, bool) or not isinstance(source, bool):
        raise FrameCueError("Choose whether to include original bytes and adopted readings.")
    readings = _get_readings(workspace, asset, body.get("observations"), adopted)
    clock = datetime.now(timezone.utc).isoformat(timespec="seconds")
    pdf = _bundle_pdf(picture, asset, readings, clock)
    if body.get("format", "pdf") == "pdf":
        return pdf, "application/pdf", "framecue-docket.pdf"
    if body.get("format") != "zip":
        raise FrameCueError("The docket is available as PDF or ZIP.")
    document = {
        "schema": "framecue.docket.v1",
        "generated_utc": clock,
        "original": asset.dump(),
        "proof_pdf_sha256": hashlib.sha256(pdf).hexdigest(),
        "included_readings": [reading.dump(summary=True) for reading in readings],
    }
    buffer = BytesIO()
    files = []
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED, compresslevel=4) as archive:
        write_payload(archive, "docket.pdf", pdf, "application/pdf", files)
        write_payload(archive, "index.json", object_json(document), "application/json", files)
        for count, item in enumerate(readings, start=1):
            prefix = f"readings/{count:02d}-{item.key[:8]}"
            write_payload(archive, f"{prefix}/reading.json", object_json(item.dump()), "application/json", files)
            write_payload(archive, f"{prefix}/measurements.csv", result_csv(item), "text/csv", files)
            write_payload(archive, f"{prefix}/profiles.csv", series_csv(item), "text/csv", files)
        if source:
            write_source(archive, workspace.source_path(asset), f"original/{Path(asset.filename).name}", files)
        archive.writestr("manifest.json", object_json(export_manifest(asset, files, None, source)))
    return buffer.getvalue(), "application/zip", "framecue-docket.zip"
