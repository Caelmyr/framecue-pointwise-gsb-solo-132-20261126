from io import BytesIO

from flask import Blueprint, current_app, jsonify, request, send_file
from werkzeug.exceptions import RequestEntityTooLarge

from .catalog import tool_catalog
from .docket import create_docket
from .errors import FrameCueError
from .exports import build_package, object_json, proof_image, result_csv, series_csv
from .geometry import integer
from .raster import MAX_BYTES

api = Blueprint("framecue_api", __name__, url_prefix="/api")


def state():
    return current_app.extensions["framecue"]


def object_body():
    body = request.get_json()
    if not isinstance(body, dict):
        raise FrameCueError("Send a JSON object for this operation.")
    return body


def returned_bytes(raw, mimetype, filename=None, download=True):
    return send_file(
        BytesIO(raw),
        mimetype=mimetype,
        download_name=filename,
        as_attachment=bool(filename) and download,
        max_age=0,
    )


@api.get("/health")
def health():
    return {"status": "ok", "service": "framecue", "version": 1}


@api.get("/tools")
def tools():
    return {"tools": tool_catalog()}


@api.get("/assets")
def assets():
    workspace, _ = state()
    return {"assets": [asset.dump() for asset in workspace.assets()]}


@api.post("/assets")
def upload():
    workspace, _ = state()
    original = request.files.get("original")
    if original is None:
        raise FrameCueError("Choose an original image file.")
    raw = original.stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise RequestEntityTooLarge()
    listed = workspace.add_asset(raw, original.filename, request.form.get("title"))
    return listed.dump(), 201


@api.get("/assets/<identity>")
def asset(identity):
    workspace, service = state()
    item = workspace.asset(identity)
    return {"asset": item.dump(), "setup": service.defaults(item)}


@api.patch("/assets/<identity>")
def rename(identity):
    workspace, _ = state()
    body = object_body()
    return workspace.rename_asset(identity, body.get("title")).dump()


@api.get("/assets/<identity>/original")
def original(identity):
    workspace, _ = state()
    item = workspace.asset(identity)
    return send_file(workspace.source_path(item), download_name=item.filename, as_attachment=True, max_age=0)


@api.get("/assets/<identity>/preview")
def view(identity):
    workspace, service = state()
    asset = workspace.asset(identity)
    tone = request.args.get("tone", "original")
    rotation = request.args.get("orientation", "normal")
    scale = request.args.get("scale", "1")
    return returned_bytes(service.view(asset, tone, rotation, scale), "image/png")


@api.put("/assets/<identity>/setup")
def setup(identity):
    workspace, service = state()
    return service.save_defaults(workspace.asset(identity), object_body())


@api.post("/assets/<identity>/read/<tool>")
def analyze(identity, tool):
    workspace, service = state()
    asset = workspace.asset(identity)
    return service.analyze(asset, tool, object_body())


@api.post("/assets/<identity>/pixel")
def pixel(identity):
    workspace, service = state()
    return service.read_pixel(workspace.asset(identity), object_body())


@api.post("/assets/<identity>/probe/<tool>")
def probe(identity, tool):
    workspace, service = state()
    return service.point(workspace.asset(identity), tool, object_body())


@api.post("/assets/<identity>/outputs/<kind>")
def extract(identity, kind):
    workspace, service = state()
    body = object_body()
    data, mimetype, name = service.extract(workspace.asset(identity), kind, body)
    return returned_bytes(data, mimetype, name)


@api.get("/assets/<identity>/observations")
def asset_observations(identity):
    workspace, service = state()
    tool = request.args.get("tool")
    if tool is not None:
        service.tool(tool)
    return {"observations": [item.dump(summary=True) for item in workspace.observations(identity, tool)]}


@api.post("/assets/<identity>/observations")
def create_observation(identity):
    workspace, service = state()
    item = workspace.asset(identity)
    body = object_body()
    tool = body.get("tool")
    document = service.analyze(item, tool, body)
    note = body.get("note", "")
    title = body.get("title") or document["result"]["heading"]
    entry = workspace.add_observation(identity, tool, title, note, document)
    return entry.dump(), 201


@api.get("/observations/<identity>")
def observation(identity):
    workspace, _ = state()
    return workspace.observation(identity).dump()


@api.patch("/observations/<identity>")
def update_observation(identity):
    workspace, _ = state()
    body = object_body()
    version = integer(body.get("version"), "Saved reading version", 1)
    item = workspace.update_observation(identity, body.get("title"), body.get("note"), version)
    return item.dump()


@api.put("/observations/<identity>/adopt")
def adopt(identity):
    workspace, _ = state()
    return workspace.adopt(identity).dump()


@api.get("/assets/<identity>/adopted/<tool>")
def adopted(identity, tool):
    workspace, service = state()
    workspace.asset(identity)
    service.tool(tool)
    item = workspace.adoption(identity, tool)
    return {"adopted": item.dump() if item else None}


@api.delete("/assets/<identity>/adopted/<tool>")
def clear_adoption(identity, tool):
    workspace, service = state()
    service.tool(tool)
    workspace.clear_adoption(identity, tool)
    return "", 204


@api.get("/observations/<identity>/outputs/<kind>")
def observation_download(identity, kind):
    workspace, service = state()
    item = workspace.observation(identity)
    asset = workspace.asset(item.asset)
    if kind == "json":
        return returned_bytes(object_json(item.dump()), "application/json", "reading.json")
    if kind == "csv":
        return returned_bytes(result_csv(item), "text/csv", "measurements.csv")
    if kind == "profiles":
        return returned_bytes(series_csv(item), "text/csv", "profiles.csv")
    if kind == "proof":
        data = proof_image(service.raster(asset), item, asset)
        return returned_bytes(data, "image/png", "inspection.png")
    if kind == "zip":
        default_secondary = {"frames": "contact", "sound": "wav", "blemishes": "mask", "compare": "difference", "loupe": "loupe"}
        secondary = None
        if item.tool in default_secondary:
            try:
                extra = service.extract(asset, default_secondary[item.tool], {"observation": item.key})
                secondary = extra[2], extra[0]
            except FrameCueError:
                secondary = None
        package = build_package(
            workspace, service.raster(asset), asset, item, request.args.get("original") == "1", secondary
        )
        return returned_bytes(package, "application/zip", f"framecue-{item.key[:8]}.zip")
    raise FrameCueError("This saved reading does not offer that evidence format.", 404)


@api.post("/assets/<identity>/docket")
def docket(identity):
    workspace, service = state()
    asset = workspace.asset(identity)
    pdf, mimetype, name = create_docket(workspace, service.raster(asset), asset, object_body())
    return returned_bytes(pdf, mimetype, name)
