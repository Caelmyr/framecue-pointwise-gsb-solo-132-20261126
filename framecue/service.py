from dataclasses import dataclass
from functools import lru_cache

from .blemishes import analyze_blemishes, mask_bytes
from .cadence import analyze_cadence
from .catalog import TOOL_BY_ID
from .colorfield import analyze_colorfield
from .comparator import analyze_comparison, comparison_png, comparison_point
from .density_wedge import analyze_wedge, wedge_point
from .edge_marks import analyze_edge_marks
from .errors import EvidenceError, FrameCueError
from .exposure import analyze_exposure, probe_exposure
from .film_edge import analyze_width, width_at
from .focus import analyze_focus
from .frames import analyze_frames, contact_sheet, gate_png, locate_gates, select_gate
from .fringe import analyze_fringe
from .geometry import Box, Point, integer, number
from .grain import analyze_grain
from .leader import analyze_leader
from .lightfield import analyze_lightfield
from .loupe import analyze_loupe, loupe_png
from .motion import analyze_motion, retest_motion
from .perforation import analyze_perforations
from .profiles import analyze_profile
from .raster import CacheError, display_original, encode_png, read_normalized
from .ruler import analyze_ruler
from .settings import Options, SCHEMA_VERSION, ScanZones
from .soundtrack import analyze_soundtrack, audio_bytes, sound_point
from .splices import analyze_splices, probe_splice

ANALYZERS = {
    "frames": analyze_frames,
    "width": analyze_width,
    "perforation": analyze_perforations,
    "splices": analyze_splices,
    "exposure": analyze_exposure,
    "focus": analyze_focus,
    "motion": analyze_motion,
    "cadence": analyze_cadence,
    "fringe": analyze_fringe,
    "leader": analyze_leader,
    "lightfield": analyze_lightfield,
    "colorfield": analyze_colorfield,
    "wedge": analyze_wedge,
    "ruler": analyze_ruler,
    "loupe": analyze_loupe,
    "profile": analyze_profile,
    "blemishes": analyze_blemishes,
    "grain": analyze_grain,
    "marks": analyze_edge_marks,
    "sound": analyze_soundtrack,
}


@lru_cache(maxsize=3)
def _pooled_image(path, mtime):
    return read_normalized(path)


@dataclass(frozen=True)
class Inputs:
    asset: str
    tool: str
    scan: ScanZones
    options: Options
    points: tuple = ()

    def dump(self):
        return {
            "asset": self.asset,
            "tool": self.tool,
            "box": self.scan.inspection.dump(),
            "zones": self.scan.dump(),
            "options": self.options.raw,
        }


class Inspection:
    def __init__(self, workspace):
        self.workspace = workspace

    def raster(self, asset):
        path = self.workspace.source_path(asset, normalized=True)
        try:
            return _pooled_image(path, path.stat().st_mtime_ns)
        except (CacheError, OSError) as err:
            raise FrameCueError("The original could not be read from this workspace.", 404) from err

    @staticmethod
    def tool(key):
        if not isinstance(key, str) or key not in TOOL_BY_ID:
            raise FrameCueError("Select an inspection tool.", 404)
        return TOOL_BY_ID[key]

    def defaults(self, asset):
        settings = self.workspace.defaults(asset.key)
        if settings is None:
            return {"box": Box.full(asset.width, asset.height).dump(), "zones": ScanZones.define(asset.width, asset.height).dump()}
        return settings

    def save_defaults(self, asset, body):
        box = Box.parse(body.get("box"), asset.width, asset.height)
        scan = ScanZones.define(asset.width, asset.height, box, body.get("zones"))
        return self.workspace.update_defaults(asset.key, {"box": box.dump(), "zones": scan.dump()})

    def inputs(self, asset, tool, body):
        self.tool(tool)
        defaults = self.defaults(asset)
        box_data = body.get("box", defaults["box"])
        zone_data = body.get("zones", defaults["zones"])
        box = Box.parse(box_data, asset.width, asset.height)
        scan = ScanZones.define(asset.width, asset.height, box, zone_data)
        options = Options(body.get("options"))
        return Inputs(asset.key, tool, scan, options)

    def analyze(self, asset, tool, body):
        bound = self.inputs(asset, tool, body)
        raster = self.raster(asset)
        if tool == "compare":
            reference = self._reference_for_compare(asset, bound.options)
            output = analyze_comparison(raster, self.raster(reference), bound.scan, bound.options, reference.key)
        else:
            output = ANALYZERS[tool](raster, bound.scan, bound.options)
        return {"schema": SCHEMA_VERSION, "input": bound.dump(), "result": output.dump()}

    def _reference_for_compare(self, asset, options):
        key = options.raw.get("reference")
        if not key:
            raise EvidenceError("Choose another original as the comparison reference.")
        if key == asset.key:
            raise EvidenceError("Select two different originals for this comparison.")
        return self.workspace.asset(key)

    def saved_reading(self, asset, tool, body):
        existing = body.get("observation")
        if existing:
            item = self.workspace.observation(existing)
            if item.asset != asset.key or item.tool != tool:
                raise FrameCueError("Choose a saved reading for this original and tool.")
            return item
        return None

    def read_pixel(self, asset, body):
        raster = self.raster(asset)
        point = Point.parse(body.get("point"), asset.width, asset.height)
        radius = integer(body.get("radius", 2), "Probe radius", 0, 60)
        return raster.point_sample(point, radius)

    def point(self, asset, tool, body):
        point = Point.parse(body.get("point"), asset.width, asset.height)
        stored = self.saved_reading(asset, tool, body)
        query = stored.document["input"] if stored is not None else body
        bound = self.inputs(asset, tool, query)
        raster = self.raster(asset)
        radius = integer(body.get("radius", 2), "Probe radius", 0, 60)
        x = int(round(point.x))
        sample = raster.point_sample(point, radius)
        result = {"original": sample, "observation": stored.key if stored else None}
        if tool == "width":
            result["measure"] = width_at(raster, bound.scan, bound.options, x)
        elif tool == "splices":
            half = bound.options.integer("drift", 16, 3, 100)
            result["measure"] = probe_splice(raster, point, half, 4)
        elif tool == "exposure":
            result["measure"] = probe_exposure(raster, bound.scan, bound.options, point)
        elif tool == "sound":
            result["measure"] = sound_point(raster, bound.scan, bound.options, point)
        elif tool == "compare":
            ref = self._reference_for_compare(asset, bound.options)
            result["measure"] = comparison_point(raster, self.raster(ref), bound.scan, bound.options, point)
        elif tool == "wedge":
            result["measure"] = wedge_point(raster, bound.scan, bound.options, point)
        elif tool == "motion":
            document = stored.document if stored is not None else None
            result["measure"] = retest_motion(raster, bound.options, document, point, body.get("payload"))
        elif tool == "frames":
            _, gates, _, _, _ = locate_gates(raster, bound.scan, bound.options)
            matching = [gate for gate in gates if gate.region.contains(point.x, point.y)]
            result["measure"] = matching[0].dump() if matching else None
        return result

    def view(self, asset, tone, orientation, scale):
        picture = self.raster(asset)
        scale = number(scale, "Preview scale", .10, 1.0)
        return encode_png(display_original(picture, tone, orientation, scale))

    def extract(self, asset, kind, body):
        if kind not in ("gate", "contact", "mask", "wav", "box", "difference", "loupe"):
            raise FrameCueError("Choose an available output.", 404)
        requires = {
            "gate": "frames", "contact": "frames", "mask": "blemishes", "wav": "sound",
            "difference": "compare", "loupe": "loupe",
        }
        tool = requires.get(kind, body.get("tool", "frames"))
        retained = self.saved_reading(asset, tool, body)
        query = retained.document["input"] if retained is not None else body
        bound = self.inputs(asset, tool, query)
        picture = self.raster(asset)
        if kind == "gate":
            _, gates, _, _, _ = locate_gates(picture, bound.scan, bound.options)
            frame = body.get("frame")
            frame = integer(frame, "Gate number", 1, 2000) if frame is not None else None
            selected = Point.parse(body["point"], asset.width, asset.height) if "point" in body else None
            gate = select_gate(gates, frame, selected)
            tone = body.get("tone", "original")
            return gate_png(picture, gate, tone), "image/png", f"gate-{gate.number:02d}.png"
        if kind == "contact":
            _, gates, _, _, _ = locate_gates(picture, bound.scan, bound.options)
            columns = integer(body.get("columns", 4), "Contact sheet columns", 1, 12)
            if len(gates) > 120:
                raise EvidenceError("Narrow the inspection to at most 120 measured gates.")
            return contact_sheet(picture, gates, columns), "image/png", "contact-sheet.png"
        if kind == "mask":
            return mask_bytes(picture, bound.scan, bound.options), "image/png", "blemish-mask.png"
        if kind == "wav":
            return audio_bytes(picture, bound.scan, bound.options), "audio/wav", "optical-sound.wav"
        if kind == "difference":
            ref = self._reference_for_compare(asset, bound.options)
            png = comparison_png(picture, self.raster(ref), bound.scan, bound.options)
            return png, "image/png", "aligned-difference.png"
        if kind == "loupe":
            return loupe_png(picture, bound.scan, bound.options), "image/png", "original-pixel-loupe.png"
        return encode_png(picture.as_image(bound.scan.inspection)), "image/png", "inspection-box.png"
