from dataclasses import dataclass


@dataclass(frozen=True)
class Field:
    key: str
    name: str
    default: object
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None
    choices: tuple = ()
    asset_reference: bool = False

    def dump(self):
        entry = {"key": self.key, "name": self.name, "default": self.default}
        if self.asset_reference:
            entry["asset_reference"] = True
        elif self.choices:
            entry["choices"] = [{"id": key, "label": label} for key, label in self.choices]
        else:
            entry["minimum"] = self.minimum
            entry["maximum"] = self.maximum
            entry["step"] = self.step
        return entry


@dataclass(frozen=True)
class Tool:
    key: str
    title: str
    section: str
    subtitle: str
    options: tuple
    band: str | None = None
    interaction: str = "box"
    output: tuple = ()

    def dump(self):
        return {
            "key": self.key,
            "title": self.title,
            "section": self.section,
            "subtitle": self.subtitle,
            "band": self.band,
            "interaction": self.interaction,
            "options": [field.dump() for field in self.options],
            "output": list(self.output),
        }


GATE = (
    Field("frame_pitch", "Expected frame pitch", 164, 24, 700, 1),
    Field("tolerance", "Pitch tolerance", .26, .08, .48, .01),
    Field("divider_floor", "Divider contrast", .025, .005, .4, .005),
    Field("margin", "Trim inside each divider", 5, 0, 80, 1),
)

TOOLS = (
    Tool(
        "frames", "Picture gates", "Transport",
        "Find the spaces between dividers, then cut a pixel-exact gate or a contact sheet.",
        GATE, "picture", "gate", ("gate", "contact"),
    ),
    Tool(
        "perforation", "Transport holes", "Transport",
        "Read hole centers, pitch and offset on the two original rails.",
        (
            Field("nominal_pitch", "Expected pitch", 43, 4, 1024, .1),
            Field("threshold", "Hole threshold", .49, .1, .95, .01),
            Field("tolerance", "Pitch tolerance", .24, .04, .50, .01),
            Field("min_area", "Minimum hole area", 16, 4, 10000, 1),
            Field("rail", "Rail", "both", choices=(("both", "Both rails"), ("upper", "Upper"), ("lower", "Lower"))),
        ), "upper_rail",
    ),
    Tool(
        "width", "Film width", "Transport",
        "Measure the spacing between the outer film edges in the same columns.",
        (
            Field("nominal_width", "Nominal original width", 407, 2, 8192, .1),
            Field("floor", "Edge contrast floor", .017, .003, .45, .001),
            Field("span", "Neighbor half-width", 3, 0, 20, 1),
            Field("sample_count", "Column count", 96, 8, 400, 1),
        ), "upper_edge", "point",
    ),
    Tool(
        "splices", "Splice survey", "Transport",
        "Compare lateral light responses across film bands to locate visible joints.",
        (
            Field("contrast", "Band contrast floor", .029, .005, .30, .001),
            Field("drift", "Band drift limit", 16, 3, 100, 1),
            Field("polarity", "Line polarity", "both", choices=(("both", "Light or dark"), ("dark", "Dark"), ("light", "Light"))),
        ), None, "point",
    ),
    Tool(
        "marks", "Edge print", "Transport",
        "Resolve side-print impressions and measure their spacing without decoding a stock code.",
        (
            Field("depth", "Minimum impression depth", .031, .005, .5, .001),
            Field("background", "Background span", 19, 5, 101, 2),
            Field("group_gap", "Group gap limit", 8, 1, 120, 1),
            Field("min_width", "Minimum mark width", 1, 1, 30, 1),
            Field("polarity", "Ink polarity", "dark", choices=(("dark", "Dark print"), ("light", "Light print"))),
        ), "edge_mark",
    ),
    Tool(
        "leader", "Leader and tail", "Transport",
        "Find sustained blank material outside picture gates before or after the photographed section.",
        (
            Field("texture_floor", "Detail ceiling", .018, .003, .18, .001),
            Field("min_length", "Minimum blank width", 24, 6, 500, 1),
            Field("clearance", "Gate clearance", 3, 0, 60, 1),
            Field("smoothing", "Texture width", 9, 3, 101, 1),
        ), "picture",
    ),
    Tool(
        "exposure", "Exposure", "Picture",
        "Measure relative density and clipping from selected pixels or picture gates.",
        (
            Field("reference_luma", "Reference luma", .82, .01, 1, .01),
            Field("toe", "Dark threshold", .055, 0, .90, .005),
            Field("shoulder", "Bright threshold", .78, .02, 1, .01),
            Field("basis", "Measurement", "gate", choices=(("gate", "Picture gates"), ("box", "Inspection box"))),
        ), "picture", "point",
    ),
    Tool(
        "focus", "Edge sharpness", "Picture",
        "Set a line along a visible picture edge and read its transition across the line.",
        (
            Field("half_width", "Cross-section half-width", 11, 4, 45, 1),
            Field("samples", "Cross sections", 115, 12, 500, 1),
        ), "picture", "line",
    ),
    Tool(
        "motion", "Motion tracking", "Picture",
        "Click the same subject in the first and last gate of a short segment, then review one continuous trajectory.",
        (
            Field("patch_size", "Patch size", 13, 5, 35, 2),
            Field("match_floor", "Match floor", .92, .5, .995, .005),
            Field("step_x", "Horizontal step limit", 20, 1, 60, 1),
            Field("step_y", "Vertical step limit", 32, 1, 80, 1),
            Field("smoothness", "Smoothness weight", .12, 0, 1, .01),
            Field("retest_radius", "Retest neighborhood", 5, 2, 12, 1),
        ), "picture", "anchor",
    ),
    Tool(
        "cadence", "Picture cadence", "Picture",
        "Compare consecutive gates for repeat prints, cuts or exposure jumps.",
        (
            Field("content_inset", "Inner trim fraction", .10, .03, .30, .01),
            Field("alignment", "Search offset", 2, 0, 4, 1),
            Field("repeat_floor", "Repeat tolerance", .036, .004, .22, .001),
            Field("change_floor", "Break threshold", .41, .025, 1.50, .005),
        ), "picture",
    ),
    Tool(
        "fringe", "Channel alignment", "Picture",
        "Read the red, green and blue offsets of the same transition along a selected edge.",
        (
            Field("radius", "Cross-section half-width", 12, 5, 40, 1),
            Field("groups", "Measured edge segments", 6, 2, 14, 1),
            Field("contrast_floor", "Channel contrast floor", .035, .005, .50, .005),
            Field("reference", "Reference channel", "green", choices=(("red", "Red"), ("green", "Green"), ("blue", "Blue"))),
        ), "picture", "line",
    ),
    Tool(
        "profile", "Line density", "Picture",
        "Read original luma along a line and compare neighboring cross-section pixels.",
        (Field("half_width", "Line half-width", 2, 0, 28, 1),), "picture", "line",
    ),
    Tool(
        "blemishes", "Blemish map", "Surface",
        "Find localized departures from the surrounding image and export their mask.",
        (
            Field("background_radius", "Background radius", 3.5, 1, 18, .5),
            Field("floor", "Residual floor", .067, .01, .50, .001),
            Field("min_area", "Minimum mark area", 4, 1, 5000, 1),
            Field("max_area", "Maximum mark area", 800, 4, 20000, 1),
            Field("polarity", "Mark polarity", "both", choices=(("both", "Light or dark"), ("bright", "Bright"), ("dark", "Dark"))),
        ), "picture", "box", ("mask",),
    ),
    Tool(
        "grain", "Print grain", "Surface",
        "Survey flat original areas for grain and cross-axis texture residue.",
        (
            Field("tile", "Cell width", 40, 12, 160, 1),
            Field("blur", "High-pass radius", 1.8, .6, 12, .1),
            Field("max_drift", "Tone drift limit", .085, .005, .6, .005),
        ), "picture",
    ),
    Tool(
        "lightfield", "Base illumination", "Surface",
        "Read brightness drift and sustained departures in the two slim film-base lanes.",
        (
            Field("trend_length", "Slow reference span", 121, 15, 481, 2),
            Field("floor", "Deviation floor", .026, .003, .30, .001),
            Field("min_length", "Shortest departure", 4, 1, 100, 1),
            Field("statistic", "Across-band reading", "median", choices=(("median", "Median"), ("mean", "Mean"))),
        ), "upper_edge",
    ),
    Tool(
        "loupe", "Pixel loupe", "Surface",
        "Measure and label exact original pixels around a selected point.",
        (
            Field("radius", "Radius", 7, 1, 13, 1),
            Field("magnification", "Shown cell size", 22, 8, 58, 1),
            Field("cell_labels", "Cell labels", "auto", choices=(("auto", "Automatic"), ("on", "On"), ("off", "Off"))),
            Field("label_channel", "Label channel", "luma", choices=(
                ("luma", "Luma"), ("red", "Red"), ("green", "Green"), ("blue", "Blue"), ("alpha", "Alpha")
            )),
        ), None, "point", ("loupe",),
    ),
    Tool(
        "sound", "Optical sound", "Sound",
        "Read the print width along the optical track and audition supported columns.",
        (
            Field("threshold", "Print threshold", .48, .04, .96, .01),
            Field("smoothing", "Waveform smoothing", .35, 0, 4, .05),
            Field("scan_rate", "Audition speed", 720, 32, 8000, 1),
            Field("polarity", "Print polarity", "light", choices=(("light", "Light print"), ("dark", "Dark print"))),
            Field("sample_type", "Sound reading", "area", choices=(("area", "Print area"), ("density", "Optical density"))),
        ), "sound", "point", ("wav",),
    ),
    Tool(
        "compare", "Compare originals", "Calibration",
        "Map a reference by the supplied shift and scale to read signed differences on common support.",
        (
            Field("reference", "Reference original", "", asset_reference=True),
            Field("shift_x", "Reference x offset", 0, -8192, 8192, .5),
            Field("shift_y", "Reference y offset", 0, -8192, 8192, .5),
            Field("scale", "Reference scale", 1, .5, 2, .001),
            Field("comparison_floor", "Difference floor", .06, .005, .50, .005),
            Field("balance", "Luma balance", "none", choices=(("none", "Original levels"), ("median", "Remove median offset"))),
            Field("preview", "Proof view", "difference", choices=(("difference", "Signed difference"), ("split", "Half-and-half"))),
        ), None, "point", ("difference",),
    ),
    Tool(
        "colorfield", "Color balance", "Calibration",
        "Read how the tint ratios change from shadows to highlights within the original.",
        (
            Field("region_basis", "Measurement area", "gates", choices=(("gates", "Picture gates"), ("box", "Inspection box"))),
            Field("low_split", "Shadow cutoff", .16, .025, .82, .005),
            Field("high_split", "Highlight cutoff", .41, .075, .96, .005),
            Field("min_population", "Population minimum", 16, 6, 500, 1),
        ), "picture",
    ),
    Tool(
        "wedge", "Density wedge", "Calibration",
        "Set a narrow box around a step target and compare transmitted light to its nominal progression.",
        (
            Field("count", "Step count", 7, 3, 20, 1),
            Field("step_size", "Target step", .15, .01, .5, .01),
            Field("trim", "Cell margin", .18, 0, .4, .01),
            Field("sensor_dark", "Camera dark level", .014, 0, .45, .001),
            Field("direction", "Wedge direction", "right", choices=(("right", "Right"), ("left", "Left"), ("down", "Down"), ("up", "Up"))),
            Field("channel", "Read channel", "luma", choices=(("luma", "Luma"), ("red", "Red"), ("green", "Green"), ("blue", "Blue"))),
        ), None, "point",
    ),
    Tool(
        "ruler", "Film ruler", "Calibration",
        "Measure the physical length and direction of a line with a manual or film-based scale.",
        (
            Field("scale_source", "Scale reference", "manual", choices=(("manual", "Manual"), ("rails", "Hole pitch"), ("both", "Hole pitch and outer edges"))),
            Field("along_mm", "Manual along mm/px", .11, .00001, 10, .00001),
            Field("across_mm", "Manual across mm/px", .11, .00001, 10, .00001),
            Field("pitch_mm", "Reference hole pitch mm", 4.4, .01, 250, .01),
            Field("width_mm", "Reference edge span mm", 42.8, 2, 500, .1),
            Field("tick_mm", "Tick spacing mm", 2, .01, 100, .01),
        ), None, "line",
    ),
)

TOOL_BY_ID = {tool.key: tool for tool in TOOLS}


def tool_catalog():
    return [tool.dump() for tool in TOOLS]
