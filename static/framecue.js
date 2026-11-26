import {arrangeBox, drawChart, drawOverlay, originalPixel} from "./surface.js";

const el = (id) => document.getElementById(id);
const surface = el("scan-overlay");
const dataKeys = ["x", "y", "width", "height"];
const bandLabels = {
  picture: "Picture area", upper_rail: "Upper hole rail", lower_rail: "Lower hole rail",
  sound: "Optical sound", edge_mark: "Edge print", upper_edge: "Upper material edge", lower_edge: "Lower material edge",
};
const state = {
  assets: [], asset: null, tools: [], tool: null, group: "Transport", box: null, zones: null,
  tone: "original", orientation: "normal", scale: "fit", marks: true, boxMode: false,
  coords: {}, pick: null, drag: null, document: null, lastPoint: null, selectedGate: null,
  observation: null, plot: 0, outputURL: null, generation: 0, readSequence: 0, pointSequence: 0, reading: false,
};

function node(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

function button(text, action, kind = "") {
  const target = node("button", kind, text);
  target.type = "button";
  target.addEventListener("click", action);
  return target;
}

function assetURL(suffix = "") {
  return `/api/assets/${state.asset.id}${suffix}`;
}

function init(method, body) {
  return {method, headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)};
}

async function api(url, options = {}) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const parsed = await response.json().catch(() => ({}));
    throw new Error(parsed.error || `Request failed (${response.status}).`);
  }
  return response;
}

async function fetchJson(url, options) {
  return (await api(url, options)).json();
}

function notice(message) {
  const target = el("message");
  target.hidden = !message;
  target.textContent = message || "";
}

function report(error) {
  notice(error.message || String(error));
  setStatus("Check settings", true);
}

function setStatus(label, pending = false) {
  const badge = el("read-state");
  badge.textContent = label;
  badge.classList.toggle("pending", pending);
}

function valueText(value) {
  return value === null || value === undefined ? "—" : String(value);
}

function repaint() {
  drawOverlay(surface, state);
}

function drawCurrentPlot() {
  const selected = state.document?.result.traces[state.plot];
  el("plot-title").textContent = selected ? selected.title : "";
  drawChart(el("plot-frame"), selected);
}

function paintAssets() {
  const list = el("asset-list");
  list.replaceChildren();
  el("asset-count").textContent = String(state.assets.length);
  for (const asset of state.assets) {
    const control = button("", () => openAsset(asset.id).catch(report), "asset-button");
    control.classList.toggle("active", state.asset?.id === asset.id);
    control.setAttribute("aria-pressed", String(state.asset?.id === asset.id));
    const preview = node("img");
    preview.alt = "";
    preview.loading = "lazy";
    preview.src = `/api/assets/${asset.id}/preview?scale=.17`;
    control.append(preview, node("span", "asset-name", asset.title), node("span", "asset-meta", `${asset.width} × ${asset.height}`));
    list.append(control);
  }
}

async function loadAssets() {
  state.assets = (await fetchJson("/api/assets")).assets;
  paintAssets();
}

function setView() {
  if (!state.asset) return;
  for (const item of el("tones").querySelectorAll("button")) {
    item.classList.toggle("active", item.dataset.tone === state.tone);
    item.setAttribute("aria-pressed", String(item.dataset.tone === state.tone));
  }
  const run = el("scan-wrap");
  run.classList.toggle("native", state.scale === "native");
  run.style.width = state.scale === "native" ? `${state.asset.width}px` : "";
  el("fit-view").setAttribute("aria-pressed", String(state.scale === "fit"));
  el("pixel-view").setAttribute("aria-pressed", String(state.scale === "native"));
  const preview = `${assetURL("/preview")}?tone=${state.tone}&orientation=${state.orientation}`;
  const image = el("scan-image");
  if (image.getAttribute("src") !== preview) image.src = preview;
  repaint();
}

function clearOutput() {
  if (state.outputURL) URL.revokeObjectURL(state.outputURL);
  state.outputURL = null;
  el("product-preview").replaceChildren();
}

async function openAsset(identity) {
  const generation = ++state.generation;
  const {asset, setup} = await fetchJson(`/api/assets/${identity}`);
  if (state.generation !== generation) return;
  state.asset = asset;
  state.box = setup.box;
  state.zones = setup.zones;
  state.orientation = "normal";
  el("orientation").value = "normal";
  el("plate-name").textContent = asset.title;
  el("plate-hash").textContent = asset.id.slice(0, 10);
  el("plate-description").textContent = asset.metadata.issue || "Imported original • Pixel measurements follow the source raster.";
  el("sample-tag").hidden = !asset.metadata.simulated;
  el("image-size").textContent = `${asset.width} × ${asset.height} px`;
  el("source-link").href = assetURL("/original");
  setView();
  paintAssets();
  renderScope();
  await chooseTool(state.tool?.key || "frames");
}

function pickGroup(group) {
  const first = state.tools.find((item) => item.section === group);
  if (first) chooseTool(first.key).catch(report);
}

function drawToolChoices() {
  const groups = [...new Set(state.tools.map((item) => item.section))];
  const tabs = el("tool-tabs");
  tabs.replaceChildren();
  for (const group of groups) {
    const tab = button(group, () => pickGroup(group), group === state.group ? "active" : "");
    tab.setAttribute("aria-pressed", String(group === state.group));
    tabs.append(tab);
  }
  const tools = el("tool-list");
  tools.replaceChildren();
  for (const tool of state.tools.filter((item) => item.section === state.group)) {
    const item = button(tool.title, () => chooseTool(tool.key).catch(report), tool.key === state.tool.key ? "active" : "");
    item.dataset.tool = tool.key;
    item.setAttribute("aria-pressed", String(tool.key === state.tool.key));
    tools.append(item);
  }
}

function defaultCoordinates(tool) {
  if (!state.box || !state.asset) return {};
  const box = state.box;
  const bounded = ({x, y}) => ({
    x: Math.min(state.asset.width - 1, Math.max(0, Math.round(x))),
    y: Math.min(state.asset.height - 1, Math.max(0, Math.round(y))),
  });
  if (tool.key === "focus" || tool.key === "fringe") {
    if (state.asset.metadata.sample === "stairwell" && box.width > 400) {
      return {start: {x: 39, y: 99}, end: {x: 39, y: 231}};
    }
    const x = box.x + box.width * .22;
    return {start: bounded({x, y: box.y + box.height * .25}), end: bounded({x, y: box.y + box.height * .64})};
  }
  if (tool.interaction === "line") {
    const y = box.y + box.height * .43;
    return {start: bounded({x: box.x + box.width * .11, y}), end: bounded({x: box.x + box.width * .89, y})};
  }
  if (tool.key === "motion" && state.asset.metadata.sample === "stairwell" && box.width > 400) {
    return {anchor: {x: 76, y: 234}, anchor_end: {x: 1297, y: 188}};
  }
  if (tool.interaction === "point" || tool.interaction === "gate") {
    return {probe: bounded({x: box.x + box.width * .50, y: box.y + box.height * .50})};
  }
  return {};
}

function resetReading() {
  state.document = null;
  state.observation = null;
  state.selectedGate = null;
  state.lastPoint = null;
  state.pick = null;
  state.readSequence++;
  state.pointSequence++;
  state.reading = false;
  el("run-reading").disabled = false;
  el("point-reading").hidden = true;
  clearOutput();
  notice("");
}

async function chooseTool(key, restore = true) {
  const tool = state.tools.find((item) => item.key === key);
  if (!tool) return;
  state.tool = tool;
  state.group = tool.section;
  resetReading();
  state.coords = defaultCoordinates(tool);
  drawToolChoices();
  el("tool-name").textContent = tool.title;
  el("result-heading").textContent = tool.title;
  el("tool-description").textContent = tool.subtitle;
  el("viewer-hint").textContent = interactionHint();
  renderOptions();
  renderScope();
  renderCoordinates();
  renderResult();
  if (!state.asset) return;
  const generation = state.generation;
  if (restore) {
    const {adopted} = await fetchJson(assetURL(`/adopted/${key}`));
    if (state.generation !== generation || state.tool.key !== key) return;
    if (adopted) {
      restoreReading(adopted);
      await loadObservations();
      return;
    }
  }
  if (tool.interaction !== "anchor" || (state.coords.anchor && state.coords.anchor_end)) await runReading();
  await loadObservations();
}

function renderOptions(values = {}) {
  const area = el("tool-options");
  area.replaceChildren();
  for (const option of state.tool.options) {
    const label = node("label", "", option.name);
    const input = option.choices || option.asset_reference ? document.createElement("select") : document.createElement("input");
    if (option.asset_reference) {
      input.append(new Option("Choose a reference", ""));
      for (const item of state.assets.filter((asset) => asset.id !== state.asset?.id)) input.append(new Option(item.title, item.id));
    } else if (option.choices) {
      for (const choice of option.choices) input.append(new Option(choice.label, choice.id));
    } else {
      input.type = "number";
      input.min = option.minimum;
      input.max = option.maximum;
      input.step = option.step;
      input.required = true;
    }
    input.name = option.key;
    let value = values[option.key] ?? option.default;
    if (option.asset_reference && !value && input.options.length > 1) value = input.options[1].value;
    if (!Object.hasOwn(values, option.key) && state.asset && !state.asset.metadata.simulated) {
      if (option.key === "frame_pitch") value = Math.min(700, Math.max(24, Math.round(state.asset.width / 8.5)));
      if (option.key === "nominal_pitch") value = Math.min(1024, Math.max(4, +(state.asset.width / 32).toFixed(1)));
      if (option.key === "nominal_width") value = Math.max(2, +(state.asset.height * .925).toFixed(1));
    }
    input.value = value;
    label.append(input);
    area.append(label);
  }
}

function renderScope() {
  if (!state.box) return;
  for (const scope of document.querySelectorAll(".box-value")) scope.value = state.box[scope.name];
  el("box-summary").textContent = `${state.box.width} × ${state.box.height}`;
  const orient = el("zone-select");
  if (!orient.options.length) for (const [key, label] of Object.entries(bandLabels)) orient.append(new Option(label, key));
  if (state.tool?.band) orient.value = state.tool.band;
  el("demo-wedge").hidden = state.tool?.key !== "wedge" || !state.asset?.metadata.simulated;
  fillBand();
}

function fillBand() {
  const key = el("zone-select").value;
  const range = state.zones?.[key];
  if (!range) return;
  for (const scope of document.querySelectorAll(".zone-value")) scope.value = range[scope.name];
  el("zone-current").textContent = bandLabels[key];
}

function readBox(kind) {
  const result = {};
  for (const field of document.querySelectorAll(`.${kind}-value`)) result[field.name] = field.valueAsNumber;
  if (dataKeys.some((key) => !Number.isInteger(result[key]))) throw new Error("Supply all four coordinates as whole original pixels.");
  return result;
}

function interactionHint() {
  if (state.boxMode) return "Drag across the original to set the inspection box.";
  if (state.pick) return `Click the original to set ${{start: "A", end: "B", anchor: "the first-gate subject", anchor_end: "the last-gate subject", probe: "the point"}[state.pick]}.`;
  if (state.tool?.interaction === "anchor") {
    if (!state.coords.anchor) return "Click the tracked subject in the first gate of the segment.";
    if (!state.coords.anchor_end) return "Click the same subject in the last gate of the segment.";
    return "Click inside an intermediate gate to retest the trajectory near that point.";
  }
  if (state.tool?.interaction === "gate") return "Click a gate to read its original location.";
  if (state.tool?.interaction === "point") return "Click the original to read this tool at one point.";
  return "Click the original to read a pixel.";
}

function coordinateFields() {
  const interact = state.tool?.interaction;
  if (interact === "line") return [["start", "A"], ["end", "B"]];
  if (interact === "anchor") return [["anchor", "First gate"], ["anchor_end", "Last gate"]];
  if (interact === "gate" || interact === "point") return [["probe", "Point"]];
  return [];
}

function renderCoordinates() {
  const root = el("coordinate-controls");
  const fields = coordinateFields();
  root.replaceChildren();
  root.hidden = fields.length === 0;
  for (const [key, name] of fields) {
    const panel = node("div", "coord-row");
    panel.append(node("span", "", name));
    const pair = {};
    for (const axis of ["x", "y"]) {
      const control = node("input");
      control.type = "number";
      control.step = "any";
      control.min = "0";
      control.max = String((axis === "x" ? state.asset?.width : state.asset?.height) - 1);
      control.placeholder = axis;
      control.setAttribute("aria-label", `${name} ${axis}`);
      if (state.coords[key]) control.value = state.coords[key][axis];
      const update = () => {
        if (Number.isFinite(pair.x.valueAsNumber) && Number.isFinite(pair.y.valueAsNumber)) {
          state.coords[key] = {x: pair.x.valueAsNumber, y: pair.y.valueAsNumber};
        } else {
          delete state.coords[key];
        }
        repaint();
      };
      control.addEventListener("change", update);
      pair[axis] = control;
      panel.append(control);
    }
    const event = key === "probe" ? () => {
      if (state.coords.probe) showPoint(state.coords.probe).catch(report);
    } : () => {
      state.pick = state.pick === key ? null : key;
      el("viewer-hint").textContent = interactionHint();
    };
    panel.append(button(key === "probe" ? "Read" : "Pick", event, "button subtle"));
    root.append(panel);
  }
}

function requestInputs() {
  const box = readBox("box");
  state.box = box;
  const options = Object.fromEntries([...el("tool-options").querySelectorAll("input,select")].map((input) => [
    input.name, input.type === "number" ? input.valueAsNumber : input.value,
  ]));
  for (const [name, point] of Object.entries(state.coords)) {
    if (name !== "probe" || state.tool.key === "loupe") options[name] = point;
  }
  return {tool: state.tool.key, box, zones: state.zones, options};
}

async function runReading() {
  if (!state.asset || !state.tool) return;
  const sequence = ++state.readSequence;
  const query = requestInputs();
  const toolKey = state.tool.key;
  state.reading = true;
  el("run-reading").disabled = true;
  setStatus("Reading…");
  notice("");
  try {
    const result = await fetchJson(assetURL(`/read/${toolKey}`), init("POST", query));
    if (sequence !== state.readSequence) return;
    state.document = result;
    state.observation = null;
    state.selectedGate = result.result.payload.gates?.[0]?.number ?? null;
    state.plot = 0;
    el("point-reading").hidden = true;
    clearOutput();
    renderResult();
  } catch (error) {
    if (sequence === state.readSequence) report(error);
  } finally {
    if (sequence === state.readSequence) {
      state.reading = false;
      el("run-reading").disabled = false;
    }
  }
}

function renderResult() {
  const result = state.document?.result;
  el("result-heading").textContent = result?.heading || state.tool.title;
  setStatus(state.observation?.adopted ? "Adopted" : result ? "Measured" : "Ready");
  const metrics = el("metrics");
  metrics.replaceChildren();
  for (const item of result?.metrics || []) {
    const cell = node("div", "metric");
    const call = node("strong", item.tone, valueText(item.value));
    if (item.unit) call.append(node("em", "", item.unit));
    cell.append(node("small", "", item.label), call);
    metrics.append(cell);
  }
  renderTable(result);
  const notes = result?.notices.map((item) => item.message) || [];
  el("result-note").textContent = result ? notes.join(" ") : "Set the inspection inputs and run the reading.";
  el("result-note").hidden = Boolean(result) && notes.length === 0;
  const plot = el("plot");
  plot.hidden = !result?.traces?.length;
  const select = el("plot-choice");
  select.replaceChildren();
  for (const [i, input] of (result?.traces || []).entries()) select.append(new Option(input.title, i));
  select.value = String(state.plot);
  paintOutputs();
  drawCurrentPlot();
  repaint();
}

function renderTable(result) {
  const root = el("rows");
  const cols = root.querySelector("thead");
  const rows = root.querySelector("tbody");
  cols.replaceChildren();
  rows.replaceChildren();
  root.hidden = !result?.rows?.length;
  if (root.hidden) return;
  const keys = [...new Set(result.rows.flatMap((row) => Object.keys(row)))];
  const head = node("tr");
  for (const key of keys) head.append(node("th", "", key));
  cols.append(head);
  for (const row of result.rows) {
    const tr = node("tr");
    if (result.tool === "frames") {
      const number = row.Gate;
      tr.dataset.gate = number;
      tr.tabIndex = 0;
      tr.classList.toggle("selected", number === state.selectedGate);
      tr.addEventListener("click", () => chooseGate(number));
      tr.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          chooseGate(number);
        }
      });
    }
    for (const key of keys) tr.append(node("td", "", valueText(row[key])));
    rows.append(tr);
  }
}

function chooseGate(number) {
  state.selectedGate = number;
  for (const row of el("rows").querySelectorAll("[data-gate]")) row.classList.toggle("selected", Number(row.dataset.gate) === number);
  repaint();
  paintOutputs();
}

function paintOutputs() {
  const result = state.document?.result;
  const container = el("output-buttons");
  container.replaceChildren();
  el("output").hidden = !result;
  if (!result) return;
  const descriptions = {
    gate: () => `Preview G${String(state.selectedGate).padStart(2, "0")}`,
    contact: () => "Contact sheet",
    mask: () => "Blemish mask",
    wav: () => "Audition",
    difference: () => "Comparison proof",
    loupe: () => "Magnified proof",
  };
  for (const key of state.tool.output) {
    if (key === "gate" && !state.selectedGate) continue;
    container.append(button(descriptions[key](), () => showOutput(key).catch(report), "button subtle"));
  }
  container.append(button("Box PNG", () => showOutput("box").catch(report), "button subtle"));
  if (state.observation) {
    const link = node("a", "button subtle", "Evidence ZIP ↓");
    link.href = `/api/observations/${state.observation.id}/outputs/zip`;
    container.append(link);
    const csv = node("a", "button subtle", "CSV ↓");
    csv.href = `/api/observations/${state.observation.id}/outputs/csv`;
    container.append(csv);
  }
}

async function showOutput(kind) {
  if (!state.document) return;
  const current = state.document;
  const args = {...current.input};
  if (state.observation) args.observation = state.observation.id;
  if (kind === "gate") args.frame = state.selectedGate;
  const response = await api(assetURL(`/outputs/${kind}`), init("POST", args));
  const file = await response.blob();
  if (state.document !== current) return;
  clearOutput();
  state.outputURL = URL.createObjectURL(file);
  const media = node(kind === "wav" ? "audio" : "img");
  if (kind === "wav") media.controls = true;
  else media.alt = `Derived ${kind} proof from original pixels`;
  media.src = state.outputURL;
  const download = node("a", "button subtle", "Save output ↓");
  download.href = state.outputURL;
  download.download = kind === "wav" ? "optical-sound.wav" : `${kind}-proof.png`;
  el("product-preview").append(media, download);
}

async function showPoint(point) {
  if (!state.asset) return;
  const number = ++state.pointSequence;
  state.lastPoint = point;
  repaint();
  const tool = state.tool.key;
  const advanced = ["point", "gate"].includes(state.tool.interaction) || tool === "motion";
  const args = advanced ? {...(state.document?.input || requestInputs()), point} : {point};
  if (tool === "motion") args.payload = state.document?.result?.payload || null;
  if (advanced && state.observation) args.observation = state.observation.id;
  const path = advanced ? `/probe/${tool}` : "/pixel";
  const answer = await fetchJson(assetURL(path), init("POST", args));
  if (number !== state.pointSequence) return;
  const pixel = advanced ? answer.original : answer;
  const panel = el("point-fields");
  panel.replaceChildren();
  const record = {
    x: pixel.point.x, y: pixel.point.y, RGBA: pixel.pixel?.join(" / "),
    Luma: pixel.luma, "Window mean": pixel.mean, Support: pixel.support,
  };
  if (advanced) {
    const extra = answer.measure;
    if (tool === "frames") {
      record.Gate = extra?.number;
      if (extra?.number) chooseGate(extra.number);
    }
    if (tool === "width") Object.assign(record, {"Width": extra?.width, "Shrink %": extra?.shrink_percent});
    if (tool === "exposure") Object.assign(record, {"Relative D": extra?.stats.relative_density, "P95": extra?.stats.high_luma});
    if (tool === "splices") Object.assign(record, {"Indication x": extra?.peak?.x, "Strength": extra?.peak?.strength});
    if (tool === "sound") Object.assign(record, {"Sample": extra?.sample, "Track y": extra?.track_y});
    if (tool === "compare") Object.assign(record, {
      "Reference x": extra?.comparison?.x, "Reference y": extra?.comparison?.y, "Difference": extra?.raw_difference,
    });
    if (tool === "wedge") Object.assign(record, {"Wedge step": extra?.step, "Measured D": extra?.density});
    if (tool === "motion" && extra) {
      Object.assign(record, {
        Gate: extra.gate, "Retest x": extra.x, "Retest y": extra.y,
        Match: extra.score, "Step x": extra.step_x, "Step y": extra.step_y,
      });
      if (extra.detail) record["Retest note"] = extra.detail;
    }
  }
  for (const [name, value] of Object.entries(record)) {
    const item = node("span", "", `${name} `);
    item.append(node("strong", "", valueText(value)));
    panel.append(item);
  }
  el("point-reading").hidden = false;
}

async function loadObservations() {
  if (!state.asset || !state.tool) return;
  const identity = state.asset.id;
  const key = state.tool.key;
  const items = (await fetchJson(assetURL(`/observations?tool=${key}`))).observations;
  if (state.asset.id !== identity || state.tool.key !== key) return;
  el("saved-count").textContent = String(items.length);
  const container = el("record-list");
  container.replaceChildren();
  for (const record of items) {
    const row = node("div", "record-line");
    const title = button(record.title + (record.adopted ? " · Adopted" : ""), () => {
      fetchJson(`/api/observations/${record.id}`).then(restoreReading).catch(report);
    }, "button subtle");
    const adopt = button(record.adopted ? "Release adoption" : "Adopt reading", () => {
      changeAdoption(record).catch(report);
    }, "button subtle");
    row.append(title, adopt);
    if (record.note) row.append(node("span", "", record.note));
    container.append(row);
  }
}

function restoreReading(record) {
  if (record.asset !== state.asset.id || record.tool !== state.tool.key) return;
  state.readSequence++;
  state.pointSequence++;
  state.observation = record;
  state.document = record.document;
  state.box = record.document.input.box;
  state.zones = record.document.input.zones;
  state.selectedGate = record.document.result.payload.gates?.[0]?.number ?? null;
  state.plot = 0;
  clearOutput();
  state.coords = defaultCoordinates(state.tool);
  for (const key of ["start", "end", "anchor", "anchor_end"]) {
    if (record.document.input.options[key]) state.coords[key] = record.document.input.options[key];
  }
  el("reading-title").value = record.title;
  el("reading-note").value = record.note;
  el("run-reading").disabled = false;
  el("point-reading").hidden = true;
  notice("");
  renderScope();
  renderOptions(record.document.input.options);
  renderCoordinates();
  renderResult();
}

async function changeAdoption(record) {
  if (record.adopted) {
    await api(assetURL(`/adopted/${record.tool}`), {method: "DELETE"});
    if (state.observation?.id === record.id) {
      state.observation.adopted = false;
      renderResult();
    }
  } else {
    const adopted = await fetchJson(`/api/observations/${record.id}/adopt`, {method: "PUT"});
    restoreReading(adopted);
  }
  await loadObservations();
}

function toggleBoxMode(active) {
  state.boxMode = active;
  el("box-mode").setAttribute("aria-pressed", String(active));
  el("viewer-hint").textContent = interactionHint();
}

surface.addEventListener("pointerdown", (event) => {
  if (!state.asset || !state.boxMode) return;
  const point = originalPixel(surface, event, state.asset, state.orientation);
  state.drag = {start: point, end: point};
  surface.setPointerCapture(event.pointerId);
});
surface.addEventListener("pointermove", (event) => {
  if (!state.asset) return;
  const point = originalPixel(surface, event, state.asset, state.orientation);
  el("pointer-location").textContent = `x ${point.x}   y ${point.y}`;
  if (state.drag) {
    state.drag.end = point;
    repaint();
  }
});
surface.addEventListener("pointerup", (event) => {
  if (!state.asset) return;
  const point = originalPixel(surface, event, state.asset, state.orientation);
  if (state.drag) {
    state.box = arrangeBox(state.drag.start, point);
    state.drag = null;
    toggleBoxMode(false);
    renderScope();
    repaint();
    return;
  }
  if (state.pick) {
    state.coords[state.pick] = point;
    state.pick = null;
    el("viewer-hint").textContent = interactionHint();
    renderCoordinates();
    repaint();
    return;
  }
  if (state.tool.interaction === "anchor" && (!state.coords.anchor || !state.coords.anchor_end)) {
    state.coords[state.coords.anchor ? "anchor_end" : "anchor"] = point;
    el("viewer-hint").textContent = interactionHint();
    renderCoordinates();
    repaint();
    if (state.coords.anchor && state.coords.anchor_end) runReading().catch(report);
    return;
  }
  if (state.tool.interaction === "point" || state.tool.interaction === "gate") {
    state.coords.probe = point;
    renderCoordinates();
  }
  if (state.tool.key === "loupe") {
    runReading().catch(report);
    return;
  }
  showPoint(point).catch(report);
});
surface.addEventListener("pointercancel", () => {
  state.drag = null;
  repaint();
});
el("scan-image").addEventListener("load", repaint);
new ResizeObserver(repaint).observe(el("scan-wrap"));
new ResizeObserver(drawCurrentPlot).observe(el("plot-frame"));

el("tones").addEventListener("click", (event) => {
  const target = event.target.closest("[data-tone]");
  if (!target) return;
  state.tone = target.dataset.tone;
  setView();
});
el("orientation").addEventListener("change", (event) => {
  state.orientation = event.target.value;
  setView();
});
el("fit-view").addEventListener("click", () => { state.scale = "fit"; setView(); });
el("pixel-view").addEventListener("click", () => { state.scale = "native"; setView(); });
el("box-mode").addEventListener("click", () => toggleBoxMode(!state.boxMode));
el("overlays-toggle").addEventListener("click", () => {
  state.marks = !state.marks;
  el("overlays-toggle").setAttribute("aria-pressed", String(state.marks));
  el("overlays-toggle").textContent = state.marks ? "Marks on" : "Marks off";
  repaint();
});
el("plot-choice").addEventListener("change", (event) => { state.plot = Number(event.target.value); drawCurrentPlot(); });
el("inspection-form").addEventListener("submit", (event) => { event.preventDefault(); runReading().catch(report); });
el("full-box").addEventListener("click", () => {
  state.box = {x: 0, y: 0, width: state.asset.width, height: state.asset.height};
  renderScope();
  repaint();
});
el("zone-select").addEventListener("change", fillBand);
el("apply-zone").addEventListener("click", () => {
  try {
    state.zones[el("zone-select").value] = readBox("zone");
    notice("Band coordinates are set for the next run.");
  } catch (error) { report(error); }
});
el("save-setup").addEventListener("click", async () => {
  try {
    const setup = await fetchJson(assetURL("/setup"), init("PUT", {box: readBox("box"), zones: state.zones}));
    state.box = setup.box;
    state.zones = setup.zones;
    renderScope();
    repaint();
    notice("Inspection box and film bands kept for this original.");
  } catch (error) { report(error); }
});
el("demo-wedge").addEventListener("click", () => {
  state.box = {x: 22, y: 49, width: 70, height: 13};
  renderScope();
  runReading().catch(report);
});
el("download-docket").addEventListener("click", async () => {
  if (!state.asset) return;
  try {
    const response = await api(assetURL("/docket"), init("POST", {}));
    const link = node("a");
    link.href = URL.createObjectURL(await response.blob());
    link.download = "framecue-docket.pdf";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 5000);
  } catch (error) { report(error); }
});
el("upload-button").addEventListener("click", () => el("original-file").click());
el("original-file").addEventListener("change", async () => {
  const file = el("original-file").files[0];
  if (!file) return;
  const form = new FormData();
  form.append("original", file);
  try {
    const asset = await fetchJson("/api/assets", {method: "POST", body: form});
    await loadAssets();
    await openAsset(asset.id);
  } catch (error) { report(error); } finally { el("original-file").value = ""; }
});
el("save-reading").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!state.document) return notice("Run the tool before saving a reading.");
  const requests = {
    title: el("reading-title").value,
    note: el("reading-note").value,
  };
  try {
    if (state.observation) {
      const item = state.observation;
      const updated = await fetchJson(`/api/observations/${item.id}`, init("PATCH", {...requests, version: item.version}));
      state.observation = updated;
    } else {
      const current = state.document;
      const saved = await fetchJson(assetURL("/observations"), init("POST", {...current.input, ...requests}));
      if (state.document !== current) return;
      state.observation = saved;
    }
    paintOutputs();
    await loadObservations();
    notice("Reading saved with its original checksum and inspection settings.");
  } catch (error) { report(error); }
});

(async () => {
  state.tools = (await fetchJson("/api/tools")).tools;
  await loadAssets();
  const preferred = state.assets.find((item) => item.metadata.sample === "stairwell") || state.assets[0];
  if (preferred) await openAsset(preferred.id);
})().catch(report);
