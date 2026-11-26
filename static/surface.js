const colors = {mint: "#a9f5d1", amber: "#efb17c", violet: "#c8a6f4", ghost: "#a9b6af96"};

export function transform(point, width, height, orientation) {
  let {x, y} = point;
  if (orientation === "mirror" || orientation === "rotate") x = width - 1 - x;
  if (orientation === "flip" || orientation === "rotate") y = height - 1 - y;
  return {x, y};
}

export function originalPixel(target, event, size, orientation) {
  const rect = target.getBoundingClientRect();
  const scaleX = size.width / rect.width;
  const scaleY = size.height / rect.height;
  const x = Math.max(0, Math.min(size.width - 1, Math.floor((event.clientX - rect.left) * scaleX)));
  const y = Math.max(0, Math.min(size.height - 1, Math.floor((event.clientY - rect.top) * scaleY)));
  return transform({x, y}, size.width, size.height, orientation);
}

function fitCanvas(target) {
  const rect = target.getBoundingClientRect();
  const width = rect.width;
  const height = rect.height;
  if (!width || !height) return null;
  const resolution = Math.min(3, window.devicePixelRatio || 1);
  const size = [Math.round(width * resolution), Math.round(height * resolution)];
  if (target.width !== size[0] || target.height !== size[1]) {
    target.width = size[0];
    target.height = size[1];
  }
  const context = target.getContext("2d");
  context.setTransform(resolution, 0, 0, resolution, 0, 0);
  context.clearRect(0, 0, width, height);
  return {context, width, height};
}

function label(context, pale, x, y, text) {
  if (!text) return;
  context.font = "10px monospace";
  const measured = context.measureText(text).width + 8;
  const top = Math.max(2, y - 17);
  context.fillStyle = "#101720e8";
  context.fillRect(x, top, measured, 15);
  context.fillStyle = pale;
  context.fillText(text, x + 4, top + 10);
}

export function arrangeBox(a, b) {
  return {
    x: Math.min(a.x, b.x),
    y: Math.min(a.y, b.y),
    width: Math.abs(a.x - b.x) + 1,
    height: Math.abs(a.y - b.y) + 1,
  };
}

export function drawOverlay(target, state) {
  const canvas = fitCanvas(target);
  if (!canvas || !state.asset) return;
  const {context, width, height} = canvas;
  const source = state.asset;
  const sx = width / source.width;
  const sy = height / source.height;
  const map = (x, y) => {
    const point = transform({x, y}, source.width, source.height, state.orientation);
    return [(point.x + .5) * sx, (point.y + .5) * sy];
  };
  const items = [];
  if (state.marks && state.document) items.push(...state.document.result.overlays);
  if (state.selectedGate && state.document?.result.tool === "frames" && state.marks) {
    const gate = state.document.result.payload.gates.find((item) => item.number === state.selectedGate);
    if (gate) items.push({kind: "rect", tone: "amber", box: gate.box, label: "Selected"});
  }
  const {box, drag} = state;
  if (box && (box.width !== source.width || box.height !== source.height)) items.push({kind: "rect", tone: "ghost", box});
  if (drag) items.push({kind: "rect", tone: "amber", box: arrangeBox(drag.start, drag.end)});
  if (state.lastPoint) items.push({kind: "point", tone: "amber", ...state.lastPoint});
  for (const [id, point] of Object.entries(state.coords)) {
    const title = {start: "A", end: "B", anchor: "First", anchor_end: "Last"}[id] || "";
    if (point && id !== "probe") items.push({kind: "point", tone: "violet", ...point, label: title});
  }
  context.save();
  context.lineJoin = "round";
  for (const item of items) {
    const tint = colors[item.tone] || colors.mint;
    context.strokeStyle = tint;
    context.lineWidth = item.tone === "ghost" ? 1 : 1.25;
    context.setLineDash(item.tone === "ghost" ? [4, 3] : []);
    if (item.kind === "rect") {
      const {x, y, width: w, height: h} = item.box;
      const [ax, ay] = map(x, y);
      const [bx, by] = map(x + w - 1, y + h - 1);
      const left = Math.min(ax, bx) - sx / 2;
      const top = Math.min(ay, by) - sy / 2;
      context.strokeRect(left, top, Math.abs(bx - ax) + sx, Math.abs(by - ay) + sy);
      label(context, tint, left + 3, top + 18, item.label);
    } else if (item.kind === "point") {
      const [x, y] = map(item.x, item.y);
      context.beginPath();
      context.arc(x, y, 3.1, 0, Math.PI * 2);
      context.stroke();
      label(context, tint, x + 4, y - 1, item.label);
    } else if (item.kind === "line" && item.points.length) {
      const points = item.points.map(([x, y]) => map(x, y));
      context.beginPath();
      points.forEach(([x, y], index) => index ? context.lineTo(x, y) : context.moveTo(x, y));
      context.stroke();
      label(context, tint, points[0][0], points[0][1] + 11, item.label);
    }
  }
  context.restore();
}

function range(values, fallback) {
  if (!values.length) return fallback;
  const lower = Math.min(...values);
  const upper = Math.max(...values);
  if (lower === upper) return [lower - .5, upper + .5];
  return [lower, upper];
}

function axisLabel(value, format) {
  if (format === "integer") return String(Math.round(value));
  if (Math.abs(value) > 10 || Number.isInteger(value)) return String(+value.toFixed(1));
  return String(+value.toFixed(3));
}

export function drawChart(target, input) {
  const surface = fitCanvas(target);
  if (!surface || !input) return;
  const {context, width, height} = surface;
  const series = input.points.filter(([x, y]) => Number.isFinite(x) && Number.isFinite(y));
  const [xmin, xmax] = range(input.points.map(([x]) => x).filter(Number.isFinite), [0, 1]);
  const [ymin, ymax] = range(series.map(([, y]) => y), [0, 1]);
  const left = Math.min(46, width * .16);
  const top = 12;
  const right = width - 14;
  const bottom = height - 24;
  const projectX = (x) => left + (right - left) * (x - xmin) / (xmax - xmin);
  const projectY = (y) => bottom - (bottom - top) * (y - ymin) / (ymax - ymin);
  context.font = "10px monospace";
  context.strokeStyle = "#2b3945";
  context.fillStyle = "#a1b0b2";
  for (let i = 0; i < 5; i++) {
    const y = ymin + (ymax - ymin) * i / 4;
    const screen = projectY(y);
    context.beginPath();
    context.moveTo(left, screen);
    context.lineTo(right, screen);
    context.stroke();
    context.fillText(axisLabel(y, input.format), 6, screen + 3);
  }
  for (let i = 0; i < 6; i++) {
    const x = xmin + (xmax - xmin) * i / 5;
    const text = axisLabel(x);
    const align = Math.min(width - context.measureText(text).width - 2, projectX(x) - 4);
    context.fillText(text, align, bottom + 16);
  }
  context.strokeStyle = colors[input.tone] || colors.mint;
  context.lineWidth = 1.65;
  context.beginPath();
  let started = false;
  for (const [x, y] of input.points) {
    if (!Number.isFinite(y)) {
      started = false;
      continue;
    }
    if (started) context.lineTo(projectX(x), projectY(y));
    else context.moveTo(projectX(x), projectY(y));
    started = true;
  }
  context.stroke();
  if (series.length <= 45) {
    context.fillStyle = context.strokeStyle;
    for (const [x, y] of series) {
      context.beginPath();
      context.arc(projectX(x), projectY(y), 2, 0, 2 * Math.PI);
      context.fill();
    }
  }
}
