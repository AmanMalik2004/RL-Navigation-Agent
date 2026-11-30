// GridPilot cockpit. All learning happens in Python (worker.js); this file draws it.

const $ = (selector) => document.querySelector(selector);
const SVG = "http://www.w3.org/2000/svg";
const WALL = 1, HAZARD = 2;
const SPEEDS = [
  { chunk: 1, wait: 350, label: "watch" },
  { chunk: 2, wait: 60, label: "steady" },
  { chunk: 10, wait: 0, label: "fast" },
  { chunk: 50, wait: 0, label: "max" },
];
const STEPS = [[-1, 0], [0, 1], [1, 0], [0, -1]]; // up, right, down, left

const worker = new Worker("worker.js", { type: "module" });
const waiting = new Map();
let nextId = 1;

let snap = null; // latest state from Python
let history = []; // [return, steps, arrived] per episode
let marks = []; // episodes after which the map was edited
let traces = []; // kept runs: { label, points }
let training = false;
let flying = null; // { path, at }
let flightToken = 0;

const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const frame = () => new Promise((resolve) => requestAnimationFrame(resolve));

function rpc(command) {
  return new Promise((resolve, reject) => {
    const id = nextId++;
    waiting.set(id, { resolve, reject });
    worker.postMessage({ id, command });
  });
}

function say(text, isError = false) {
  $("#message").textContent = text;
  $("#message").classList.toggle("error", isError);
}

function lamp(selector, text, colour = "") {
  const node = $(selector);
  node.textContent = text;
  node.className = `lamp ${colour}`;
}

worker.onmessage = ({ data }) => {
  if (data.status) { say(data.status); lamp("#lamp-engine", "LOADING", "amber"); return; }
  if (data.failed) {
    say(`Python could not start: ${data.failed}. An internet connection is needed for the first load.`, true);
    lamp("#lamp-engine", "FAILED", "red");
    return;
  }
  if (data.ready) { start(); return; }
  const call = waiting.get(data.id);
  if (!call) return;
  waiting.delete(data.id);
  if (data.reply.ok) call.resolve(data.reply);
  else call.reject(new Error(data.reply.error));
};
worker.onerror = (event) => say(`Worker error: ${event.message}`, true);

// ---------- drawing the map ----------

const canvas = $("#map");
const context = canvas.getContext("2d");
let cellSize = 40;

function centre(state) {
  const { cols } = snap.world;
  return [((state % cols) + 0.5) * cellSize, (Math.floor(state / cols) + 0.5) * cellSize];
}

function shadeColour(t) {
  // one hue, dark to bright: more is brighter
  const mix = (a, b) => Math.round(a + (b - a) * t);
  return `rgb(${mix(12, 30)}, ${mix(22, 170)}, ${mix(38, 205)})`;
}

function polyline(states, colour, width, dash = []) {
  if (states.length < 2) return;
  context.save();
  context.strokeStyle = colour;
  context.lineWidth = width;
  context.lineJoin = context.lineCap = "round";
  context.setLineDash(dash);
  context.beginPath();
  states.forEach((s, i) => {
    const [x, y] = centre(s);
    if (i) context.lineTo(x, y);
    else context.moveTo(x, y);
  });
  context.stroke();
  context.restore();
}

function plane(x, y, angle, size) {
  context.save();
  context.translate(x, y);
  context.rotate(angle);
  context.fillStyle = "#ffffff";
  context.strokeStyle = "#000000";
  context.lineWidth = 1.5;
  context.beginPath();
  context.moveTo(0, -size);
  context.lineTo(size * 0.75, size * 0.85);
  context.lineTo(0, size * 0.45);
  context.lineTo(-size * 0.75, size * 0.85);
  context.closePath();
  context.fill();
  context.stroke();
  context.restore();
}

function draw() {
  if (!snap) return;
  const { rows, cols, cells, start, goal } = snap.world;
  const available = Math.max(200, canvas.parentElement.clientWidth - 20);
  cellSize = Math.max(8, Math.min(58, Math.floor(Math.min(available / cols, 600 / rows))));
  const ratio = devicePixelRatio || 1;
  canvas.width = cols * cellSize * ratio;
  canvas.height = rows * cellSize * ratio;
  canvas.style.width = `${cols * cellSize}px`;
  context.setTransform(ratio, 0, 0, ratio, 0, 0);

  const shade = document.querySelector("input[name=shade]:checked").value;
  const known = snap.values.filter((v) => v !== null);
  const low = Math.min(...known), high = Math.max(...known);
  const busiest = Math.log1p(Math.max(...snap.visits));

  cells.forEach((kind, s) => {
    const x = (s % cols) * cellSize, y = Math.floor(s / cols) * cellSize;
    let fill = "#0c1626";
    if (shade === "value" && snap.values[s] !== null && kind === 0) {
      fill = shadeColour(high > low ? (snap.values[s] - low) / (high - low) : 0.5);
    } else if (shade === "visits" && busiest && kind === 0) {
      fill = shadeColour(Math.log1p(snap.visits[s]) / busiest);
    }
    context.fillStyle = kind === WALL ? "#3a4456" : fill;
    context.fillRect(x, y, cellSize - 1, cellSize - 1);
    if (kind === HAZARD) {
      context.save();
      context.beginPath();
      context.rect(x, y, cellSize - 1, cellSize - 1);
      context.clip();
      context.fillStyle = "#3b1414";
      context.fillRect(x, y, cellSize, cellSize);
      context.strokeStyle = "#ff5a4f";
      context.lineWidth = Math.max(2, cellSize / 10);
      for (let o = -cellSize; o < cellSize * 2; o += cellSize / 2.5) {
        context.beginPath();
        context.moveTo(x + o, y + cellSize);
        context.lineTo(x + o + cellSize, y);
        context.stroke();
      }
      context.restore();
    }
  });

  if ($("#show-policy").checked && cellSize >= 14) {
    context.strokeStyle = "rgba(230, 237, 245, .72)";
    context.lineWidth = 1.5;
    snap.policy.forEach((action, s) => {
      if (action === null || cells[s] !== 0 || s === goal) return;
      const [x, y] = centre(s);
      const [dr, dc] = STEPS[action];
      const r = cellSize * 0.17;
      // a chevron pointing the way the agent would go
      context.beginPath();
      context.moveTo(x - dr * r - dc * r * 0.3, y - dc * r - dr * r * 0.3);
      context.lineTo(x + dc * r, y + dr * r);
      context.lineTo(x + dr * r - dc * r * 0.3, y + dc * r - dr * r * 0.3);
      context.stroke();
    });
  }

  const result = snap.evaluation;
  if ($("#show-shortest").checked) polyline(result.shortest_route, "#3ddc84", Math.max(2, cellSize / 14), [cellSize / 5, cellSize / 5]);
  if ($("#show-route").checked && result.route.length > 1) {
    context.globalAlpha = result.reached ? 1 : 0.45;
    polyline(result.route, "#ff5ce1", Math.max(2.5, cellSize / 9));
    context.globalAlpha = 1;
  }

  const [sx, sy] = centre(start);
  context.strokeStyle = "#35d0ee";
  context.lineWidth = 2;
  context.strokeRect(sx - cellSize * 0.36, sy - cellSize * 0.36, cellSize * 0.72, cellSize * 0.72);
  const [gx, gy] = centre(goal);
  context.fillStyle = "#3ddc84";
  context.beginPath();
  [[0, -0.42], [0.11, -0.11], [0.42, 0], [0.11, 0.11], [0, 0.42], [-0.11, 0.11], [-0.42, 0], [-0.11, -0.11]]
    .forEach(([dx, dy], i) => context[i ? "lineTo" : "moveTo"](gx + dx * cellSize, gy + dy * cellSize));
  context.closePath();
  context.fill();

  const at = flying ? flying.path[flying.at] : start;
  let heading = 0;
  if (flying && flying.path.length > 1) {
    const from = flying.path[Math.max(0, flying.at - 1)], to = flying.path[Math.max(1, flying.at)];
    const [ax, ay] = centre(from), [bx, by] = centre(to);
    if (ax !== bx || ay !== by) heading = Math.atan2(bx - ax, ay - by);
  }
  const [px, py] = centre(at);
  plane(px, py, heading, cellSize * 0.3);
}

// ---------- instruments and recorder ----------

function smooth(values, window = 25) {
  let sum = 0;
  return values.map((v, i) => {
    sum += v;
    if (i >= window) sum -= values[i - window];
    return sum / Math.min(i + 1, window);
  });
}

function thin(points, limit = 400) {
  if (points.length <= limit) return points.map((v, i) => [i + 1, v]);
  const stride = points.length / limit;
  const out = [];
  for (let i = 0; i < limit; i++) {
    const index = Math.floor(i * stride);
    out.push([index + 1, points[index]]);
  }
  out.push([points.length, points[points.length - 1]]);
  return out;
}

function svg(tag, attributes = {}, text) {
  const node = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attributes)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
}

function drawChart() {
  const chart = $("#chart");
  const W = 900, H = 230, L = 46, R = 12, T = 10, B = 24;
  const live = smooth(history.map((h) => h[1]));
  const series = [...traces.map((t, i) => ({ css: `t${i}`, label: t.label, values: t.points })), { css: "live", label: "now", values: live }]
    .filter((s) => s.values.length);
  const length = Math.max(100, ...series.map((s) => s.values.length));
  const top = Math.max(100, ...series.flatMap((s) => s.values));
  const bottom = 1;
  const x = (n) => L + ((n - 1) / (length - 1)) * (W - L - R);
  const y = (v) => T + (1 - Math.log(Math.max(v, bottom) / bottom) / Math.log(top / bottom)) * (H - T - B);

  const nodes = [];
  for (const tick of [1, 10, 100, 1000, 10000].filter((t) => t <= top)) {
    nodes.push(svg("line", { class: "grid", x1: L, x2: W - R, y1: y(tick), y2: y(tick) }));
    nodes.push(svg("text", { x: L - 6, y: y(tick) + 4, "text-anchor": "end" }, String(tick)));
  }
  for (let i = 0; i <= 4; i++) {
    const n = Math.max(1, Math.round((length / 4) * i));
    nodes.push(svg("text", { x: x(n), y: H - 6, "text-anchor": i === 4 ? "end" : "middle" }, String(n)));
  }
  for (const mark of marks) nodes.push(svg("line", { class: "mark", x1: x(mark || 1), x2: x(mark || 1), y1: T, y2: H - B }));
  for (const s of series) {
    const d = thin(s.values).map(([n, v], i) => `${i ? "L" : "M"}${x(n).toFixed(1)},${y(v).toFixed(1)}`).join("");
    nodes.push(svg("path", { class: s.css, d }));
  }
  const cross = svg("line", { class: "cross", y1: T, y2: H - B, visibility: "hidden" });
  const overlay = svg("rect", { x: L, y: T, width: W - L - R, height: H - T - B, fill: "transparent" });
  overlay.addEventListener("pointermove", (event) => {
    if (!series.length) return;
    const box = chart.getBoundingClientRect();
    const n = Math.max(1, Math.min(length, Math.round(1 + (((event.clientX - box.left) / box.width) * W - L) / (W - L - R) * (length - 1))));
    cross.setAttribute("x1", x(n));
    cross.setAttribute("x2", x(n));
    cross.setAttribute("visibility", "visible");
    const lines = series.filter((s) => n <= s.values.length).map((s) => `${s.label}: ${Math.round(s.values[n - 1])} steps`);
    const tip = $("#tooltip");
    tip.textContent = [`episode ${n}`, ...lines].join("\n");
    tip.hidden = false;
    tip.style.left = `${Math.min(event.clientX + 14, innerWidth - tip.offsetWidth - 8)}px`;
    tip.style.top = `${event.clientY + 14}px`;
  });
  overlay.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); $("#tooltip").hidden = true; });
  chart.replaceChildren(...nodes, cross, overlay);

  $("#legend").replaceChildren(...series.map((s) => {
    const item = document.createElement("span");
    item.className = s.css;
    item.textContent = s.label;
    return item;
  }));
  $("#keep").disabled = history.length < 30;
}

function instruments() {
  const result = snap.evaluation;
  const recent = history.slice(-100);
  $("#i-episode").textContent = snap.episode;
  $("#i-algorithm").textContent = `${snap.settings.algorithm}, ${snap.settings.shaping} shaping`;
  $("#i-arrivals").textContent = recent.length ? `${Math.round((100 * recent.filter((h) => h[2]).length) / recent.length)}%` : "--";
  $("#i-epsilon").textContent = snap.epsilon.toFixed(2);
  $("#i-epsilon-bar").style.width = `${snap.epsilon * 100}%`;
  $("#i-shortest").textContent = result.shortest ?? "none";
  if (snap.world.slip && snap.episode) {
    $("#i-route").textContent = `${Math.round(result.success_rate * 100)}%`;
    $("#i-shortest").textContent = `${Math.round(result.best_success_rate * 100)}%`;
    $("#i-verdict").textContent = "arrivals in wind: learned / best possible";
  } else {
    $("#i-route").textContent = result.reached ? result.length : "--";
    $("#i-verdict").textContent = !snap.episode ? "not learned yet"
      : !result.reached ? "the learned route does not arrive yet"
        : result.optimal ? "optimal: no shorter route exists" : `${result.length - result.shortest} steps longer than needed`;
  }
  $("#lamp-terrain").hidden = result.shortest !== null;
  if (result.shortest === null) lamp("#lamp-terrain", "NO ROUTE EXISTS", "red");
}

function refresh(reply) {
  snap = reply;
  draw();
  instruments();
}

// ---------- actions ----------

function setControls() {
  const busy = flying !== null && flying.running;
  for (const id of ["#engage", "#fly", "#step", "#reset", "#new-map"]) $(id).disabled = false;
  $("#step").disabled = $("#fly").disabled = training || busy;
  $("#engage").textContent = training ? "HOLD" : "ENGAGE TRAINING";
  $("#engage").classList.toggle("on", training);
}

function landFlight() {
  flightToken++;
  flying = null;
}

async function train(episodes) {
  const reply = await rpc({ cmd: "train", episodes });
  history.push(...reply.episodes);
  refresh(reply);
  drawChart();
}

async function engage() {
  if (training) { training = false; return; }
  const target = Math.max(50, Number($("#target").value) || 1000);
  if (snap.episode >= target) { say(`Already at ${snap.episode} episodes. Raise “stop after” or wipe the memory.`); return; }
  training = true;
  landFlight();
  setControls();
  lamp("#lamp-mode", "TRAINING", "cyan");
  say("Training. You can paint new walls while it learns.");
  try {
    while (training && snap.episode < target) {
      const speed = SPEEDS[Number($("#speed").value)];
      await train(Math.min(speed.chunk, target - snap.episode));
      await frame();
      if (speed.wait) await pause(speed.wait);
    }
    const done = snap.episode >= target;
    say(done ? "Training complete. Fly the route." : "Holding.");
  } catch (error) {
    say(error.message, true);
  }
  training = false;
  lamp("#lamp-mode", "STANDBY");
  setControls();
}

async function fly() {
  try {
    const reply = await rpc({ cmd: "fly" });
    if (reply.flight.length < 2) { say("The agent has learned nothing to fly yet. Train first.", true); return; }
    const token = ++flightToken;
    flying = { path: reply.flight, at: 0, running: true };
    setControls();
    lamp("#lamp-mode", "FLYING", "magenta");
    for (let i = 0; i < reply.flight.length; i++) {
      if (token !== flightToken) return;
      flying.at = i;
      draw();
      await pause(Math.max(40, Math.min(220, 4000 / reply.flight.length)));
    }
    flying.running = false;
    setControls();
    const steps = reply.flight.length - 1;
    if (reply.arrived) {
      lamp("#lamp-mode", "ARRIVED", "green");
      say(`Arrived in ${steps} steps (reward ${reply.reward}).`);
    } else {
      lamp("#lamp-mode", "LOST", "red");
      say(`Did not arrive: stopped after ${steps} steps. It needs more training.`, true);
    }
  } catch (error) {
    say(error.message, true);
  }
}

function clearRun(keepTraces) {
  training = false;
  landFlight();
  history = [];
  marks = [];
  if (!keepTraces) traces = [];
  lamp("#lamp-mode", "STANDBY");
}

async function configure() {
  const changes = {
    algorithm: $("#algorithm").value,
    shaping: $("#shaping").value,
    alpha: Number($("#alpha").value),
    gamma: Number($("#gamma").value),
    epsilon_decay: Number($("#epsilon_decay").value),
  };
  try {
    clearRun(true);
    refresh(await rpc({ cmd: "configure", ...changes }));
    say("New settings: the agent starts from nothing.");
  } catch (error) {
    say(error.message, true);
  }
  drawChart();
  setControls();
}

async function newMap() {
  const command = {
    cmd: "new_world",
    preset: $("#preset").value,
    rows: Number($("#rows").value),
    cols: Number($("#cols").value),
    density: Number($("#density").value),
    slip: Number($("#slip").value),
  };
  if ($("#seed").value !== "") command.seed = Number($("#seed").value);
  try {
    clearRun(false);
    const reply = await rpc(command);
    refresh(reply);
    $("#map-name").textContent = `${command.preset} ${command.rows}×${command.cols} · seed ${reply.seed}`;
    say("New map ready.");
  } catch (error) {
    say(error.message, true);
  }
  drawChart();
  setControls();
}

// ---------- painting ----------

let painting = false;
let lastPainted = -1;

async function paint(event) {
  if (!snap) return;
  const box = canvas.getBoundingClientRect();
  const { rows, cols } = snap.world;
  const col = Math.floor(((event.clientX - box.left) / box.width) * cols);
  const row = Math.floor(((event.clientY - box.top) / box.height) * rows);
  if (col < 0 || col >= cols || row < 0 || row >= rows) return;
  const cell = row * cols + col;
  if (cell === lastPainted) return;
  lastPainted = cell;
  const kind = document.querySelector("input[name=tool]:checked").value;
  landFlight();
  try {
    refresh(await rpc({ cmd: "edit", cell, kind }));
    if (history.length && marks[marks.length - 1] !== history.length) marks.push(history.length);
    drawChart();
    if (!training) say("Map changed. The agent keeps what it knew: train again and watch it adapt.");
  } catch (error) {
    say(error.message, true);
  }
  setControls();
}

canvas.addEventListener("pointerdown", (event) => { painting = true; lastPainted = -1; canvas.setPointerCapture(event.pointerId); paint(event); });
canvas.addEventListener("pointermove", (event) => {
  if (painting && !["start", "goal"].includes(document.querySelector("input[name=tool]:checked").value)) paint(event);
});
canvas.addEventListener("pointerup", () => { painting = false; });
canvas.addEventListener("pointercancel", () => { painting = false; });

// ---------- logbook ----------

function table(head, rows, highlight) {
  const element = (tag, text, css) => {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (css) node.className = css;
    return node;
  };
  const wrap = element("div", undefined, "table-wrap");
  const t = element("table");
  const header = element("tr");
  const numeric = (value) => /^[-\d.\s/%]+$/.test(String(value));
  t.append(header);
  rows.forEach((row, index) => {
    const tr = element("tr", undefined, highlight?.(index) ? "good" : "");
    row.forEach((c, i) => tr.append(element("td", String(c), numeric(c) ? "num" : "")));
    t.append(tr);
  });
  wrap.append(t);
  return wrap;
}

async function logbook() {
  try {
    const response = await fetch("eval/benchmark.json");
    if (!response.ok) return;
    const data = await response.json();
    const heading = (text) => Object.assign(document.createElement("h3"), { textContent: text });
    const note = (text) => Object.assign(document.createElement("p"), { textContent: text, className: "hint" });
    const effect = data.shaping_effect;
    const first = data.learners[0];
    $("#logbook").replaceChildren(
      heading("Does the reward change what is optimal?"),
      note("Every map solved exactly under each reward with value iteration, no learning involved. A shaped reward is only safe if its best policy is still the shortest route."),
      table(["Maps", "Shaping", "Best policy never arrives", "Best policy takes a longer route"],
        effect.map((r) => [`${r.maps} ${r.maps_kind}`, r.shaping, `${r.never_arrives} / ${r.maps}`, r.longer_route]),
        (i) => effect[i].longer_route + effect[i].never_arrives === 0),
      heading("Cliff walk: safe or bold?"),
      note(`${data.cliff[0].seeds} seeds, ${data.cliff[0].episodes} episodes, exploration fixed at 10%.`),
      table(["Algorithm", "Reward while training (last 100)", "Final route length"],
        data.cliff.map((r) => [r.algorithm, r.return_while_training, r.route_length ?? "--"])),
      heading("Which learner finds the shortest route?"),
      note(`${first.maps} random 10×10 maps, ${first.episodes} episodes each. The greedy route was checked every 10 episodes, so 10 is the fastest possible.`),
      table(["Algorithm", "Shaping", "Ends on a shortest route", "Median episodes to first find it", "Mean reward per episode"],
        data.learners.map((r) => [r.algorithm, r.shaping, `${r.optimal} / ${r.maps}`, r.median_episodes ?? "--", r.mean_return]),
        (i) => data.learners[i].optimal === data.learners[i].maps));
  } catch {
    /* the logbook is optional */
  }
}

// ---------- wiring ----------

function outputs() {
  for (const input of document.querySelectorAll(".field input[type=range]")) {
    const out = input.parentElement.querySelector("output");
    const value = Number(input.value);
    if (input.id === "speed") out.textContent = SPEEDS[value].label;
    else if (input.id === "density" || input.id === "slip") out.textContent = `${Math.round(value * 100)}%`;
    else out.textContent = String(value);
  }
}

$("#engage").addEventListener("click", engage);
$("#step").addEventListener("click", async () => {
  landFlight();
  try {
    await train(1);
    const [reward, steps, arrived] = history[history.length - 1];
    say(`Episode ${snap.episode}: ${steps} steps, reward ${reward}, ${arrived ? "arrived" : "did not arrive"}.`);
  } catch (error) { say(error.message, true); }
});
$("#fly").addEventListener("click", fly);
$("#reset").addEventListener("click", async () => {
  clearRun(true);
  refresh(await rpc({ cmd: "reset_agent" }));
  drawChart();
  setControls();
  say("Memory wiped.");
});
$("#new-map").addEventListener("click", newMap);
$("#keep").addEventListener("click", () => {
  const label = `${$("#algorithm").value}, ${$("#shaping").value}`;
  traces.push({ label, points: smooth(history.map((h) => h[1])) });
  if (traces.length > 3) traces.shift();
  drawChart();
  say(`Kept “${label}”. Change a setting and train again to compare.`);
});
for (const id of ["#algorithm", "#shaping", "#alpha", "#gamma", "#epsilon_decay"]) $(id).addEventListener("change", configure);
document.querySelectorAll(".field input[type=range]").forEach((input) => input.addEventListener("input", outputs));
document.querySelectorAll("input[name=shade], .layers input[type=checkbox]").forEach((input) => input.addEventListener("change", draw));
addEventListener("resize", draw);

async function start() {
  lamp("#lamp-engine", "PYTHON OK", "green");
  await newMap();
  say("Ready. Press ENGAGE TRAINING, then FLY THE ROUTE.");
}

outputs();
drawChart();
logbook();
