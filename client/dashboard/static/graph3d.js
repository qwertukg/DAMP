"use strict";
// Граф иерархии обученного цикла в 3D (вне статьи: показ). Ярусы снизу вверх: биты детекторов кодера кругов уровня 0,
// точки карт уровней 0…N (место на ярусе — клетка точки на своей карте; цвет уровня 0 — угол штриха, как на дашборде,
// выше — цифра), классы. Связи идут вниз — «из чего собран
// узел» (GET /api/graph); щелчок по узлу показывает его дерево вниз до битов и вверх до классов (у бита — только
// первый показанный ярус над ним: выше связи расходятся на весь граф). Щелчок по названию яруса скрывает его (и
// показывает снова): связи дерева идут напрямую в ближайший показанный ярус, минуя скрытые.

const $ = id => document.getElementById(id);
const HALF = 1.5;   // половина стороны яруса
const GAP = 0.6;    // расстояние между ярусами
const BG = [0x12 / 255, 0x14 / 255, 0x18 / 255];

function decode(text, Type) {
  const raw = atob(text);
  const bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  return new Type(bytes.buffer);
}

function hsl(h, s, l) {
  const k = n => (n + h / 30) % 12, a = s * Math.min(l, 1 - l);
  const f = n => l - a * Math.max(-1, Math.min(k(n) - 3, Math.min(9 - k(n), 1)));
  return [f(0), f(8), f(4)];
}

function hsv(h, s, v) {
  const f = n => { const k = (n + h / 60) % 6; return v - v * s * Math.max(0, Math.min(k, 4 - k, 1)); };
  return [f(5), f(3), f(1)];
}

// Цвета цифр — как на дашборде; цвета слоёв кругов — фиолетовый у верхнего (0, круг на всю картинку), красный у нижнего.
const CLASS = Array.from({length: 10}, (_, c) => hsl(c * 36, 0.85, 0.58));
const circleColour = (layer, layers) => hsv(271 * (1 - layer / Math.max(1, layers - 1)), 0.81, 0.89);

const S = {graph: null, tiers: [], start: [], total: 0, position: null, colour: null, size: null,
  yaw: 0.65, pitch: 0.32, dist: 9, target: [0, 0, 0], picked: null, lines: 0, marks: null, dirty: true};

// ---------------------------------------------------------------- загрузка
async function load() {
  for (;;) {
    let data;
    try {
      data = await (await fetch("/api/graph")).json();
    } catch (error) {
      $("progress").textContent = `сервер не отвечает: ${error}`;
      await new Promise(done => setTimeout(done, 2000));
      continue;
    }
    if (data.ready) return data;
    if (data.error) { $("progress").textContent = `граф не собран: ${data.error}`; return null; }
    $("progress").textContent = data.total
      ? `собираю граф: картинок ${data.done} из ${data.total} (обучающие картинки по одной через обученный цикл)`
      : "собираю граф: готовлю сборку…";
    await new Promise(done => setTimeout(done, 1000));
  }
}

function tierTitle(name) {
  if (name === "bits") return "биты детекторов";
  if (name === "classes") return "классы";
  if (name === "level0") return "уровень 0 — углопозиции";
  return `уровень ${name.slice(5)}`;
}

function prepare(data, model) {
  const tiers = data.tiers.map(tier => ({
    name: tier.name, count: tier.count,
    offsets: tier.offsets ? decode(tier.offsets, Uint32Array) : null,
    children: tier.children ? decode(tier.children, Uint32Array) : null,
    cells: tier.cells ? decode(tier.cells, Int16Array) : null, height: tier.height, width: tier.width,
    labels: tier.labels ? decode(tier.labels, Uint8Array) : null,
    picture: tier.picture ? decode(tier.picture, Int32Array) : null,
  }));
  const bits = data.bits;
  S.bits = {kind: decode(bits.kind, Uint8Array), layer: decode(bits.layer, Uint8Array), detector: decode(bits.detector, Int32Array),
    bit: decode(bits.bit, Int32Array), y: decode(bits.y, Float32Array), x: decode(bits.x, Float32Array),
    angle: decode(bits.angle, Float32Array), circleLayers: bits.circleLayers, angleLayers: bits.angleLayers,
    period: bits.anglePeriod, side: bits.side};
  S.pictureLabel = decode(data.pictureLabel, Uint8Array);
  S.pictureIndex = decode(data.pictureIndex, Int32Array);
  S.classes = data.classes;
  S.stats = data.stats;
  // Уровень 0 красится, как на дашборде: угол штриха точки, полный круг цвета на период угла (GET /api/model).
  const primary = model && model.primary;
  S.angle0 = primary ? decode(primary.angle, Float32Array) : null;
  S.period0 = primary ? primary.period : 0;
  // Связи вверх: обращение связей вниз яруса выше.
  for (let t = 0; t + 1 < tiers.length; t++) {
    const upper = tiers[t + 1], count = tiers[t].count;
    const begin = new Uint32Array(count + 1);
    for (let e = 0; e < upper.children.length; e++) begin[upper.children[e] + 1]++;
    for (let i = 0; i < count; i++) begin[i + 1] += begin[i];
    const fill = begin.slice(0, count), parents = new Uint32Array(upper.children.length);
    for (let p = 0; p < upper.count; p++) {
      for (let e = upper.offsets[p]; e < upper.offsets[p + 1]; e++) parents[fill[upper.children[e]]++] = p;
    }
    tiers[t].parentOffsets = begin;
    tiers[t].parents = parents;
  }
  S.tiers = tiers;
  S.hidden = tiers.map(() => false);
  S.stamp = tiers.map(tier => new Int32Array(tier.count));  // метки обхода через скрытые ярусы
  S.serial = 0;
  S.start = [];
  let total = 0;
  for (const tier of tiers) { S.start.push(total); total += tier.count; }
  S.total = total;
  S.position = new Float32Array(total * 3);
  S.colour = new Float32Array(total * 3);
  S.size = new Float32Array(total);
  tiers.forEach((tier, t) => place(tier, t));
  S.target = [0, (tiers.length - 1) * GAP / 2, 0];
  S.dist = Math.max(8, tiers.length * GAP * 1.9);
  showTiers();
}

function put(node, x, y, z, rgb, size) {
  S.position[node * 3] = x; S.position[node * 3 + 1] = y; S.position[node * 3 + 2] = z;
  S.colour[node * 3] = rgb[0]; S.colour[node * 3 + 1] = rgb[1]; S.colour[node * 3 + 2] = rgb[2];
  S.size[node] = size;
}

function place(tier, t) {
  const y = t * GAP, first = S.start[t];
  if (tier.name === "bits") {
    // Бит круга места — у центра своего круга (место на картинке), бит детектора угла — на кольце вокруг яруса по
    // середине своего участка угла; биты одного детектора — маленьким кругом вокруг его места.
    const b = S.bits, slot = new Map(), seen = new Map();
    for (let i = 0; i < tier.count; i++) {
      const key = `${b.kind[i]}:${b.layer[i]}:${b.detector[i]}`;
      slot.set(key, (slot.get(key) || 0) + 1);
    }
    for (let i = 0; i < tier.count; i++) {
      const key = `${b.kind[i]}:${b.layer[i]}:${b.detector[i]}`;
      const k = seen.get(key) || 0, n = slot.get(key);
      seen.set(key, k + 1);
      const turn = 2 * Math.PI * k / n;
      if (b.kind[i] === 0) {
        const scale = 2 * HALF * 0.9 / b.side, r = n > 1 ? 0.025 * HALF : 0;
        put(first + i, (b.x[i] - (b.side - 1) / 2) * scale + r * Math.cos(turn), y - 0.03 * b.layer[i],
            (b.y[i] - (b.side - 1) / 2) * scale + r * Math.sin(turn), circleColour(b.layer[i], b.circleLayers), 4);
      } else {
        const ring = HALF * 1.08 + 0.07 * HALF * b.layer[i] + 0.012 * HALF * k, a = 2 * Math.PI * b.angle[i] / b.period;
        // Детекторы угла стоят на кругах нижнего слоя — их цвет красный.
        put(first + i, ring * Math.cos(a), y, ring * Math.sin(a), circleColour(b.circleLayers - 1, b.circleLayers), 4);
      }
    }
    return;
  }
  if (tier.name === "classes") {
    for (let i = 0; i < tier.count; i++) {
      const a = 2 * Math.PI * i / tier.count, c = S.classes[i];
      put(first + i, 0.6 * HALF * Math.cos(a), y, 0.6 * HALF * Math.sin(a), CLASS[c % 10], 16);
    }
    return;
  }
  const scale = 2 * HALF / Math.max(tier.height, tier.width);
  const byAngle = tier.name === "level0" && S.angle0 && S.angle0.length === tier.count;
  for (let i = 0; i < tier.count; i++) {
    const cy = tier.cells[2 * i], cx = tier.cells[2 * i + 1];
    const rgb = byAngle ? hsl((((S.angle0[i] / S.period0) * 360) % 360 + 360) % 360, 0.95, 0.60) : CLASS[tier.labels[i] % 10];
    put(first + i, (cx - (tier.width - 1) / 2) * scale, y, (cy - (tier.height - 1) / 2) * scale, rgb, 2.5);
  }
}

function showTiers() {
  const rows = ["<tr><th>ярус</th><th>узлов</th><th>связей вниз</th></tr>"];
  for (let t = S.tiers.length - 1; t >= 0; t--) {
    const tier = S.tiers[t];
    rows.push(`<tr><td class="toggle" data-tier="${t}" title="Щелчок — скрыть ярус (связи пойдут мимо него) или показать снова">` +
      `${tierTitle(tier.name)}</td><td>${tier.count.toLocaleString("ru")}</td>` +
      `<td>${tier.children ? tier.children.length.toLocaleString("ru") : "—"}</td></tr>`);
  }
  $("tiers").innerHTML = rows.join("");
  $("tiers").hidden = false;
  $("progress").textContent = `обучающих картинок: ${S.stats.pictures}`;
  const tags = $("tags");
  tags.innerHTML = S.tiers.map((tier, t) => `<div class="tag toggle" id="tag${t}" data-tier="${t}" ` +
    `title="Щелчок — скрыть ярус (связи пойдут мимо него) или показать снова">${tierTitle(tier.name)}</div>`).join("");
  document.querySelectorAll(".toggle").forEach(item => item.addEventListener("click", () => toggle(Number(item.dataset.tier))));
}

function toggle(t) {
  // Скрыть ярус или показать снова: его узлы не рисуются и не выбираются, связи дерева идут мимо него.
  S.hidden[t] = !S.hidden[t];
  document.querySelectorAll(`.toggle[data-tier="${t}"]`).forEach(item => item.classList.toggle("off", S.hidden[t]));
  if (S.picked !== null) select(S.hidden[tierOf(S.picked)] ? -1 : S.picked);
  S.dirty = true;
}

// ---------------------------------------------------------------- WebGL
const canvas = $("scene");
const gl = canvas.getContext("webgl", {antialias: true});

function program(vertex, fragment) {
  const make = (kind, text) => {
    const shader = gl.createShader(kind);
    gl.shaderSource(shader, text);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
    return shader;
  };
  const made = gl.createProgram();
  gl.attachShader(made, make(gl.VERTEX_SHADER, vertex));
  gl.attachShader(made, make(gl.FRAGMENT_SHADER, fragment));
  gl.linkProgram(made);
  if (!gl.getProgramParameter(made, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(made));
  return made;
}

const POINTS = program(`
attribute vec3 position; attribute vec3 colour; attribute float size;
uniform mat4 mvp; uniform float scale; uniform float dim; uniform vec3 bg;
varying vec3 tint;
void main() { gl_Position = mvp * vec4(position, 1.0); gl_PointSize = size * scale; tint = mix(bg, colour, dim); }`, `
precision mediump float; varying vec3 tint;
void main() { vec2 d = gl_PointCoord - 0.5; if (dot(d, d) > 0.25) discard; gl_FragColor = vec4(tint, 1.0); }`);

const LINES = program(`
attribute vec3 position; attribute vec4 colour; uniform mat4 mvp; varying vec4 tint;
void main() { gl_Position = mvp * vec4(position, 1.0); tint = colour; }`, `
precision mediump float; varying vec4 tint; void main() { gl_FragColor = tint; }`);

const buffers = {position: gl.createBuffer(), colour: gl.createBuffer(), size: gl.createBuffer(),
  linePosition: gl.createBuffer(), lineColour: gl.createBuffer(),
  pickPosition: gl.createBuffer(), pickColour: gl.createBuffer(), pickSize: gl.createBuffer()};

function upload(buffer, data) { gl.bindBuffer(gl.ARRAY_BUFFER, buffer); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW); }

function attribute(made, name, buffer, size) {
  const at = gl.getAttribLocation(made, name);
  gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
  gl.enableVertexAttribArray(at);
  gl.vertexAttribPointer(at, size, gl.FLOAT, false, 0, 0);
  return at;
}

function matrix() {
  const w = canvas.width, h = canvas.height, f = 1 / Math.tan(Math.PI / 8), near = 0.05, far = 200;
  const p = [f * h / w, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) / (near - far), -1, 0, 0, 2 * far * near / (near - far), 0];
  const t = S.target, cp = Math.cos(S.pitch);
  const eye = [t[0] + S.dist * cp * Math.sin(S.yaw), t[1] + S.dist * Math.sin(S.pitch), t[2] + S.dist * cp * Math.cos(S.yaw)];
  const z = norm([eye[0] - t[0], eye[1] - t[1], eye[2] - t[2]]), x = norm(cross([0, 1, 0], z)), y = cross(z, x);
  const v = [x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, eye), -dot(y, eye), -dot(z, eye), 1];
  const m = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    let s = 0;
    for (let k = 0; k < 4; k++) s += p[k * 4 + r] * v[c * 4 + k];
    m[c * 4 + r] = s;
  }
  return {m, x, y};
}
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = a => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };

function resize() {
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(innerWidth * ratio);
  canvas.height = Math.round(innerHeight * ratio);
  S.dirty = true;
}

function draw() {
  requestAnimationFrame(draw);
  if (!S.dirty || !S.total) return;
  S.dirty = false;
  const ratio = window.devicePixelRatio || 1, {m} = matrix();
  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.clearColor(BG[0], BG[1], BG[2], 1);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.useProgram(POINTS);
  gl.uniformMatrix4fv(gl.getUniformLocation(POINTS, "mvp"), false, m);
  gl.uniform1f(gl.getUniformLocation(POINTS, "scale"), ratio);
  gl.uniform3fv(gl.getUniformLocation(POINTS, "bg"), BG);
  // При выборе узлы вне его дерева затемняются; узлы дерева рисуются ниже поверх всего в полную яркость.
  gl.uniform1f(gl.getUniformLocation(POINTS, "dim"), S.picked !== null ? 0.22 : 1.0);
  gl.enable(gl.DEPTH_TEST);
  gl.disable(gl.BLEND);
  let a = [attribute(POINTS, "position", buffers.position, 3), attribute(POINTS, "colour", buffers.colour, 3),
    attribute(POINTS, "size", buffers.size, 1)];
  S.tiers.forEach((tier, t) => { if (!S.hidden[t]) gl.drawArrays(gl.POINTS, S.start[t], tier.count); });
  a.forEach(at => gl.disableVertexAttribArray(at));
  if (S.picked !== null) {
    // Дерево выбранного узла — поверх всего: связи полупрозрачными линиями, его узлы — крупнее и в полный цвет.
    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(LINES);
    gl.uniformMatrix4fv(gl.getUniformLocation(LINES, "mvp"), false, m);
    a = [attribute(LINES, "position", buffers.linePosition, 3), attribute(LINES, "colour", buffers.lineColour, 4)];
    gl.drawArrays(gl.LINES, 0, S.lines * 2);
    a.forEach(at => gl.disableVertexAttribArray(at));
    gl.disable(gl.BLEND);
    gl.useProgram(POINTS);
    gl.uniform1f(gl.getUniformLocation(POINTS, "dim"), 1.0);
    a = [attribute(POINTS, "position", buffers.pickPosition, 3), attribute(POINTS, "colour", buffers.pickColour, 3),
      attribute(POINTS, "size", buffers.pickSize, 1)];
    gl.drawArrays(gl.POINTS, 0, S.pickCount);
    a.forEach(at => gl.disableVertexAttribArray(at));
  }
  tags(m);
}

function project(m, x, y, z) {
  const w = m[3] * x + m[7] * y + m[11] * z + m[15];
  if (w <= 0) return null;
  return [((m[0] * x + m[4] * y + m[8] * z + m[12]) / w * 0.5 + 0.5) * innerWidth,
    (0.5 - (m[1] * x + m[5] * y + m[9] * z + m[13]) / w * 0.5) * innerHeight, w];
}

function tags(m) {
  S.tiers.forEach((tier, t) => {
    const tag = $(`tag${t}`);
    if (!tag) return;
    const edge = tier.name === "bits" ? HALF * 1.6 : HALF * 1.05;
    const at = project(m, edge, t * GAP, edge);
    tag.style.display = at ? "" : "none";
    if (at) { tag.style.left = `${at[0]}px`; tag.style.top = `${at[1]}px`; }
  });
}

// ---------------------------------------------------------------- выбор узла
function tierOf(node) {
  let t = S.start.length - 1;
  while (t > 0 && S.start[t] > node) t--;
  return t;
}

function pick(px, py) {
  // Узел под курсором — тот, что виден: из накрывших курсор своим кружком — ближний к камере; не накрыл ни один —
  // ближайший к курсору в пределах 10 пикселей. Узлы скрытых ярусов не выбираются.
  const {m} = matrix(), p = S.position;
  let covered = -1, coveredDepth = Infinity, near = -1, nearDistance = 100;
  S.tiers.forEach((tier, t) => {
    if (S.hidden[t]) return;
    for (let node = S.start[t]; node < S.start[t] + tier.count; node++) {
      const x = p[node * 3], y = p[node * 3 + 1], z = p[node * 3 + 2];
      const w = m[3] * x + m[7] * y + m[11] * z + m[15];
      if (w <= 0) continue;
      const sx = ((m[0] * x + m[4] * y + m[8] * z + m[12]) / w * 0.5 + 0.5) * innerWidth;
      const sy = (0.5 - (m[1] * x + m[5] * y + m[9] * z + m[13]) / w * 0.5) * innerHeight;
      const d = (sx - px) ** 2 + (sy - py) ** 2, radius = Math.max(2, S.size[node] / 2);  // кружок узла, пиксели страницы
      if (d <= radius * radius && w < coveredDepth) { covered = node; coveredDepth = w; }
      if (d < nearDistance) { near = node; nearDistance = d; }
    }
  });
  return covered >= 0 ? covered : near;
}

function reach(k, n, marks, down) {
  // Узлы ближайшего показанного яруса ниже (down) либо выше яруса k, связанные с узлом n — напрямую или через
  // скрытые ярусы, только узлы дерева (marks): [ярус, номера узлов]; показанного яруса нет — null.
  let frontier = [n], tier = k;
  while (down ? tier > 0 : tier + 1 < S.tiers.length) {
    const from = S.tiers[tier], next = [], to = down ? tier - 1 : tier + 1, stamp = S.stamp[to], mark = marks[to];
    const off = down ? from.offsets : from.parentOffsets, link = down ? from.children : from.parents;
    const serial = ++S.serial;
    for (const m of frontier) {
      for (let e = off[m]; e < off[m + 1]; e++) {
        const c = link[e];
        if (mark[c] && stamp[c] !== serial) { stamp[c] = serial; next.push(c); }
      }
    }
    tier = to;
    if (!S.hidden[tier]) return [tier, next];
    if (!next.length) return null;
    frontier = next;
  }
  return null;
}

function select(node) {
  if (node < 0) { S.picked = null; $("pick").hidden = true; S.dirty = true; return; }
  const t = tierOf(node), i = node - S.start[t], tiers = S.tiers;
  const marks = tiers.map(tier => new Uint8Array(tier.count));
  marks[t][i] = 1;
  // Дерево: вниз — из чего собран узел, до битов; вверх — куда вошёл, до классов, у бита — только до первого
  // показанного яруса над ним (выше связи расходятся на весь граф).
  let frontier = [i];
  for (let k = t; k >= 1 && frontier.length; k--) {
    const off = tiers[k].offsets, ch = tiers[k].children, lower = marks[k - 1], next = [];
    for (const n of frontier) {
      for (let e = off[n]; e < off[n + 1]; e++) { const c = ch[e]; if (!lower[c]) { lower[c] = 1; next.push(c); } }
    }
    frontier = next;
  }
  frontier = [i];
  for (let k = t; k + 1 < tiers.length && frontier.length; k++) {
    const off = tiers[k].parentOffsets, par = tiers[k].parents, upper = marks[k + 1], next = [];
    for (const n of frontier) {
      for (let e = off[n]; e < off[n + 1]; e++) { const p = par[e]; if (!upper[p]) { upper[p] = 1; next.push(p); } }
    }
    frontier = next;
    if (t === 0 && !S.hidden[k + 1]) break;
  }
  // Связи — между показанными ярусами: от каждого показанного узла дерева в ближайший показанный ярус ниже (часть
  // дерева под выбранным) или выше (часть над ним), мимо скрытых.
  let edges = new Uint32Array(1 << 16), count = 0;
  const push = (upper, lower) => {
    if (count * 2 + 2 > edges.length) { const grown = new Uint32Array(edges.length * 2); grown.set(edges); edges = grown; }
    edges[count * 2] = upper; edges[count * 2 + 1] = lower; count++;
  };
  for (let k = t; k >= 1; k--) {
    if (S.hidden[k]) continue;
    for (let n = 0; n < marks[k].length; n++) {
      if (!marks[k][n]) continue;
      const found = reach(k, n, marks, true);
      if (found) for (const c of found[1]) push(S.start[k] + n, S.start[found[0]] + c);
    }
  }
  for (let k = t; k + 1 < tiers.length; k++) {
    if (S.hidden[k]) continue;
    for (let n = 0; n < marks[k].length; n++) {
      if (!marks[k][n]) continue;
      const found = reach(k, n, marks, false);
      if (found) for (const p of found[1]) push(S.start[found[0]] + p, S.start[k] + n);
    }
  }
  const line = new Float32Array(count * 6), tint = new Float32Array(count * 8);
  for (let e = 0; e < count; e++) {
    const up = edges[e * 2], down = edges[e * 2 + 1];
    for (let k = 0; k < 3; k++) {
      line[e * 6 + k] = S.position[up * 3 + k];
      line[e * 6 + 3 + k] = S.position[down * 3 + k];
      tint[e * 8 + k] = S.colour[up * 3 + k];
      tint[e * 8 + 4 + k] = S.colour[down * 3 + k];
    }
    tint[e * 8 + 3] = tint[e * 8 + 7] = count > 200000 ? 0.12 : count > 20000 ? 0.25 : 0.55;
  }
  upload(buffers.linePosition, line);
  upload(buffers.lineColour, tint);
  S.lines = count;
  // Узлы дерева на показанных ярусах; выбранный — последним, белым и крупнее.
  const chosen = [];
  marks.forEach((mark, k) => {
    if (S.hidden[k]) return;
    for (let n = 0; n < mark.length; n++) if (mark[n] && !(k === t && n === i)) chosen.push(S.start[k] + n);
  });
  chosen.push(node);
  const position = new Float32Array(chosen.length * 3), colour = new Float32Array(chosen.length * 3), size = new Float32Array(chosen.length);
  chosen.forEach((n, j) => {
    for (let k = 0; k < 3; k++) { position[j * 3 + k] = S.position[n * 3 + k]; colour[j * 3 + k] = n === node ? 1 : S.colour[n * 3 + k]; }
    size[j] = n === node ? Math.max(9, S.size[n] * 1.4) : S.size[n] * 1.8;
  });
  upload(buffers.pickPosition, position);
  upload(buffers.pickColour, colour);
  upload(buffers.pickSize, size);
  S.pickCount = chosen.length;
  S.picked = node;
  S.dirty = true;
  describe(t, i, marks, count);
}

function describe(t, i, marks, links) {
  const tier = S.tiers[t];
  let what;
  if (tier.name === "bits") {
    const b = S.bits;
    what = b.kind[i] === 0
      ? `бит <b>${b.bit[i]}</b> круга места: слой ${b.layer[i]} из ${b.circleLayers} (0 — круг на всю картинку), круг №${b.detector[i]}, центр y ${b.y[i].toFixed(1)}, x ${b.x[i].toFixed(1)} px`
      : `бит <b>${b.bit[i]}</b> детектора угла: слой ${b.layer[i]} из ${b.angleLayers} (0 — самый широкий), детектор №${b.detector[i]}, середина участка ${b.angle[i].toFixed(1)}°`;
  } else if (tier.name === "classes") {
    what = `класс <b>${S.classes[i]}</b>`;
  } else {
    what = `точка <b>${i}</b> карты: ${tierTitle(tier.name)}, цифра <b>${tier.labels[i]}</b>`;
    if (tier.picture && tier.picture[i] >= 0) {
      const p = tier.picture[i];
      what += `, окно обучающей картинки №${p} (MNIST train ${S.pictureIndex[p]})`;
    }
  }
  const counts = [], skipped = [];
  for (let k = S.tiers.length - 1; k >= 0; k--) {
    if (S.hidden[k]) { skipped.push(tierTitle(S.tiers[k].name)); continue; }
    let n = 0;
    for (const v of marks[k]) n += v;
    if (n) counts.push(`${tierTitle(S.tiers[k].name)}: ${n.toLocaleString("ru")}`);
  }
  $("pick").innerHTML = `${what}<br><span class="muted">в дереве узлов — ${counts.join(" · ")}; связей — ${links.toLocaleString("ru")}` +
    `${skipped.length ? ` (мимо скрытых: ${skipped.join(", ")})` : ""}` +
    `${t === 0 ? " (у бита — только первый показанный ярус над ним)" : ""}</span> <button class="small" id="unpick">снять</button>`;
  $("pick").hidden = false;
  $("unpick").onclick = () => select(-1);
}

// ---------------------------------------------------------------- мышь
let drag = null;
canvas.addEventListener("contextmenu", event => event.preventDefault());
canvas.addEventListener("mousedown", event => {
  drag = {x: event.clientX, y: event.clientY, moved: 0, pan: event.button === 2 || event.shiftKey};
  canvas.classList.add("drag");
});
window.addEventListener("mousemove", event => {
  if (!drag) return;
  const dx = event.clientX - drag.x, dy = event.clientY - drag.y;
  drag.moved += Math.abs(dx) + Math.abs(dy);
  drag.x = event.clientX; drag.y = event.clientY;
  if (drag.pan) {
    const {x, y} = matrix(), k = S.dist / innerHeight;
    for (let i = 0; i < 3; i++) S.target[i] += (-dx * x[i] + dy * y[i]) * k;
  } else {
    S.yaw -= dx * 0.006;
    S.pitch = Math.max(-1.5, Math.min(1.5, S.pitch + dy * 0.006));
  }
  S.dirty = true;
});
window.addEventListener("mouseup", event => {
  if (drag && drag.moved < 4 && event.button === 0 && !drag.pan && S.total) select(pick(event.clientX, event.clientY));
  drag = null;
  canvas.classList.remove("drag");
});
canvas.addEventListener("wheel", event => {
  event.preventDefault();
  S.dist = Math.max(0.3, Math.min(80, S.dist * Math.pow(1.0015, event.deltaY)));
  S.dirty = true;
}, {passive: false});
window.addEventListener("keydown", event => { if (event.key === "Escape") select(-1); });
window.addEventListener("resize", resize);

(async () => {
  resize();
  if (!gl) { $("progress").textContent = "браузер не дал WebGL"; return; }
  const data = await load();
  if (!data) return;
  let model = null;
  try { model = await (await fetch("/api/model")).json(); } catch (error) { model = null; }  // без неё уровень 0 — по цифре
  prepare(data, model);
  upload(buffers.position, S.position);
  upload(buffers.colour, S.colour);
  upload(buffers.size, S.size);
  S.dirty = true;
  requestAnimationFrame(draw);
})();
