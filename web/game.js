"use strict";

const RT = 0.592484; // kcal/mol at 298.15 K
const KBT_H = 6.2124e12; // s^-1 at 298.15 K
const LN10RT = RT * Math.LN10; // kcal/mol per decade of rate
const DECADES_TO_ZERO = 2; // score falls to 0 at 2 orders of magnitude off in rate

const LABELS = {
  "mace-off": "MACE-OFF23 (small)",
  "mace-off-medium": "MACE-OFF23 (medium)",
  "aimnet2": "AIMNet2",
  "ani-2x": "ANI-2x",
  "gfn2-xtb": "GFN2-xTB",
  "parsley-1.3": "Parsley 1.3",
  "sage-2.0": "Sage 2.0",
  "sage-2.2": "Sage 2.2.1",
  "sage-2.3": "Sage 2.3.0",
  "openff-3.0-rc1": "OpenFF 3.0.0-rc1",
  "gaff2": "GAFF 2.11",
  "mmff94": "MMFF94",
};
const COLORS = {
  "mace-off": "#2563eb",
  "mace-off-medium": "#1e3a8a",
  "aimnet2": "#7c3aed",
  "ani-2x": "#0891b2",
  "gfn2-xtb": "#64748b",
  "parsley-1.3": "#d97706",
  "sage-2.0": "#ea580c",
  "sage-2.2": "#dc2626",
  "sage-2.3": "#db2777",
  "openff-3.0-rc1": "#16a34a",
  "gaff2": "#854d0e",
  "mmff94": "#0f766e",
};

const ALL_METHODS = () => [...DB.methods.ml, ...DB.methods.sqm, ...DB.methods.ff];
let DB, RDKit, deck = [], cur = null, roundNo = 0, guess = null, revealed = false;
let viewQ = null, viewR = null;
const $ = (id) => document.getElementById(id);

// ---------- physics helpers ----------
const rate = (b) => KBT_H * Math.exp(-b / RT);
function fmtRate(k) {
  if (k >= 1e4 || k < 1e-2) {
    const e = Math.floor(Math.log10(k));
    return `${(k / 10 ** e).toFixed(1)}×10${sup(e)}`;
  }
  return String(Number(k.toPrecision(2)));
}
const sup = (n) => String(n).split("").map((c) => "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"["-0123456789".indexOf(c)]).join("");
function fmtTime(t) {
  const units = [
    [3.156e7, "years"], [86400, "days"], [3600, "h"], [60, "min"], [1, "s"],
    [1e-3, "ms"], [1e-6, "µs"], [1e-9, "ns"], [1e-12, "ps"], [1e-15, "fs"],
  ];
  if (t > 3.156e9) return `${fmtRate(t / 3.156e7)} years`;
  for (const [s, u] of units) if (t >= s) return `${Number((t / s).toPrecision(2))} ${u}`;
  return `${(t / 1e-15).toPrecision(2)} fs`;
}
const halfLife = (b) => Math.LN2 / rate(b);

// Scoring (out of 100 per molecule): a "planar" answer is a 0 kcal/mol barrier, and so is
// a planar reference. Credit falls linearly with the error in log10 k(298 K) and reaches 0
// at DECADES_TO_ZERO orders of magnitude (about 2.7 kcal/mol). Barriers above BARRIER_CAP
// all count as "6+": past that the N is effectively locked on game time scales.
const BARRIER_CAP = 6;
const MAX_POINTS = 100;
const capB = (b) => Math.min(b, BARRIER_CAP);
const closeness = (guess, truth) => Math.max(0, 1 - Math.abs(capB(guess) - capB(truth)) / LN10RT / DECADES_TO_ZERO);
function scoreAnswer(saysPlanar, barrier, ref) {
  return Math.round(MAX_POINTS * closeness(saysPlanar ? 0 : barrier, ref.p ? 0 : ref.b));
}
const maxScore = () => MAX_POINTS;
const capLabel = `${BARRIER_CAP}+`;

// ---------- structures ----------
function unpack(arr) {
  const out = [];
  for (let i = 0; i < arr.length; i += 3) out.push([arr[i] / 100, arr[i + 1] / 100, arr[i + 2] / 100]);
  return out;
}
function molblock(m, xyz) {
  const pad = (s, n) => String(s).padStart(n);
  const lines = ["", "  is-it-planar", "", `${pad(m.el.length, 3)}${pad(m.bo.length, 3)}  0  0  0  0  0  0  0  0999 V2000`];
  xyz.forEach(([x, y, z], i) => {
    lines.push(`${pad(x.toFixed(4), 10)}${pad(y.toFixed(4), 10)}${pad(z.toFixed(4), 10)} ${m.el[i].padEnd(3)} 0  0  0  0  0  0  0  0  0  0  0  0`);
  });
  m.bo.forEach(([a, b, o]) => lines.push(`${pad(a + 1, 3)}${pad(b + 1, 3)}${pad(o, 3)}  0`));
  lines.push("M  END", "$$$$");
  return lines.join("\n");
}
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a) => Math.sqrt(dot(a, a));
// improper dihedral nbr0-N-nbr1-nbr2 (central atom second, SMIRNOFF style); |180| = planar
function improperDeg(xyz, m) {
  const [i, j, k] = m.nb, n = m.t;
  const b0 = sub(xyz[i], xyz[n]), b1 = sub(xyz[j], xyz[n]), b2 = sub(xyz[k], xyz[j]);
  const b1n = b1.map((v) => v / norm(b1));
  const v = sub(b0, b1n.map((x) => x * dot(b0, b1n)));
  const w = sub(b2, b1n.map((x) => x * dot(b2, b1n)));
  return (Math.atan2(dot(cross(b1n, v), w), dot(v, w)) * 180) / Math.PI;
}
// signed height of N above the plane of its neighbours (same convention as the pipeline)
function heightA(xyz, m) {
  const [i, j, k] = m.nb;
  const nrm = cross(sub(xyz[j], xyz[i]), sub(xyz[k], xyz[i]));
  return dot(nrm, sub(xyz[m.t], xyz[i])) / norm(nrm);
}
function interpCurve(xs, ys, x) {
  if (x <= xs[0]) return ys[0];
  for (let i = 1; i < xs.length; i++) if (x <= xs[i]) return ys[i - 1] + ((x - xs[i - 1]) / (xs[i] - xs[i - 1])) * (ys[i] - ys[i - 1]);
  return ys[ys.length - 1];
}
const fmtImp = (phi) => `${Math.abs(phi).toFixed(1)}°`;

function interpFrames(a, b, n) {
  const out = [];
  for (let k = 0; k < n; k++) {
    const t = k / n;
    out.push(a.map((p, i) => p.map((v, d) => v + t * (b[i][d] - v))));
  }
  return out;
}
function styleTarget(viewer, m, model) {
  viewer.setStyle({ model }, { stick: { radius: 0.14 }, sphere: { scale: 0.22 } });
  viewer.setStyle({ model, index: m.t }, { stick: { radius: 0.14 }, sphere: { scale: 0.38, color: "#2563eb" } });
}

// ---------- rendering ----------
function draw2D(m) {
  const mol = RDKit.get_mol(m.smi);
  const svg = mol.get_svg_with_highlights(JSON.stringify({
    atoms: [m.t], width: 380, height: 300, bonds: [],
    highlightAtomColors: { [m.t]: [0.6, 0.75, 1.0] },
    highlightAtomRadii: { [m.t]: 0.55 },
    addStereoAnnotation: false,
  }));
  mol.delete();
  $("view2d").innerHTML = svg;
}

function show3DQuestion(m) {
  if (!viewQ) viewQ = $3Dmol.createViewer($("view3d"), { backgroundColor: "white" });
  viewQ.clear();
  viewQ.addModel(molblock(m, unpack(m.xyz.start)), "sdf");
  styleTarget(viewQ, m, 0);
  viewQ.zoomTo();
  viewQ.render();
}

function show3DReveal(m, overlay) {
  if (!viewR) viewR = $3Dmol.createViewer($("view3d-reveal"), { backgroundColor: "white" });
  viewR.stopAnimate();
  viewR.clear();
  viewR.addModel(molblock(m, unpack(m.xyz.min)), "sdf");
  styleTarget(viewR, m, 0);
  const refXyz = unpack(m.xyz.min);
  const meas = (xyz) => `improper ${fmtImp(improperDeg(xyz, m))}, h = ${Math.abs(heightA(xyz, m)).toFixed(2)} Å`;
  if (overlay && m.ffxyz[overlay]) {
    const ffXyz = unpack(m.ffxyz[overlay]);
    viewR.addModel(molblock(m, ffXyz), "sdf");
    viewR.setStyle({ model: 1 }, { stick: { radius: 0.24, color: COLORS[overlay], opacity: 0.4 }, sphere: { scale: 0.3, color: COLORS[overlay], opacity: 0.4 } });
    $("overlay-hint").innerHTML = `Ball-and-stick: reference minimum, ${LABELS[m.ref.m]} (${meas(refXyz)}).<br>Translucent <b style="color:${COLORS[overlay]}">${LABELS[overlay]}</b> minimum, superposed (${meas(ffXyz)}). 180° improper = planar.`;
  } else {
    $("overlay-hint").textContent = `Reference minimum, ${LABELS[m.ref.m]} (${meas(refXyz)}). 180° improper = planar.`;
  }
  viewR.zoomTo();
  viewR.render();
}

let player = null;
function stopPlayer() {
  if (player && player.timer) clearInterval(player.timer);
  player = null;
  $("flip-controls").classList.add("hidden");
  const dot = document.getElementById("hdot");
  if (dot) dot.setAttribute("visibility", "hidden");
}
function showFrame(i) {
  const { m, frames, meas } = player;
  player.i = i;
  $("flip-frame").value = i;
  viewR.setFrame(i).then(() => viewR.render());
  const { phi, h, e } = meas[i];
  $("flip-readout").innerHTML = `improper <b>${fmtImp(phi)}</b> (180° = planar) · h = <b>${(Math.abs(h) < 0.005 ? 0 : h).toFixed(2)} Å</b> · E ≈ <b>${e.toFixed(1)}</b> kcal/mol`;
  const dot = document.getElementById("hdot");
  if (dot && plotMap) {
    dot.setAttribute("cx", plotMap.xs(h));
    dot.setAttribute("cy", plotMap.ys(Math.min(e, plotMap.yMax)));
    dot.setAttribute("visibility", "visible");
  }
}
function animateFlip(m) {
  stopPlayer();
  viewR.stopAnimate();
  viewR.clear();
  const a = unpack(m.xyz.min), p = unpack(m.xyz.planar), b = unpack(m.xyz.mirror);
  const frames = [...interpFrames(a, p, 15), ...interpFrames(p, b, 15), b];
  const ref = m.res[m.ref.m];
  const meas = frames.map((f) => {
    const h = heightA(f, m);
    return { phi: improperDeg(f, m), h, e: interpCurve(ref.sh, ref.se, h) };
  });
  viewR.addModelsAsFrames(frames.map((f) => molblock(m, f)).join("\n"), "sdf");
  viewR.setStyle({}, { stick: { radius: 0.14 }, sphere: { scale: 0.22 } });
  viewR.setStyle({ index: m.t }, { stick: { radius: 0.14 }, sphere: { scale: 0.38, color: "#2563eb" } });
  viewR.zoomTo();
  player = { m, frames, meas, i: 0, dir: 1, timer: null };
  $("flip-frame").max = frames.length - 1;
  $("flip-controls").classList.remove("hidden");
  showFrame(0);
  playPause(true);
  $("overlay-hint").textContent = `Umbrella flip along the reference (${LABELS[m.ref.m]}) path: minimum → planar → mirror-image minimum (linear interpolation between those three optimized structures; E read off the reference scan at each h).`;
}
function playPause(play) {
  if (!player) return;
  if (player.timer) { clearInterval(player.timer); player.timer = null; }
  if (play) {
    player.timer = setInterval(() => {
      let i = player.i + player.dir;
      if (i < 0 || i >= player.frames.length) { player.dir *= -1; i = player.i + player.dir; }
      showFrame(i);
    }, 70);
  }
  $("flip-play").textContent = player.timer ? "❚❚ Pause" : "▶ Play";
}

let plotMap = null;
function plotScan(m) {
  const W = 520, H = 320, L = 48, R = 12, T = 12, B = 40;
  const order = [...DB.methods.ml, ...DB.methods.sqm, ...DB.methods.ff].filter((k) => m.res[k]);
  const rr = m.res[m.ref.m];
  const refMax = Math.max(m.ref.b * 1.6, ...rr.se.filter((e, i) => Math.abs(rr.sh[i]) <= 0.75));
  const yMax = Math.max(2, Math.min(30, Math.ceil(refMax * 1.25)));
  const XR = 1.0;
  const xs = (h) => L + ((h + XR) / (2 * XR)) * (W - L - R);
  const ys = (e) => T + (1 - e / yMax) * (H - T - B);
  let svg = `<svg viewBox="0 0 ${W} ${H}" class="plot"><defs><clipPath id="clip"><rect x="${L}" y="${T}" width="${W - L - R}" height="${H - T - B}"/></clipPath></defs>`;
  const yStep = yMax > 15 ? 5 : yMax > 6 ? 2 : yMax > 3 ? 1 : 0.5;
  for (let y = 0; y <= yMax + 1e-9; y += yStep) {
    svg += `<line x1="${L}" x2="${W - R}" y1="${ys(y)}" y2="${ys(y)}" class="grid"/><text x="${L - 6}" y="${ys(y) + 4}" class="tick" text-anchor="end">${y}</text>`;
  }
  for (let x = -1.0; x <= 1.01; x += 0.25) {
    svg += `<line x1="${xs(x)}" x2="${xs(x)}" y1="${T}" y2="${H - B}" class="grid"/><text x="${xs(x)}" y="${H - B + 16}" class="tick" text-anchor="middle">${x.toFixed(2)}</text>`;
  }
  svg += `<text x="${(L + W - R) / 2}" y="${H - 6}" class="axis" text-anchor="middle">h (Å): N height above the plane of its neighbors</text>`;
  svg += `<text transform="translate(13 ${(T + H - B) / 2}) rotate(-90)" class="axis" text-anchor="middle">E (kcal/mol)</text>`;
  svg += `<g clip-path="url(#clip)">`;
  for (const k of order) {
    const r = m.res[k];
    const pts = r.sh.map((h, i) => `${xs(h).toFixed(1)},${ys(r.se[i]).toFixed(1)}`).join(" ");
    const isFF = DB.methods.ff.includes(k);
    const w = k === m.ref.m ? 3.2 : 1.8;
    svg += `<polyline points="${pts}" fill="none" stroke="${COLORS[k]}" stroke-width="${w}" ${isFF ? 'stroke-dasharray="5 3"' : ""} data-m="${k}"><title>${LABELS[k]}: ${r.b.toFixed(2)} kcal/mol</title></polyline>`;
  }
  svg += `</g><circle id="hdot" r="6" fill="#2563eb" stroke="#fff" stroke-width="2" visibility="hidden"/></svg>`;
  plotMap = { xs, ys, yMax };
  const legend = order.map((k) => `<span class="lg"><i style="background:${COLORS[k]}" class="${DB.methods.ff.includes(k) ? "dash" : ""}"></i>${LABELS[k]}${k === m.ref.m ? " (ref)" : ""}</span>`).join("");
  $("plot").innerHTML = svg + `<div class="legend">${legend}</div>`;
}

function fillTable(m) {
  const kinds = {};
  DB.methods.ml.forEach((k) => (kinds[k] = "ML"));
  DB.methods.sqm.forEach((k) => (kinds[k] = "semi-empirical"));
  DB.methods.ff.forEach((k) => (kinds[k] = "force field"));
  let html = "<tr><th>Method</th><th>Kind</th><th>Barrier<br>(kcal/mol)</th><th>Planar?</th><th>Σ angles<br>at min</th><th>Improper<br>at min</th><th>k(298 K)<br>(s⁻¹)</th><th>Planarity<br>matches ref?</th><th>Score</th></tr>";
  for (const k of [...DB.methods.ml, ...DB.methods.sqm, ...DB.methods.ff]) {
    const r = m.res[k];
    if (!r) continue;
    const ok = r.p === m.ref.p;
    html += `<tr class="${k === m.ref.m ? "refrow" : ""}"><td><i class="sw" style="background:${COLORS[k]}"></i>${LABELS[k]}${k === m.ref.m ? " ★" : ""}</td><td>${kinds[k]}</td>
      <td>${r.b.toFixed(2)}</td><td>${r.p ? "planar" : "pyramidal"}</td><td>${r.a.toFixed(1)}°</td><td>${r.im !== undefined ? fmtImp(r.im) : "—"}</td><td>${r.p ? "—" : fmtRate(rate(r.b))}</td>
      <td class="${ok ? "ok" : "bad"}">${ok ? "✓" : "✗"}</td><td>${scoreAnswer(r.p, r.b, m.ref)} / ${maxScore(m.ref)}</td></tr>`;
  }
  $("table").innerHTML = html;
}

// ---------- scores ----------
function loadScores() {
  const s = JSON.parse(localStorage.getItem("isItPlanarScores") || "null");
  // v2 tracks, per method, the points available on rounds where it had a result
  // v3: scores out of 100 per molecule (older saves used different maxima, so they reset)
  if (!s || s.v !== 3) return { v: 3, rounds: 0, max: 0, pts: {}, maxBy: {}, nBy: {} };
  return s;
}
function saveScores(s) { localStorage.setItem("isItPlanarScores", JSON.stringify(s)); }
function renderScores() {
  const s = loadScores();
  // % is relative to the points available on the rounds where that method has a result
  const avail = (k) => (k === "you" ? s.max : s.maxBy[k] || 0);
  const pct = (k) => (avail(k) ? (100 * (s.pts[k] || 0)) / avail(k) : -1); // -1 = no results yet
  const tag = (k) => (DB.methods.ml.includes(k) ? "ML" : DB.methods.sqm.includes(k) ? "SQM" : DB.methods.ff.includes(k) ? "FF" : "");
  const REF = DB.methods.ref;
  // Completed % = share of the molecules you've played that this method had a result for.
  // (Neutral-only methods such as MACE-OFF and ANI-2x can't do charged molecules.)
  const comp = (k) => (s.rounds ? `${Math.round((100 * (k === REF ? s.rounds : s.nBy[k] || 0)) / s.rounds)}%` : "—");
  const rows = ["you", ...ALL_METHODS().filter((k) => k !== REF)].sort((a, b) => pct(b) - pct(a));
  let html = `<tr><th></th><th>Points</th><th>Score %</th><th title="share of the molecules you have played that this method had a result for">Completed %</th></tr>`;
  html += `<tr class="refrow-sb"><td><i class="sw" style="background:${COLORS[REF]}"></i>${LABELS[REF]} <span class="tag">reference</span></td><td>—</td><td>100%</td><td>${comp(REF)}</td></tr>`;
  for (const k of rows) {
    const name = k === "you" ? "<b>You</b>" : `<i class="sw" style="background:${COLORS[k]}"></i>${LABELS[k]} <span class="tag">${tag(k)}</span>`;
    const n = k === "you" ? s.rounds : s.nBy[k] || 0;
    const partial = "";
    if (k !== "you" && !n && s.rounds) {
      html += `<tr class="nores"><td>${name}<div class="hint">no results for these molecules</div></td><td>—</td><td>—</td><td>${comp(k)}</td></tr>`;
    } else {
      html += `<tr class="${k === "you" ? "you" : ""}"><td>${name}${partial}</td><td>${s.pts[k] || 0}</td><td>${Math.round(Math.max(0, pct(k)))}%</td><td>${k === "you" ? "" : comp(k)}</td></tr>`;
    }
  }
  html += `<tr><td colspan="4" class="hint">${s.rounds} round${s.rounds === 1 ? "" : "s"} played, ${s.max} points possible. ${LABELS[REF]} is the reference for every molecule, so it scores 100% by definition. Score % counts only rounds where a method had a result. Completed % = share of your rounds where it had one: neutral-only methods (MACE-OFF, ANI-2x) can't handle charged molecules, and some results are still computing.</td></tr>`;
  $("scores").innerHTML = html;
}

// ---------- game flow ----------
function isHard(m) {
  const wrong = DB.methods.ff.filter((k) => m.res[k] && m.res[k].p !== m.ref.p).length;
  return m.ref.disputed || wrong >= 2;
}
// unbiased Fisher-Yates shuffle (sort-with-random is badly biased toward the original order)
function shuffle(a) {
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}
// which molecules may be drawn: size classes x charge x hard mode (saved between visits)
const FILTER_IDS = ["sz-practice", "sz-intermediate", "sz-large", "ch-neutral", "ch-charged",
  "set-teaching", "set-small", "set-druglike", "set-medchem", "hard"];
const SET_OF = { curated: "teaching", fragment: "small", enumerated: "small", medchem: "medchem" };
const setOf = (m) => SET_OF[m.src] || "druglike";
function eligible(m) {
  return $(`sz-${m.sz}`).checked && $(m.q ? "ch-charged" : "ch-neutral").checked && $(`set-${setOf(m)}`).checked
    && (!$("hard").checked || isHard(m));
}
// molecules already drawn since the last score reset never come up again
const SEEN_KEY = "isItPlanarSeen";
const seen = new Set((() => { try { return JSON.parse(localStorage.getItem(SEEN_KEY) || "[]"); } catch (e) { return []; } })());
const drawable = (m) => eligible(m) && !seen.has(m.id);
function markSeen(m) { seen.add(m.id); localStorage.setItem(SEEN_KEY, JSON.stringify([...seen])); }
function resetProgress() {
  localStorage.removeItem("isItPlanarScores");
  localStorage.removeItem(SEEN_KEY);
  seen.clear();
  deck = [];
}
function updatePoolCount() {
  const total = DB.molecules.filter(eligible).length;
  const left = DB.molecules.filter(drawable).length;
  $("pool-count").textContent = !total ? "No molecules match these boxes"
    : !left ? `You've seen all ${total === 1 ? "1 molecule that matches" : `${total} molecules that match`} these boxes: reset scores or tick more boxes`
    : `${left} of ${total} matching molecules left`;
  $("pool-count").classList.toggle("empty", !left);
  return left;
}
function loadFilters() {
  try {
    const f = JSON.parse(localStorage.getItem("isItPlanarFilters") || "{}");
    for (const id of FILTER_IDS) if (id in f) $(id).checked = f[id];
  } catch (e) { /* ignore a corrupt entry */ }
}
function saveFilters() {
  localStorage.setItem("isItPlanarFilters", JSON.stringify(Object.fromEntries(FILTER_IDS.map((id) => [id, $(id).checked]))));
}
function onFilterChange() {
  saveFilters();
  deck = [];
  // swap the current molecule only if it hasn't been answered yet and no longer qualifies
  if (cur && !revealed && !eligible(cur)) {
    seen.delete(cur.id);  // never answered: it may come up again later
    localStorage.setItem(SEEN_KEY, JSON.stringify([...seen]));
  }
  if (updatePoolCount() && (!cur || (!revealed && !eligible(cur)))) nextMolecule();
}
const SRC_LABEL = { curated: "curated", fragment: "drug fragment", enumerated: "enumerated", medchem: "med-chem stereo" };
function nextMolecule() {
  deck = deck.filter(drawable);
  if (!deck.length) deck = shuffle(DB.molecules.filter(drawable));
  if (!deck.length) { updatePoolCount(); return; }
  cur = deck.pop();
  markSeen(cur);
  updatePoolCount();
  stopPlayer();
  if (viewR) { viewR.stopAnimate(); viewR.clear(); }
  roundNo = loadScores().rounds + 1;
  guess = null;
  $("round-label").textContent = `Round ${roundNo}`;
  $("mol-src").textContent = `${cur.sz} · ${SRC_LABEL[cur.src] || "drug-like"}`;
  $("mol-charge").textContent = cur.q ? `charge ${cur.q > 0 ? "+" : "−"}${Math.abs(cur.q)}` : "";
  $("mol-charge").classList.toggle("hidden", !cur.q);
  $("question").classList.remove("answered");
  revealed = false;
  $("barrier-q").classList.add("hidden");
  $("reveal").classList.add("hidden");
  document.querySelectorAll(".choice").forEach((b) => { b.disabled = false; b.classList.remove("selected"); });
  $("submit").disabled = false;
  draw2D(cur);
  show3DQuestion(cur);
  window.scrollTo({ top: 0, behavior: "smooth" });
}

// "violin" above the slider: the score (0-100) the current guess earns as a function of the
// true barrier. The leftmost slice stands for a planar reference (barrier 0).
function drawViolin(guess) {
  const svg = $("violin");
  const lo = parseFloat($("slider").min), hi = parseFloat($("slider").max);
  const N = 200, H = 70, mid = H / 2;
  // x in viewBox units 0..1000 matches the slider track (thumb travel is inset; see CSS padding)
  const xOf = (r) => (1000 * (Math.max(r, lo) - lo)) / (hi - lo);
  let out = "";
  for (let i = 0; i < N; i++) {
    const r0 = lo + ((hi - lo) * i) / N, r1 = lo + ((hi - lo) * (i + 1)) / N;
    const r = (r0 + r1) / 2;
    // left-most slice stands for "planar" (true barrier < cutoff)
    const truth = i === 0 ? 0 : r;
    const f = closeness(guess, truth);
    const pts = Math.round(MAX_POINTS * f);
    const half = (f * (H - 4)) / 2;
    const color = `hsl(${Math.round(120 * f)}, 70%, ${45 + 10 * (1 - f)}%)`;
    out += `<rect x="${xOf(r0).toFixed(1)}" y="${(mid - half).toFixed(1)}" width="${(xOf(r1) - xOf(r0) + 0.6).toFixed(1)}" height="${(2 * half).toFixed(1)}" fill="${color}"><title>${i === 0 ? "true answer planar" : `true ${r >= BARRIER_CAP ? capLabel : r.toFixed(1)} kcal/mol`}: ${pts} / ${MAX_POINTS} pts</title></rect>`;
  }
  out += `<line x1="${xOf(guess)}" x2="${xOf(guess)}" y1="0" y2="${H}" stroke="#1f2937" stroke-width="3" stroke-dasharray="6 4"/>`;
  svg.innerHTML = out;
}

function updateReadout() {
  const b = parseFloat($("slider").value);
  drawViolin(b);
  const top = b >= BARRIER_CAP;
  $("r-barrier").textContent = top ? capLabel : b.toFixed(1);
  $("r-rate").textContent = (top ? "≤ " : "≈ ") + fmtRate(rate(b));
  $("r-half").textContent = (top ? "≥ " : "≈ ") + fmtTime(halfLife(b));
}

function answer(saysPlanar) {
  document.querySelectorAll(".choice").forEach((b) => b.classList.remove("selected"));
  (saysPlanar ? $("btn-planar") : $("btn-pyr")).classList.add("selected");
  if (saysPlanar) {
    $("barrier-q").classList.add("hidden");
    reveal(true, 0);
  } else {
    $("barrier-q").classList.remove("hidden");
    updateReadout();
  }
}

function reveal(saysPlanar, barrier) {
  revealed = true;
  document.querySelectorAll(".choice").forEach((b) => (b.disabled = true));
  $("submit").disabled = true;
  const m = cur, ref = m.ref;
  const you = scoreAnswer(saysPlanar, barrier, ref);

  const s = loadScores();
  s.rounds += 1;
  s.max += maxScore(ref);
  s.pts.you = (s.pts.you || 0) + you;
  for (const k of ALL_METHODS()) {
    if (!m.res[k] || k === DB.methods.ref) continue;
    s.pts[k] = (s.pts[k] || 0) + scoreAnswer(m.res[k].p, m.res[k].b, ref);
    s.maxBy[k] = (s.maxBy[k] || 0) + maxScore(ref);
    s.nBy[k] = (s.nBy[k] || 0) + 1;
  }
  saveScores(s);
  renderScores();

  const right = saysPlanar === ref.p;
  $("verdict").innerHTML = `${right ? "✅" : "❌"} ${m.name} — ${ref.p ? "planar" : "pyramidal"}. You scored ${you} / ${maxScore(ref)}.`;
  let line = ref.p
    ? `Reference (${LABELS[ref.m]}): barrier ${ref.b.toFixed(2)} kcal/mol, so the planar geometry is the minimum (or within ${DB.planar_cutoff} kcal/mol of it).`
    : `Reference (${LABELS[ref.m]}): barrier <b>${ref.b.toFixed(2)} kcal/mol</b> → k ≈ ${fmtRate(rate(ref.b))} s⁻¹, t½ ≈ ${fmtTime(halfLife(ref.b))} at 298 K.`;
  if (!saysPlanar || !ref.p) {
    const g = saysPlanar ? 0 : barrier, r = ref.p ? 0 : ref.b;
    const gTxt = saysPlanar ? "planar (counted as 0 kcal/mol)" : barrier >= BARRIER_CAP ? `${capLabel} kcal/mol` : barrier.toFixed(1) + " kcal/mol";
    const off = Math.abs(capB(g) - capB(r)) / LN10RT;
    line += ` Your guess: ${gTxt}, ${off.toFixed(1)} orders of magnitude off in rate${r > BARRIER_CAP && barrier >= BARRIER_CAP ? ` (both count as ${capLabel})` : r > BARRIER_CAP ? ` (reference counts as ${capLabel})` : ""}.`;
  }
  if (ref.disputed) {
    const votes = DB.methods.ml.filter((k) => m.res[k]).map((k) => `${LABELS[k]}: ${m.res[k].p ? "planar" : "pyramidal"}`).join(", ");
    line += `<br><span class="warn">⚠ The ML potentials disagree (${votes}). The reference is ${LABELS[DB.methods.ref]}.</span>`;
  }
  $("ref-line").innerHTML = line;
  const NST = {
    "stereo-independent": "N is a stable stereocenter in its own right: the bridge stops it inverting, and the N atoms are the molecule's only stereocenters.",
    "stereo-ring-fixed": "N cannot invert, but its configuration is dictated by the surrounding ring carbons, so it is not an independent stereocenter.",
    "locked-not-stereogenic": "N is locked pyramidal by the cage, but it is not a stereocenter.",
    "inverting": "N is pyramidal but inverts quickly at room temperature, so it is not a stable stereocenter.",
    "planar": "N is conjugated (amide/carbamate/aromatic type), so it is not a stereocenter.",
  };
  $("blurb").textContent = [m.blurb || "", NST[m.nst] ? `Stereochemistry of this N: ${NST[m.nst]}` : ""].filter(Boolean).join(" ");

  const sel = $("overlay");
  sel.innerHTML = `<option value="">none</option>` + DB.methods.ff.filter((k) => m.ffxyz[k]).map((k) => `<option value="${k}">${LABELS[k]}</option>`).join("");
  sel.value = m.ffxyz["sage-2.3"] ? "sage-2.3" : "";
  stopPlayer();

  $("reveal").classList.remove("hidden");
  plotScan(m);
  fillTable(m);
  show3DReveal(m, sel.value);
  $("reveal").scrollIntoView({ behavior: "smooth" });
}

async function main() {
  $("cutoff").textContent = "0.1";
  const [db, rd] = await Promise.all([fetch("data/molecules.json", { cache: "no-store" }).then((r) => r.json()), initRDKitModule()]);
  DB = db; RDKit = rd;
  $("cutoff").textContent = DB.planar_cutoff;
  $("btn-planar").onclick = () => answer(true);
  $("btn-pyr").onclick = () => answer(false);
  $("slider").oninput = updateReadout;
  $("submit").onclick = () => reveal(false, parseFloat($("slider").value));
  $("next").onclick = nextMolecule;
  $("overlay").onchange = (e) => { stopPlayer(); show3DReveal(cur, e.target.value); };
  $("flip-play").onclick = () => playPause(!(player && player.timer));
  $("flip-frame").oninput = (e) => { playPause(false); showFrame(parseInt(e.target.value, 10)); };
  $("animate").onclick = () => animateFlip(cur);
  loadFilters();
  for (const id of FILTER_IDS) $(id).onchange = onFilterChange;
  updatePoolCount();
  $("reset").onclick = () => {
    resetProgress();
    renderScores();
    // the molecule on screen stays seen; if it's already answered, move on to a fresh one
    if (cur) markSeen(cur);
    if (!cur || revealed) nextMolecule();
    else { updatePoolCount(); roundNo = 1; $("round-label").textContent = "Round 1"; }
  };
  if (new URLSearchParams(location.search).has("reset")) {
    resetProgress();
    history.replaceState(null, "", location.pathname);
  }
  renderScores();
  nextMolecule();
}

main().catch((e) => {
  document.body.insertAdjacentHTML("afterbegin", `<div class="error">Failed to load: ${e}</div>`);
  console.error(e);
});
