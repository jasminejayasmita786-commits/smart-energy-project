/* Home Energy Atelier — frontend logic (no dependencies) */
(() => {
  "use strict";

  // ------------------------------------------------------------------ utils
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const NS = "http://www.w3.org/2000/svg";
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const fmt = (v, d = 2) => Number(v).toLocaleString("en-IN", { minimumFractionDigits: d, maximumFractionDigits: d });
  const rupee = (v, d = 2) => "₹" + fmt(v, d);
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };
  const store = {
    get(k, d) { try { const v = localStorage.getItem("hea:" + k); return v == null ? d : JSON.parse(v); } catch { return d; } },
    set(k, v) { try { localStorage.setItem("hea:" + k, JSON.stringify(v)); } catch { /* private mode */ } },
  };

  async function api(path, body, signal) {
    const res = await fetch(path, body
      ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal }
      : { signal });
    if (!res.ok) {
      let msg = res.status + " " + res.statusText;
      try { const j = await res.json(); msg = typeof j.detail === "string" ? j.detail : (j.detail?.[0]?.msg || msg); } catch { /* ignore */ }
      throw new Error(msg);
    }
    return res.json();
  }

  // ------------------------------------------------------------------ constants
  const SHORT = { "Linear Regression": "Linear", "Polynomial Regression (deg 2)": "Polynomial", "Decision Tree": "Decision Tree", "Random Forest": "Random Forest" };
  const MODEL_VAR = { "Linear Regression": "--m1", "Polynomial Regression (deg 2)": "--m2", "Decision Tree": "--m3", "Random Forest": "--m4" };
  const color = (m) => css(MODEL_VAR[m] || "--mauve");
  const HEAVY = new Set(["Air Conditioning", "Heater"]);
  const WEEKDAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];
  const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const seasonFromMonth = (m) => ["Winter", "Spring", "Summer", "Fall"][Math.floor((m - 1) / 3)];

  const ICONS = {
    "Air Conditioning": '<rect x="2.5" y="4" width="19" height="8" rx="2"/><path d="M6 9.5h12M7 15c0 2-1.5 2-1.5 4M12 15v4.5M17 15c0 2 1.5 2 1.5 4"/>',
    "Computer": '<rect x="3" y="4" width="18" height="12" rx="1.8"/><path d="M9 20h6M12 16v4"/>',
    "Dishwasher": '<rect x="4" y="3" width="16" height="18" rx="2"/><path d="M4 7.5h16"/><circle cx="12" cy="14" r="3.6"/><path d="M7 5.3h.01M10 5.3h.01"/>',
    "Fridge": '<rect x="5.5" y="2.5" width="13" height="19" rx="2"/><path d="M5.5 10h13M8.5 5.5v2M8.5 13v3"/>',
    "Heater": '<path d="M5 6v13M9 4v15M13 4v15M17 4v15M19 6v13"/><path d="M3 19.5h18M3 9h18"/>',
    "Lights": '<path d="M9 18h6M10 21h4"/><path d="M12 3a6 6 0 0 0-3.6 10.8c.6.5.9 1.2.9 2V16h5.4v-.2c0-.8.3-1.5.9-2A6 6 0 0 0 12 3z"/>',
    "Microwave": '<rect x="2.5" y="5" width="19" height="14" rx="2"/><rect x="5" y="8" width="10" height="8" rx="1"/><path d="M18 9v.01M18 12v.01M18 15v.01"/>',
    "Oven": '<rect x="4" y="3" width="16" height="18" rx="2"/><path d="M4 8h16"/><rect x="7" y="11" width="10" height="7" rx="1"/><path d="M8 5.5h.01M12 5.5h.01M16 5.5h.01"/>',
    "TV": '<rect x="2.5" y="6" width="19" height="12" rx="1.8"/><path d="M8 2.5l4 3.5 4-3.5M8 21h8"/>',
    "Washing Machine": '<rect x="4" y="2.5" width="16" height="19" rx="2"/><path d="M4 7h16M7.5 4.8h.01M10 4.8h.01"/><circle cx="12" cy="14" r="4.2"/><path d="M9.8 14.6c1-.9 2.2.6 4.4-.4"/>',
  };
  const icon = (a) => `<svg viewBox="0 0 24 24" aria-hidden="true">${ICONS[a] || ""}</svg>`;

  // ------------------------------------------------------------------ state
  const DEFAULT_INPUTS = { appliance: "Heater", date: "2023-07-15", time: "18:00", temperature: 25, household: 3, season: null };
  const state = {
    meta: null,
    inputs: { ...DEFAULT_INPUTS, ...store.get("inputs", {}) },
    model: store.get("model", "Random Forest"),
    preds: null,
    sweepVar: store.get("sweepVar", "temperature"),
    sweep: null,
    evaluation: null,
    metric: "R2",
    impKey: "Random Forest",
    tariff: store.get("tariff", 8),
    planner: store.get("planner", []),
  };

  // ------------------------------------------------------------------ toast + tooltip
  const toastEl = $("#toast");
  let toastTimer;
  function toast(msg) {
    toastEl.textContent = msg; toastEl.hidden = false;
    toastEl.style.animation = "none"; void toastEl.offsetWidth; toastEl.style.animation = "";
    clearTimeout(toastTimer); toastTimer = setTimeout(() => (toastEl.hidden = true), 2600);
  }
  const tip = $("#tooltip");
  function showTip(html, x, y) {
    tip.innerHTML = html; tip.hidden = false;
    const r = tip.getBoundingClientRect();
    let left = x + 16, top = y + 14;
    if (left + r.width > innerWidth - 8) left = x - r.width - 16;
    if (top + r.height > innerHeight - 8) top = y - r.height - 14;
    tip.style.left = Math.max(8, left) + "px"; tip.style.top = Math.max(8, top) + "px";
  }
  const hideTip = () => (tip.hidden = true);
  const ttRow = (c, label, val) => `<div class="tt-row"><span>${c ? `<i style="background:${c}"></i>` : ""}${esc(label)}</span><b>${val}</b></div>`;

  // ------------------------------------------------------------------ chart kit
  const charts = new Map(); // element -> render fn
  const ro = new ResizeObserver((entries) => {
    for (const e of entries) { const fn = charts.get(e.target); if (fn) requestAnimationFrame(fn); }
  });
  function mount(el, fn) { if (!charts.has(el)) ro.observe(el); charts.set(el, fn); fn(); }

  function el(tag, attrs = {}, parent) {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) if (v != null) n.setAttribute(k, v);
    if (parent) parent.appendChild(n);
    return n;
  }
  function frame(container) {
    container.innerHTML = "";
    const w = Math.max(container.clientWidth, 120), h = Math.max(container.clientHeight, 120);
    const svg = el("svg", { viewBox: `0 0 ${w} ${h}`, role: "img" }, container);
    return { svg, w, h };
  }
  const lin = (d0, d1, r0, r1) => (v) => r0 + ((v - d0) / (d1 - d0 || 1)) * (r1 - r0);
  function ticks(min, max, n = 5) {
    const span = max - min || 1, raw = span / n, mag = 10 ** Math.floor(Math.log10(raw));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= n) || mag * 10;
    const out = []; for (let v = Math.ceil(min / step) * step; v <= max + step * 1e-6; v += step) out.push(+v.toFixed(10));
    return out;
  }
  const textW = (s, px = 11.5) => String(s).length * px * 0.56;

  /** Line chart with crosshair tooltip. */
  function lineChart(container, o) {
    const { svg, w, h } = frame(container);
    const m = { l: 42, r: 14, t: 12, b: 32 };
    const xs = o.x, x = lin(xs[0], xs[xs.length - 1], m.l, w - m.r), y = lin(o.yDomain[0], o.yDomain[1], h - m.b, m.t);
    const g = el("g", { class: "grid" }, svg);
    for (const t of ticks(o.yDomain[0], o.yDomain[1], 5)) {
      el("line", { x1: m.l, x2: w - m.r, y1: y(t), y2: y(t) }, g);
      el("text", { x: m.l - 8, y: y(t) + 4, "text-anchor": "end" }, svg).textContent = o.yFmt(t);
    }
    const xt = o.xTicks || ticks(xs[0], xs[xs.length - 1], Math.max(3, Math.floor(w / 80)));
    for (const t of xt) el("text", { x: x(t), y: h - m.b + 18, "text-anchor": "middle" }, svg).textContent = o.xFmt(t);
    el("line", { x1: m.l, x2: w - m.r, y1: h - m.b, y2: h - m.b, class: "baseline" }, svg);
    if (o.band) {
      el("rect", { x: m.l, width: w - m.l - m.r, y: y(o.band.hi), height: Math.max(0, y(o.band.lo) - y(o.band.hi)), fill: css("--mauve"), opacity: 0.1, rx: 4 }, svg);
      el("text", { x: w - m.r - 6, y: y(o.band.hi) - 6, "text-anchor": "end", class: "lbl", opacity: 0.8 }, svg).textContent = o.band.label;
    }
    if (o.marker != null) el("line", { x1: x(o.marker), x2: x(o.marker), y1: m.t, y2: h - m.b, stroke: css("--brass"), "stroke-dasharray": "3 4", opacity: 0.7 }, svg);
    for (const s of o.series) {
      const d = s.values.map((v, i) => `${i ? "L" : "M"}${x(xs[i]).toFixed(1)},${y(v).toFixed(1)}`).join("");
      el("path", { d, fill: "none", stroke: s.color, "stroke-width": s.width || 2, opacity: s.opacity ?? 1, "stroke-linejoin": "round", "stroke-linecap": "round" }, svg);
    }
    // hover layer
    const cross = el("line", { y1: m.t, y2: h - m.b, stroke: "rgba(255,228,232,.35)", visibility: "hidden" }, svg);
    const dots = o.series.map((s) => el("circle", { r: 4.5, fill: s.color, stroke: css("--bg-1"), "stroke-width": 2, visibility: "hidden" }, svg));
    const hit = el("rect", { x: m.l, y: m.t, width: w - m.l - m.r, height: h - m.t - m.b, fill: "transparent" }, svg);
    hit.addEventListener("pointermove", (e) => {
      const r = svg.getBoundingClientRect(), px = ((e.clientX - r.left) / r.width) * w;
      let i = 0, best = Infinity;
      xs.forEach((v, k) => { const d = Math.abs(x(v) - px); if (d < best) { best = d; i = k; } });
      cross.setAttribute("x1", x(xs[i])); cross.setAttribute("x2", x(xs[i])); cross.setAttribute("visibility", "visible");
      dots.forEach((dt, k) => { dt.setAttribute("cx", x(xs[i])); dt.setAttribute("cy", y(o.series[k].values[i])); dt.setAttribute("visibility", "visible"); });
      showTip(`<div class="tt-title">${esc(o.xFmt(xs[i], true))}</div>` + o.series.map((s) => ttRow(s.color, s.name, o.yFmt(s.values[i], true))).join(""), e.clientX, e.clientY);
    });
    hit.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); dots.forEach((d) => d.setAttribute("visibility", "hidden")); hideTip(); });
  }

  /** Horizontal bars; supports diverging (negative) values. */
  function hBars(container, o) {
    const { svg, w, h } = frame(container);
    const labelW = Math.min(190, Math.max(...o.items.map((d) => textW(d.label))) + 14);
    const valW = 58;
    const m = { l: labelW, r: valW, t: 4, b: 24 };
    const n = o.items.length, rowH = (h - m.t - m.b) / n, barH = Math.min(22, rowH - 4);
    const x = lin(o.domain[0], o.domain[1], m.l, w - m.r), x0 = x(clamp(0, o.domain[0], o.domain[1]));
    const g = el("g", { class: "grid" }, svg);
    for (const t of ticks(o.domain[0], o.domain[1], Math.max(2, Math.floor((w - m.l - m.r) / 70)))) {
      el("line", { x1: x(t), x2: x(t), y1: m.t, y2: h - m.b }, g);
      el("text", { x: x(t), y: h - 6, "text-anchor": "middle" }, svg).textContent = o.tickFmt ? o.tickFmt(t) : t;
    }
    el("line", { x1: x0, x2: x0, y1: m.t, y2: h - m.b, class: "baseline" }, svg);
    o.items.forEach((d, i) => {
      const cy = m.t + rowH * i + rowH / 2, xv = x(clamp(d.value, o.domain[0], o.domain[1]));
      const x1 = Math.min(x0, xv), bw = Math.max(Math.abs(xv - x0), 1.5);
      el("text", { x: labelW - 10, y: cy + 4, "text-anchor": "end", class: "lbl" }, svg).textContent = d.label;
      const bar = el("rect", { x: x1, y: cy - barH / 2, width: bw, height: barH, rx: Math.min(4, barH / 2), fill: d.color, opacity: d.dim ? 0.45 : 0.92 }, svg);
      const neg = d.value < 0;
      el("text", { x: neg ? x1 - 6 : x1 + bw + 6, y: cy + 4, "text-anchor": neg ? "end" : "start", class: "val" }, svg).textContent = o.fmt(d.value);
      const hit = el("rect", { x: 0, y: m.t + rowH * i, width: w, height: rowH, fill: "transparent" }, svg);
      hit.addEventListener("pointermove", (e) => { bar.setAttribute("opacity", 1); showTip(o.tip ? o.tip(d) : `<div class="tt-title">${esc(d.label)}</div>${ttRow(d.color, "Value", o.fmt(d.value))}`, e.clientX, e.clientY); });
      hit.addEventListener("pointerleave", () => { bar.setAttribute("opacity", d.dim ? 0.45 : 0.92); hideTip(); });
    });
  }

  // ------------------------------------------------------------------ tabs
  const tabs = $$(".tabs button");
  const indicator = $(".tab-indicator");
  function placeIndicator() {
    const sel = tabs.find((t) => t.getAttribute("aria-selected") === "true");
    if (!sel) return;
    indicator.style.width = sel.offsetWidth + "px";
    indicator.style.transform = `translateX(${sel.offsetLeft}px)`;
  }
  function showView(name, push = true) {
    if (!$("#view-" + name)) name = "predict";
    tabs.forEach((t) => t.setAttribute("aria-selected", String(t.dataset.view === name)));
    $$(".view").forEach((v) => v.toggleAttribute("data-active", v.id === "view-" + name));
    placeIndicator();
    if (push) history.replaceState(null, "", "#" + name);
    if (name === "compare" || name === "insights") loadEvaluation();
    if (name === "planner") renderPlanner();
    // re-render charts in the newly visible view (they had zero size while hidden)
    requestAnimationFrame(() => $$("#view-" + name + " .chart").forEach((c) => charts.get(c)?.()));
  }
  tabs.forEach((t) => t.addEventListener("click", () => showView(t.dataset.view)));
  document.addEventListener("click", (e) => { const g = e.target.closest("[data-goto]"); if (g) showView(g.dataset.goto); });
  addEventListener("resize", placeIndicator);
  addEventListener("hashchange", () => { if (state.meta) showView(location.hash.slice(1), false); });

  // specular highlight follows the pointer across glass
  document.addEventListener("pointermove", (e) => {
    const g = e.target.closest?.(".glass");
    if (!g) return;
    const r = g.getBoundingClientRect();
    g.style.setProperty("--mx", ((e.clientX - r.left) / r.width) * 100 + "%");
    g.style.setProperty("--my", ((e.clientY - r.top) / r.height) * 100 + "%");
  }, { passive: true });

  // ------------------------------------------------------------------ predict: controls
  const timeEl = $("#time"), tempEl = $("#temp"), dateEl = $("#date"), modelSel = $("#model");
  const toMinutes = (t) => { const [h, m] = t.split(":").map(Number); return h * 60 + m; };
  const toHHMM = (mins) => `${String(Math.floor(mins / 60)).padStart(2, "0")}:${String(mins % 60).padStart(2, "0")}`;
  const setPct = (input) => input.style.setProperty("--pct", ((input.value - input.min) / (input.max - input.min)) * 100 + "%");
  const autoSeason = () => seasonFromMonth(Number(state.inputs.date.slice(5, 7)) || 1);
  const season = () => state.inputs.season || autoSeason();

  function buildControls() {
    const grid = $("#applianceGrid");
    grid.innerHTML = state.meta.appliances.map((a) =>
      `<button type="button" class="chip" role="radio" data-a="${esc(a)}" aria-checked="false" title="${esc(a)}">${HEAVY.has(a) ? '<span class="heavy" title="High-consumption appliance"></span>' : ""}${icon(a)}<span>${esc(a)}</span></button>`).join("");
    grid.addEventListener("click", (e) => { const c = e.target.closest(".chip"); if (c) setInput("appliance", c.dataset.a); });

    const seg = $("#seasonSeg");
    seg.innerHTML = ["Winter", "Spring", "Summer", "Fall"].map((s) => `<button type="button" role="radio" data-s="${s}" aria-checked="false">${s}</button>`).join("");
    seg.addEventListener("click", (e) => {
      const b = e.target.closest("button"); if (!b) return;
      setInput("season", b.dataset.s === autoSeason() ? null : b.dataset.s);
    });
    $("#seasonAuto").addEventListener("click", () => setInput("season", null));

    const opts = state.meta.models.map((m) => `<option value="${esc(m)}">${esc(m)}</option>`).join("");
    modelSel.innerHTML = opts; $("#scatterModel").innerHTML = opts;
    if (!state.meta.models.includes(state.model)) state.model = state.meta.models.at(-1);
    modelSel.addEventListener("change", () => setModel(modelSel.value));

    dateEl.addEventListener("change", () => { if (dateEl.value) setInput("date", dateEl.value); });
    timeEl.addEventListener("input", () => setInput("time", toHHMM(Number(timeEl.value))));
    tempEl.addEventListener("input", () => setInput("temperature", Number(tempEl.value)));
    $("#hhMinus").addEventListener("click", () => setInput("household", clamp(state.inputs.household - 1, 1, 5)));
    $("#hhPlus").addEventListener("click", () => setInput("household", clamp(state.inputs.household + 1, 1, 5)));
    $("#resetInputs").addEventListener("click", () => { state.inputs = { ...DEFAULT_INPUTS }; syncControls(); requestPredict(); toast("Inputs reset"); });

    $("#sweepSeg").addEventListener("click", (e) => {
      const b = e.target.closest("button"); if (!b) return;
      state.sweepVar = b.dataset.v; store.set("sweepVar", state.sweepVar); syncSegs(); requestSweep();
    });
    $("#modelsList").addEventListener("click", (e) => { const r = e.target.closest(".mrow"); if (r) setModel(r.dataset.m); });
    $("#addPlanner").addEventListener("click", addToPlanner);
  }

  function setInput(k, v) { state.inputs[k] = v; syncControls(); requestPredict(); }
  function setModel(m) { state.model = m; store.set("model", m); modelSel.value = m; renderResult(); renderSweep(); }

  function syncSegs() {
    $$("#sweepSeg button").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.v === state.sweepVar)));
  }
  function syncControls() {
    const i = state.inputs;
    store.set("inputs", i);
    $$("#applianceGrid .chip").forEach((c) => c.setAttribute("aria-checked", String(c.dataset.a === i.appliance)));
    dateEl.value = i.date;
    const d = new Date(i.date + "T00:00");
    $("#dayHint").textContent = isNaN(d) ? "" : WEEKDAYS[d.getDay()];
    $$("#seasonSeg button").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.s === season())));
    const tag = $("#seasonTag");
    tag.textContent = i.season ? "manual" : "auto"; tag.classList.toggle("manual", !!i.season);
    $("#seasonAuto").hidden = !i.season;
    timeEl.value = toMinutes(i.time); $("#timeOut").textContent = i.time; setPct(timeEl);
    tempEl.value = i.temperature; $("#tempOut").textContent = fmt(i.temperature, 1) + " °C"; setPct(tempEl);
    $("#hhOut").textContent = i.household;
    $("#hhMinus").disabled = i.household <= 1; $("#hhPlus").disabled = i.household >= 5;
    modelSel.value = state.model;
    syncSegs();
  }

  const payload = () => ({ ...state.inputs });

  // ------------------------------------------------------------------ predict: requests
  let predCtl, sweepCtl;
  const requestPredict = debounce(async () => {
    predCtl?.abort(); predCtl = new AbortController();
    $("#resultCard").classList.add("loading");
    try {
      state.preds = await api("/api/predict", payload(), predCtl.signal);
      renderResult();
      requestSweep();
    } catch (e) {
      if (e.name !== "AbortError") { toast("Prediction failed: " + e.message); setStatus(false, "Prediction error"); }
    } finally { $("#resultCard").classList.remove("loading"); }
  }, 90);

  const requestSweep = debounce(async () => {
    sweepCtl?.abort(); sweepCtl = new AbortController();
    try {
      state.sweep = await api("/api/sweep", { inputs: payload(), variable: state.sweepVar }, sweepCtl.signal);
      renderSweep();
    } catch (e) { if (e.name !== "AbortError") toast("What-if failed: " + e.message); }
  }, 180);

  // ------------------------------------------------------------------ predict: render
  let shownKwh = 0, rafId;
  function animateNumber(target) {
    cancelAnimationFrame(rafId);
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
      shownKwh = target;
      $("#kwh").textContent = fmt(target, 2);
      $("#cost").textContent = rupee(target * state.tariff);
      return;
    }
    const start = shownKwh, t0 = performance.now(), dur = 520;
    const step = (t) => {
      const p = Math.min(1, (t - t0) / dur), e = 1 - (1 - p) ** 3;
      shownKwh = start + (target - start) * e;
      $("#kwh").textContent = fmt(shownKwh, 2);
      $("#cost").textContent = rupee(shownKwh * state.tariff);
      if (p < 1) rafId = requestAnimationFrame(step);
    };
    rafId = requestAnimationFrame(step);
  }

  function percentile(v, s) {
    const pts = [[s.min, 0], [s.q1, 25], [s.median, 50], [s.q3, 75], [s.max, 100]];
    if (v <= s.min) return 0; if (v >= s.max) return 100;
    for (let k = 1; k < pts.length; k++) if (v <= pts[k][0]) {
      const [a, pa] = pts[k - 1], [b, pb] = pts[k];
      return pa + ((v - a) / (b - a || 1)) * (pb - pa);
    }
    return 100;
  }
  const ordinal = (n) => n + (["th", "st", "nd", "rd"][((n % 100) - 20) % 10] || ["th", "st", "nd", "rd"][n % 100] || "th");

  function renderResult() {
    if (!state.preds) return;
    const i = state.inputs, preds = state.preds.predictions, kwh = preds[state.model];
    const d = new Date(i.date + "T00:00");
    $("#resultEyebrow").textContent = `${i.appliance} · ${isNaN(d) ? i.date : `${WEEKDAYS[d.getDay()].slice(0, 3)} ${d.getDate()} ${MONTHS[d.getMonth()]} ${d.getFullYear()}`} · ${i.time}`;
    animateNumber(kwh);
    const rmse = state.meta.rmse[state.model], r2 = state.meta.r2[state.model];
    $("#band").innerHTML = `${esc(SHORT[state.model])} · overall typical error ±${fmt(rmse, 2)} kWh (±${rupee(rmse * state.tariff)}) · test R² ${fmt(r2, 3)}`;
    $("#rateHint").textContent = `at ₹${fmt(state.tariff, state.tariff % 1 ? 2 : 0)} / kWh`;

    // range position for the appliance
    const s = state.meta.applianceStats[i.appliance], pos = (v) => ((v - s.min) / (s.max - s.min)) * 100;
    $("#rangeIqr").style.left = pos(s.q1) + "%"; $("#rangeIqr").style.width = pos(s.q3) - pos(s.q1) + "%";
    $("#rangeMedian").style.left = pos(s.median) + "%";
    $("#rangeMarker").style.left = clamp(pos(kwh), 0, 100) + "%";
    $("#rangeTicks").innerHTML = `<span>${fmt(s.min)} min</span><span>${fmt(s.median)} median</span><span>${fmt(s.max)} max</span>`;
    $("#rangeLabel").textContent = `Within real ${i.appliance} readings`;
    $("#rangeHint").textContent = `≈ ${ordinal(Math.round(percentile(kwh, s)))} percentile`;

    // all models
    const axisMax = Math.max(...Object.values(state.meta.applianceStats).map((a) => a.max));
    $("#modelsList").innerHTML = state.meta.models.map((m) =>
      `<div class="mrow ${m === state.model ? "sel" : ""}" data-m="${esc(m)}" role="button" tabindex="0" aria-pressed="${m === state.model}">
        <span class="sw" style="background:${color(m)}"></span><span>${esc(m)}</span>
        <span class="bar"><span style="width:${(preds[m] / axisMax) * 100}%;background:${color(m)}"></span></span>
        <span class="v">${fmt(preds[m], 3)}</span></div>`).join("");
  }
  $("#modelsList").addEventListener("keydown", (e) => { if ((e.key === "Enter" || e.key === " ") && e.target.classList.contains("mrow")) { e.preventDefault(); setModel(e.target.dataset.m); } });

  const SWEEP_FMT = {
    temperature: (v, long) => (long ? `${fmt(v, 1)} °C` : `${v}°`),
    hour: (v) => `${String(v).padStart(2, "0")}:00`,
    household: (v, long) => (long ? `${v} ${v === 1 ? "person" : "people"}` : String(v)),
    month: (v) => MONTHS[v - 1],
  };
  function renderSweep() {
    const sw = state.sweep, c = $("#sweepChart");
    if (!sw || !state.meta) return;
    const s = state.meta.applianceStats[state.inputs.appliance];
    const all = Object.values(sw.predictions).flat();
    const yMax = Math.max(s.max, ...all) * 1.06;
    const i = state.inputs;
    const marker = { temperature: i.temperature, hour: Number(i.time.slice(0, 2)), household: i.household, month: Number(i.date.slice(5, 7)) }[sw.variable];
    const order = state.meta.models.filter((m) => m !== state.model).concat(state.model); // selected on top
    mount(c, () => lineChart(c, {
      x: sw.x, yDomain: [0, yMax],
      xFmt: SWEEP_FMT[sw.variable], yFmt: (v, long) => (long ? fmt(v, 3) + " kWh" : fmt(v, 1)),
      xTicks: sw.variable === "month" ? [1, 3, 5, 7, 9, 11] : sw.variable === "household" ? [1, 2, 3, 4, 5] : sw.variable === "hour" ? [0, 6, 12, 18, 23] : undefined,
      band: { lo: s.q1, hi: s.q3, label: `typical ${i.appliance} range` },
      marker,
      series: order.map((m) => ({ name: SHORT[m], color: color(m), values: sw.predictions[m], width: m === state.model ? 2.75 : 1.6, opacity: m === state.model ? 1 : 0.55 })),
    }));
    $("#sweepLegend").innerHTML = state.meta.models.map((m) => `<span style="opacity:${m === state.model ? 1 : 0.65}"><i style="background:${color(m)}"></i>${esc(SHORT[m])}</span>`).join("");
    const vals = sw.predictions[state.model], spread = Math.max(...vals) - Math.min(...vals);
    const label = { temperature: "temperature from −10 to 40 °C", hour: "the hour across the day", household: "household size from 1 to 5", month: "the month across the year" }[sw.variable];
    $("#sweepHint").innerHTML = `Varying ${label} moves the ${esc(SHORT[state.model])} prediction by only <b>${fmt(spread, 2)} kWh</b> (${fmt((spread / s.mean) * 100, 0)}% of a typical ${esc(i.appliance)} reading). The shaded band is the middle 50% of real readings.`;
  }

  // ------------------------------------------------------------------ evaluation (compare + insights)
  let evalPromise;
  function loadEvaluation() {
    if (!evalPromise) {
      evalPromise = api("/api/evaluation").then((ev) => { state.evaluation = ev; renderCompare(); renderInsights(); })
        .catch((e) => { evalPromise = null; toast("Could not load evaluation: " + e.message); });
    }
    return evalPromise;
  }

  function renderCompare() {
    const ev = state.evaluation; if (!ev) return;
    const ms = ev.metrics;
    const best = { MAE: Math.min(...ms.map((r) => r.MAE)), MSE: Math.min(...ms.map((r) => r.MSE)), RMSE: Math.min(...ms.map((r) => r.RMSE)), R2: Math.max(...ms.map((r) => r.R2)) };
    $("#testRowsHint").textContent = `${ev.testRows.toLocaleString("en-IN")} held-out readings (20%)`;
    $("#metricsTable").innerHTML = `<thead><tr><th>Model</th><th>MAE</th><th>MSE</th><th>RMSE</th><th>R²</th><th>Train R²</th><th>Fit (s)</th></tr></thead><tbody>` +
      ms.map((r) => `<tr><td><span class="mname"><i style="background:${color(r.model)}"></i>${esc(r.model)}</span></td>` +
        ["MAE", "MSE", "RMSE", "R2"].map((k) => `<td class="${r[k] === best[k] ? "best" : ""}">${fmt(r[k], 4)}</td>`).join("") +
        `<td>${r.trainR2 == null ? "–" : fmt(r.trainR2, 4)}</td><td>${fmt(r.fitSeconds, 1)}</td></tr>`).join("") + "</tbody>";
    const top = ms.find((r) => r.R2 === best.R2), spread = best.R2 - Math.min(...ms.map((r) => r.R2));
    $("#metricsNote").innerHTML = `<b>${esc(top.model)}</b> edges ahead on R², but all four models sit within <b>${fmt(spread, 4)}</b> R² of each other and of the appliance-mean benchmark (${fmt(ev.benchmarkR2, 4)}). In practice they tie. Lower is better for MAE, MSE and RMSE; higher is better for R².`;

    renderMetricChart();

    const oc = $("#overfitChart");
    mount(oc, () => dumbbell(oc, ms));

    const sc = $("#scatterChart"), sel = $("#scatterModel");
    if (!sel.dataset.bound) { sel.value = state.model; sel.addEventListener("change", () => charts.get(sc)()); sel.dataset.bound = 1; }
    mount(sc, () => scatter(sc, ev.sample, sel.value));

    const rc = $("#residualChart");
    mount(rc, () => residuals(rc, ev.residuals));
    $("#residualLegend").innerHTML = Object.keys(ev.residuals.counts).map((m) => `<span><i style="background:${color(m)}"></i>${esc(SHORT[m])}</span>`).join("");
  }

  const METRIC_INFO = {
    R2: { label: "R²", better: "higher", d: 4 }, RMSE: { label: "RMSE (kWh)", better: "lower", d: 4 },
    MAE: { label: "MAE (kWh)", better: "lower", d: 4 }, MSE: { label: "MSE (kWh²)", better: "lower", d: 4 },
  };
  function renderMetricChart() {
    const ev = state.evaluation; if (!ev) return;
    const k = state.metric, info = METRIC_INFO[k], ms = ev.metrics;
    const vals = ms.map((r) => r[k]), best = info.better === "higher" ? Math.max(...vals) : Math.min(...vals);
    const c = $("#metricChart");
    mount(c, () => hBars(c, {
      items: ms.map((r) => ({ label: SHORT[r.model], value: r[k], color: color(r.model), model: r.model })),
      domain: [0, Math.max(...vals) * 1.08], fmt: (v) => fmt(v, info.d), tickFmt: (t) => fmt(t, k === "R2" ? 1 : 2),
      tip: (d) => `<div class="tt-title">${esc(d.model)}</div>${ttRow(d.color, info.label, fmt(d.value, info.d))}${ttRow(null, "Δ vs best", (d.value - best >= 0 ? "+" : "") + fmt(d.value - best, 4))}`,
    }));
    $$("#metricSeg button").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.m === k)));
    $("#metricHint").textContent = `${info.label}: ${info.better} is better. Bars start at zero, so the near-identical lengths are the honest picture: differences appear only in the third decimal.`;
  }
  $("#metricSeg").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) { state.metric = b.dataset.m; renderMetricChart(); } });

  function dumbbell(container, ms) {
    const { svg, w, h } = frame(container);
    const vals = ms.flatMap((r) => [r.R2, r.trainR2 ?? r.R2]);
    const lo = Math.floor((Math.min(...vals) - 0.004) * 200) / 200, hi = Math.ceil((Math.max(...vals) + 0.004) * 200) / 200;
    const m = { l: 104, r: 18, t: 10, b: 40 };
    const x = lin(lo, hi, m.l, w - m.r), rowH = (h - m.t - m.b) / ms.length;
    const g = el("g", { class: "grid" }, svg);
    for (const t of ticks(lo, hi, 4)) { el("line", { x1: x(t), x2: x(t), y1: m.t, y2: h - m.b }, g); el("text", { x: x(t), y: h - m.b + 16, "text-anchor": "middle" }, svg).textContent = fmt(t, 3); }
    el("text", { x: (m.l + w - m.r) / 2, y: h - 8, "text-anchor": "middle" }, svg).textContent = `R² (zoomed axis ${fmt(lo, 3)}–${fmt(hi, 3)})`;
    ms.forEach((r, i) => {
      const cy = m.t + rowH * i + rowH / 2, c = color(r.model), tr = r.trainR2 ?? r.R2;
      el("text", { x: m.l - 12, y: cy + 4, "text-anchor": "end", class: "lbl" }, svg).textContent = SHORT[r.model];
      el("line", { x1: x(tr), x2: x(r.R2), y1: cy, y2: cy, stroke: c, "stroke-width": 2, opacity: 0.6 }, svg);
      el("circle", { cx: x(tr), cy, r: 6, fill: "none", stroke: c, "stroke-width": 2 }, svg);
      el("circle", { cx: x(r.R2), cy, r: 6, fill: c, stroke: css("--bg-1"), "stroke-width": 2 }, svg);
      const hit = el("rect", { x: 0, y: m.t + rowH * i, width: w, height: rowH, fill: "transparent" }, svg);
      hit.addEventListener("pointermove", (e) => showTip(`<div class="tt-title">${esc(r.model)}</div>${ttRow(null, "Train R²", fmt(tr, 4))}${ttRow(c, "Test R²", fmt(r.R2, 4))}${ttRow(null, "Gap", fmt(tr - r.R2, 4))}`, e.clientX, e.clientY));
      hit.addEventListener("pointerleave", hideTip);
    });
  }

  function scatter(container, sample, model) {
    const { svg, w, h } = frame(container);
    const m = { l: 42, r: 12, t: 10, b: 36 };
    const size = Math.min(w - m.l - m.r, h - m.t - m.b);
    const ox = m.l + (w - m.l - m.r - size) / 2;
    const x = lin(0, 5.2, ox, ox + size), y = lin(0, 5.2, m.t + size, m.t);
    const g = el("g", { class: "grid" }, svg);
    for (const t of [0, 1, 2, 3, 4, 5]) {
      el("line", { x1: x(t), x2: x(t), y1: y(0), y2: y(5.2) }, g); el("line", { x1: x(0), x2: x(5.2), y1: y(t), y2: y(t) }, g);
      el("text", { x: x(t), y: y(0) + 16, "text-anchor": "middle" }, svg).textContent = t;
      el("text", { x: x(0) - 8, y: y(t) + 4, "text-anchor": "end" }, svg).textContent = t;
    }
    el("text", { x: x(2.6), y: y(0) + 32, "text-anchor": "middle" }, svg).textContent = "Actual kWh";
    el("text", { x: 0, y: 0, transform: `translate(${ox - 32},${y(2.6)}) rotate(-90)`, "text-anchor": "middle" }, svg).textContent = "Predicted kWh";
    el("line", { x1: x(0), y1: y(0), x2: x(5.2), y2: y(5.2), stroke: "rgba(255,228,232,.35)", "stroke-dasharray": "4 4" }, svg);
    const c = color(model), pred = sample.pred[model];
    const gp = el("g", {}, svg);
    sample.actual.forEach((a, i) => el("circle", { cx: x(a).toFixed(1), cy: y(pred[i]).toFixed(1), r: 2.6, fill: c, opacity: 0.42 }, gp));
    const ring = el("circle", { r: 6, fill: "none", stroke: css("--ink"), "stroke-width": 1.5, visibility: "hidden" }, svg);
    const hit = el("rect", { x: x(0), y: y(5.2), width: size, height: size, fill: "transparent" }, svg);
    hit.addEventListener("pointermove", (e) => {
      const r = svg.getBoundingClientRect(), px = ((e.clientX - r.left) / r.width) * w, py = ((e.clientY - r.top) / r.height) * h;
      let bi = -1, bd = 14 * 14;
      sample.actual.forEach((a, i) => { const dx = x(a) - px, dy = y(pred[i]) - py, d = dx * dx + dy * dy; if (d < bd) { bd = d; bi = i; } });
      if (bi < 0) { ring.setAttribute("visibility", "hidden"); hideTip(); return; }
      ring.setAttribute("cx", x(sample.actual[bi])); ring.setAttribute("cy", y(pred[bi])); ring.setAttribute("visibility", "visible");
      showTip(`<div class="tt-title">${esc(sample.appliance[bi])}</div>${ttRow(null, "Actual", fmt(sample.actual[bi], 2) + " kWh")}${ttRow(c, "Predicted", fmt(pred[bi], 2) + " kWh")}${ttRow(null, "Error", fmt(sample.actual[bi] - pred[bi], 2))}`, e.clientX, e.clientY);
    });
    hit.addEventListener("pointerleave", () => { ring.setAttribute("visibility", "hidden"); hideTip(); });
  }

  function residuals(container, r) {
    const centers = r.edges.slice(0, -1).map((e, i) => (e + r.edges[i + 1]) / 2);
    const names = Object.keys(r.counts), maxC = Math.max(...names.flatMap((n) => r.counts[n]));
    lineChart(container, {
      x: centers, yDomain: [0, maxC * 1.08],
      xFmt: (v, long) => (long ? `${v > 0 ? "+" : ""}${fmt(v, 2)} kWh` : (v > 0 ? "+" : "") + fmt(v, 0)), yFmt: (v, long) => (long ? Math.round(v).toLocaleString("en-IN") + " readings" : Math.round(v).toLocaleString("en-IN")),
      xTicks: [-3, -2, -1, 0, 1, 2, 3], marker: 0,
      series: names.map((n) => ({ name: SHORT[n], color: color(n), values: r.counts[n], width: 1.8 })),
    });
  }

  // ------------------------------------------------------------------ insights
  const pretty = (f) => f.replace("Appliance Type_", "").replace("Season_", "Season: ").replace("Outdoor Temperature (°C)", "Temperature").replace("Household Size", "Household size").replace("day_of_week", "Day of week").replace(/^hour$/, "Hour").replace(/^month$/, "Month");

  function renderInsights() {
    const ev = state.evaluation; if (!ev) return;
    const share = ev.applianceShare, bestR2 = Math.max(...ev.metrics.map((r) => r.R2));
    $("#shareNum").textContent = fmt(share * 100, 1) + "%";
    $("#shareText").textContent = `~${Math.round(share * 100 / 5) * 5}%`;
    $("#benchR2").textContent = fmt(ev.benchmarkR2, 3);
    $("#bestR2").textContent = fmt(bestR2, 3);
    $("#noiseText").textContent = fmt((1 - share) * 100, 0) + "%";
    requestAnimationFrame(() => ($("#ringFg").style.strokeDashoffset = String(314.16 * (1 - share))));

    renderImportance();

    const bc = $("#boxChart"), st = state.meta.applianceStats;
    mount(bc, () => boxes(bc, st));

    const cc = $("#corrChart");
    mount(cc, () => hBars(cc, {
      items: Object.entries(ev.correlations).map(([k, v]) => ({ label: pretty(k), value: v, color: v < 0 ? css("--slate") : css("--mauve") })),
      domain: [-1, 1], fmt: (v) => (v > 0 ? "+" : "") + fmt(v, 3), tickFmt: (t) => fmt(t, 1),
    }));
  }

  function renderImportance() {
    const ev = state.evaluation; if (!ev) return;
    const k = state.impKey, c = $("#impChart");
    let items, domain, f;
    if (k === "Linear") {
      items = Object.entries(ev.linearCoefficients).map(([n, v]) => ({ label: pretty(n), value: v, color: v < 0 ? css("--slate") : css("--m1"), dim: !n.startsWith("Appliance") })).sort((a, b) => b.value - a.value);
      const mx = Math.max(...items.map((d) => Math.abs(d.value))) * 1.1; domain = [-mx, mx]; f = (v) => (v > 0 ? "+" : "") + fmt(v, 3);
    } else {
      items = Object.entries(ev.importance[k]).map(([n, v]) => ({ label: pretty(n), value: v, color: color(k), dim: !n.startsWith("Appliance") })).sort((a, b) => b.value - a.value);
      domain = [0, Math.max(...items.map((d) => d.value)) * 1.1]; f = (v) => fmt(v * 100, 1) + "%";
    }
    mount(c, () => hBars(c, { items, domain, fmt: f, tickFmt: (t) => (k === "Linear" ? fmt(t, 1) : fmt(t * 100, 0) + "%") }));
    $$("#impSeg button").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.k === k)));
    $("#impHint").textContent = k === "Linear"
      ? "Linear coefficients on standardised features: kWh change per one standard deviation. Appliance dummies dominate; everything else is ≈ 0. Air Conditioning and Fall are the baselines."
      : "Share of error reduction from each feature. Appliance columns (bright) carry nearly everything. Air Conditioning and Fall are the baseline categories dropped by one-hot encoding.";
  }
  $("#impSeg").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) { state.impKey = b.dataset.k; renderImportance(); } });

  function boxes(container, st) {
    const { svg, w, h } = frame(container);
    const rows = Object.entries(st).sort((a, b) => b[1].median - a[1].median);
    const labelW = Math.max(...rows.map(([n]) => textW(n))) + 14;
    const m = { l: labelW, r: 16, t: 6, b: 24 };
    const x = lin(0, 5.2, m.l, w - m.r), rowH = (h - m.t - m.b) / rows.length, bh = Math.min(18, rowH - 8);
    const g = el("g", { class: "grid" }, svg);
    for (const t of [0, 1, 2, 3, 4, 5]) { el("line", { x1: x(t), x2: x(t), y1: m.t, y2: h - m.b }, g); el("text", { x: x(t), y: h - 6, "text-anchor": "middle" }, svg).textContent = t + (t === 5 ? " kWh" : ""); }
    rows.forEach(([name, s], i) => {
      const cy = m.t + rowH * i + rowH / 2, heavy = HEAVY.has(name), c = heavy ? css("--brass") : css("--mauve");
      const sel = name === state.inputs.appliance;
      el("text", { x: labelW - 10, y: cy + 4, "text-anchor": "end", class: "lbl", "font-weight": sel ? 600 : null, style: sel ? `fill:${css("--ink")}` : null }, svg).textContent = name;
      el("line", { x1: x(s.min), x2: x(s.max), y1: cy, y2: cy, stroke: c, opacity: 0.55 }, svg);
      for (const v of [s.min, s.max]) el("line", { x1: x(v), x2: x(v), y1: cy - 5, y2: cy + 5, stroke: c, opacity: 0.55 }, svg);
      el("rect", { x: x(s.q1), y: cy - bh / 2, width: Math.max(2, x(s.q3) - x(s.q1)), height: bh, rx: 4, fill: c, opacity: sel ? 0.75 : 0.42 }, svg);
      el("line", { x1: x(s.median), x2: x(s.median), y1: cy - bh / 2 - 2, y2: cy + bh / 2 + 2, stroke: css("--ink"), "stroke-width": 2 }, svg);
      const hit = el("rect", { x: 0, y: m.t + rowH * i, width: w, height: rowH, fill: "transparent" }, svg);
      hit.addEventListener("pointermove", (e) => showTip(`<div class="tt-title">${esc(name)}</div>${ttRow(null, "Min – max", `${fmt(s.min)} – ${fmt(s.max)}`)}${ttRow(c, "Middle 50%", `${fmt(s.q1)} – ${fmt(s.q3)}`)}${ttRow(null, "Median", fmt(s.median))}${ttRow(null, "Readings", s.count.toLocaleString("en-IN"))}`, e.clientX, e.clientY));
      hit.addEventListener("pointerleave", hideTip);
    });
  }

  // ------------------------------------------------------------------ planner
  const savePlanner = () => { store.set("planner", state.planner); updateBadge(); };
  const updateBadge = () => { const b = $("#plannerCount"); b.textContent = state.planner.length; b.hidden = !state.planner.length; };

  function addToPlanner() {
    if (!state.preds) return;
    const perDay = clamp(Number($("#perDay").value) || 1, 0.25, 48);
    const i = state.inputs;
    state.planner.push({
      id: Date.now().toString(36) + Math.random().toString(36).slice(2, 6),
      appliance: i.appliance, model: state.model, kwh: state.preds.predictions[state.model], perDay,
      date: i.date, time: i.time, temperature: i.temperature, household: i.household, season: season(),
    });
    savePlanner();
    toast(`${i.appliance} added to planner · ${fmt(state.preds.predictions[state.model] * perDay, 2)} kWh/day`);
  }

  function renderPlanner() {
    const p = state.planner, t = state.tariff;
    $("#plannerEmpty").hidden = p.length > 0;
    $("#plannerTable").hidden = !p.length;
    $("#plannerTable").innerHTML = p.length ? `<thead><tr><th>Appliance</th><th>kWh / use</th><th>Uses / day</th><th>kWh / day</th><th>₹ / day</th><th>₹ / month</th><th></th></tr></thead><tbody>` +
      p.map((r) => `<tr data-id="${r.id}">
        <td><div class="p-app">${icon(r.appliance)}<div>${esc(r.appliance)}<small>${esc(SHORT[r.model])} · ${esc(r.date)} ${esc(r.time)} · ${fmt(r.temperature, 1)} °C · ${r.household}p</small></div></div></td>
        <td>${fmt(r.kwh, 3)}</td>
        <td><input class="glass-input" type="number" min="0.25" max="48" step="0.25" value="${r.perDay}" aria-label="Uses per day for ${esc(r.appliance)}"></td>
        <td>${fmt(r.kwh * r.perDay, 2)}</td><td>${rupee(r.kwh * r.perDay * t)}</td><td>${rupee(r.kwh * r.perDay * t * 30, 0)}</td>
        <td><button class="icon-btn" type="button" aria-label="Remove ${esc(r.appliance)}">×</button></td></tr>`).join("") + "</tbody>" : "";

    const day = p.reduce((s, r) => s + r.kwh * r.perDay, 0);
    $("#dayKwh").textContent = fmt(day, 2); $("#dayCost").textContent = rupee(day * t);
    $("#monthKwh").textContent = fmt(day * 30, 1); $("#monthCost").textContent = rupee(day * t * 30, 0);
    const by = {}; p.forEach((r) => (by[r.appliance] = (by[r.appliance] || 0) + r.kwh * r.perDay));
    $("#shareBars").innerHTML = Object.entries(by).sort((a, b) => b[1] - a[1]).map(([a, v]) => {
      const pct = day ? (v / day) * 100 : 0;
      return `<div class="sb"><span>${esc(a)}</span><span class="pct">${fmt(pct, 0)}%</span><div class="track"><span style="width:${pct}%"></span></div></div>`;
    }).join("") || `<span class="hint">Nothing yet.</span>`;
  }

  $("#plannerTable").addEventListener("change", (e) => {
    const row = e.target.closest("tr[data-id]"); if (!row || e.target.tagName !== "INPUT") return;
    const item = state.planner.find((r) => r.id === row.dataset.id); if (!item) return;
    item.perDay = clamp(Number(e.target.value) || 0.25, 0.25, 48); savePlanner(); renderPlanner();
  });
  $("#plannerTable").addEventListener("click", (e) => {
    const b = e.target.closest(".icon-btn"); if (!b) return;
    const id = b.closest("tr").dataset.id;
    state.planner = state.planner.filter((r) => r.id !== id); savePlanner(); renderPlanner();
  });
  $("#clearPlanner").addEventListener("click", () => {
    if (!state.planner.length) return;
    if (confirm(`Remove all ${state.planner.length} planner entries?`)) { state.planner = []; savePlanner(); renderPlanner(); }
  });
  $("#exportCsv").addEventListener("click", () => {
    if (!state.planner.length) { toast("Planner is empty"); return; }
    const t = state.tariff, head = ["Appliance", "Model", "Date", "Time", "Temperature (C)", "Household", "Season", "kWh per use", "Uses per day", "kWh per day", "Cost per day (INR)", "Cost per month (INR)"];
    const lines = state.planner.map((r) => [r.appliance, r.model, r.date, r.time, r.temperature, r.household, r.season, r.kwh.toFixed(4), r.perDay, (r.kwh * r.perDay).toFixed(4), (r.kwh * r.perDay * t).toFixed(2), (r.kwh * r.perDay * t * 30).toFixed(2)]);
    const csv = [head, ...lines].map((row) => row.map((v) => `"${String(v).replace(/"/g, '""')}"`).join(",")).join("\n");
    const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(new Blob([csv], { type: "text/csv" })), download: "energy-planner.csv" });
    a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });
  $("#tariff").addEventListener("input", (e) => {
    const v = Number(e.target.value); if (!(v >= 0)) return;
    state.tariff = v; store.set("tariff", v); renderPlanner(); renderResult();
  });

  // ------------------------------------------------------------------ boot
  function setStatus(ok, text) { $("#status").className = "status " + (ok ? "ok" : "err"); $("#statusText").textContent = text; }

  async function boot() {
    $("#tariff").value = state.tariff;
    updateBadge();
    $$(".topbar, #resultCard, .insight-hero, .totals").forEach((g) => g.classList.add("liquid"));
    try {
      state.meta = await api("/api/meta");
      setStatus(true, `${state.meta.models.length} models ready`);
    } catch (e) {
      setStatus(false, "API offline");
      toast("Cannot reach the API. Start it with: .venv/bin/uvicorn server:app --port 8000");
      return;
    }
    if (!state.meta.appliances.includes(state.inputs.appliance)) state.inputs = { ...DEFAULT_INPUTS };
    buildControls();
    syncControls();
    requestPredict();
    showView(location.hash.slice(1) || "predict", false);
    loadEvaluation(); // warm up in the background
    if (document.fonts?.ready) document.fonts.ready.then(placeIndicator);
  }
  boot();
})();
