// PV-Mapper system monitor (/system): load, jobs with ETA, health, requests, switching the PC off (pvmapper/web/sysmon.py)
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const fmt = (x, d = 0) => x == null || Number.isNaN(x) ? "–" : Number(x).toLocaleString("de-DE", { minimumFractionDigits: d, maximumFractionDigits: d });
const gb = (b) => b == null ? "–" : fmt(b / 2 ** 30, b >= 10 * 2 ** 30 ? 0 : 1) + " GB";
const rate = (b) => b == null ? "–" : b > 2 ** 20 ? fmt(b / 2 ** 20, 1) + " MB/s" : fmt(b / 1024, 0) + " kB/s";
const hm = (t) => t ? new Date(t * 1000).toLocaleTimeString("de-DE", { hour: "2-digit", minute: "2-digit" }) : "–";
const dur = (s) => { if (s == null) return "–"; s = Math.round(s); const h = Math.floor(s / 3600), m = Math.round((s % 3600) / 60); return h ? `${h} h ${m} min` : m ? `${m} min` : `${s} s`; };
const KIND = { buildings: "Gebäude prüfen", sync: "PV-Map-Abgleich", train: "Training", area: "Gebiet", ai_masks: "KI-Masken", roofshape: "Dachformen",
  ground_inventory: "Freiflächen-Bestand", ground_scan: "Freiflächen-Suchlauf", ground_capacity: "Freiflächen-Leistung", ground_register: "Register",
  ground_history: "Baudatum", history_eval: "Test Zeitreihe", nir_eval: "Test Infrarot", shape_eval: "Test Formregeln" };
async function api(path, opt = {}) {
  const r = await fetch(path, opt.json ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(opt.json) } : {});
  const t = await r.text(); let d; try { d = JSON.parse(t); } catch { d = { detail: t }; }
  if (!r.ok) throw new Error(d.detail || r.statusText); return d;
}
const tip = $("#tip");
function showTip(e, html) { tip.innerHTML = html; tip.style.display = "block"; tip.style.left = (e.clientX + 12) + "px"; tip.style.top = (e.clientY - 28) + "px"; }
function hideTip() { tip.style.display = "none"; }

// one series per tile: a sparkline with a crosshair tooltip (single series → no legend; the tile title names it)
function spark(hist, key, max, unit, f = (v) => fmt(v, 0)) {
  const pts = hist.filter((s) => s[key] != null); if (pts.length < 2) return '<svg class="spark"></svg>';
  const t0 = pts[0].t, t1 = pts[pts.length - 1].t, W = 300, H = 38, mx = max || Math.max(1, ...pts.map((p) => p[key]));
  const xy = pts.map((p) => [(p.t - t0) / Math.max(1, t1 - t0) * W, H - 2 - (p[key] / mx) * (H - 4)]);
  const d = xy.map(([x, y], i) => (i ? "L" : "M") + x.toFixed(1) + " " + y.toFixed(1)).join("");
  return `<svg class="spark" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" data-key="${key}" data-unit="${esc(unit)}">
    <path class="a" d="${d}L${W} ${H}L0 ${H}Z"/><path class="l" d="${d}" vector-effect="non-scaling-stroke"/><line class="x" y1="0" y2="${H}" x1="-5" x2="-5"/></svg>`;
}
function bindSparks(hist) {
  document.querySelectorAll(".spark[data-key]").forEach((sv) => {
    const key = sv.dataset.key, unit = sv.dataset.unit, pts = hist.filter((s) => s[key] != null); if (pts.length < 2) return;
    const ln = sv.querySelector("line.x");
    sv.onmousemove = (e) => { const r = sv.getBoundingClientRect(), f = (e.clientX - r.left) / r.width, i = Math.max(0, Math.min(pts.length - 1, Math.round(f * (pts.length - 1)))), p = pts[i];
      const x = (p.t - pts[0].t) / Math.max(1, pts[pts.length - 1].t - pts[0].t) * 300; ln.setAttribute("x1", x); ln.setAttribute("x2", x);
      const v = key === "rx" || key === "tx" ? rate(p[key]) : fmt(p[key], 0) + " " + unit; showTip(e, `${hm(p.t)} · ${esc(v)}`); };
    sv.onmouseleave = () => { ln.setAttribute("x1", -5); ln.setAttribute("x2", -5); hideTip(); };
  });
}

let STATS = null;
function renderTiles(d) {
  const h = d.history, last = h[h.length - 1] || {}, g = (d.gpus || [])[0] || {}, mem = d.mem || {};
  const dsk = (d.disks || []).map((x) => x.total ? `${x.path}: ${gb(x.free)} frei` : "").filter(Boolean).join(" · ");
  const tiles = [
    ["Prozessor", last.cpu != null ? fmt(last.cpu) + " %" : "–", `Last ${(d.load || []).join(" / ")} · ${d.cores || "?"} Kerne`, spark(h, "cpu", 100, "%")],
    ["Arbeitsspeicher", mem.total ? fmt(100 * mem.used / mem.total) + " %" : "–", `${gb(mem.used)} von ${gb(mem.total)}`, spark(h, "mem", 100, "%")],
    ["Grafikkarte", last.gpu != null ? fmt(last.gpu) + " %" : "–", esc(g.name || "keine GPU-Daten") + (g.power_w != null ? ` · ${fmt(g.power_w)} W` : ""), spark(h, "gpu", 100, "%")],
    ["Grafikspeicher", last.vram != null ? fmt(last.vram) + " %" : "–", g.vram_total ? `${gb(g.vram_used)} von ${gb(g.vram_total)}` : "", spark(h, "vram", 100, "%")],
    ["Temperatur GPU", g.temp != null ? fmt(g.temp) + " °C" : "–", "Warnung ab 90 °C", spark(h, "gpu_temp", 100, "°C")],
    ["Temperatur CPU", d.cpu_temp != null ? fmt(d.cpu_temp) + " °C" : "–", "Warnung ab 80 °C", spark(h, "cpu_temp", 100, "°C")],
    ["Netz empfangen", rate(last.rx), "Luftbilder, Downloads", spark(h, "rx", 0, "")],
    ["Netz gesendet", rate(last.tx), "Ergebnisse an PV-Map", spark(h, "tx", 0, "")],
    ["Speicher", (d.disks || [])[0] && d.disks[0].total ? fmt(100 * d.disks[0].used / d.disks[0].total) + " %" : "–", dsk, ""],
  ];
  $("#tiles").innerHTML = tiles.map(([l, v, s, sp]) => `<div class="tile"><div class="lbl">${l}</div><div class="val">${v}</div><div class="sub">${s}</div>${sp}</div>`).join("");
  bindSparks(h);
}
function renderJobs(d) {
  const L = { gpu: "Grafikkarte (Prüfen, Training)", cpu: "Freiflächen (Cloud-Aufträge)", net: "Luftbild-Abrufe (Freiflächen)" };
  $("#jobs").innerHTML = d.jobs.lanes.map((ln) => {
    const items = ln.items.map((j) => { const nm = esc(j.name || j.id), k = esc(KIND[j.kind] || j.kind);
      if (j.status === "running") { const pct = j.total ? 100 * j.done / j.total : null;
        return `<div class="job"><div class="t"><b>${nm}</b><span class="k">${k} · läuft seit ${dur(j.elapsed_s)}</span><span class="e">${j.end ? "fertig etwa " + hm(j.end) + " (noch " + dur(j.eta_s) + ")" : "Ende unbekannt"}</span></div>
          ${pct != null ? `<div class="bar" title="${fmt(j.done)} von ${fmt(j.total)}"><i style="width:${pct.toFixed(1)}%"></i></div><div class="small muted">${fmt(j.done)} von ${fmt(j.total)}</div>` : ""}</div>`; }
      return `<div class="job"><div class="t"><b>${nm}</b><span class="k">${k} · wartet${j.typical_s ? " · dauert meist " + dur(j.typical_s) : ""}</span><span class="e">${j.start ? "Start etwa " + hm(j.start) + (j.end ? ", Ende " + hm(j.end) : "") : "Zeit unbekannt"}</span></div></div>`; }).join("");
    return `<div class="lane"><h3>${L[ln.lane]}${ln.busy ? (ln.idle_at ? ` · frei etwa ${hm(ln.idle_at)}` : "") : " · frei"}</h3>${items || '<div class="small muted">kein Auftrag</div>'}</div>`;
  }).join("");
  const gl = d.jobs.lanes.find((l) => l.lane === "gpu") || { items: [] }, cur = gl.items.find((j) => j.status === "running");
  const all = d.jobs.lanes.filter((l) => l.busy), idle = all.length && all.every((l) => l.idle_at) ? Math.max(...all.map((l) => l.idle_at)) : null;
  $("#pw-cur").textContent = cur ? `„${cur.name || cur.id}“ – ${cur.end ? "voraussichtlich gegen " + hm(cur.end) : "Ende unbekannt"}` : "es läuft gerade kein Auftrag";
  $("#pw-q").textContent = all.length ? (idle ? `voraussichtlich gegen ${hm(idle)}` : "Ende noch nicht abschätzbar") : "nichts in der Warteschlange – entspricht „sofort“";
}
function renderPower(p) {
  const el = $("#pwstate"); let t = "";
  if (p.mode === "current") t = "Wird ausgeschaltet, sobald der laufende Auftrag fertig ist.";
  if (p.mode === "queue") t = "Wird ausgeschaltet, wenn alle Aufträge fertig sind.";
  if (p.scheduled) t = (t ? t + " " : "") + `Ausschalten geplant um ${hm(p.scheduled.at)}.`;
  el.style.display = t ? "block" : "none";
  el.innerHTML = t ? `⏻ ${esc(t)} <button id="pw-cancel">Abbrechen</button>` : "";
  const c = $("#pw-cancel"); if (c) c.onclick = () => power("cancel");
}
function renderRequests(r) {
  const sv = $("#reqbars"), n = r.per_min.length, mx = Math.max(1, ...r.per_min), W = 600, H = 70, bw = W / n;
  sv.innerHTML = r.per_min.map((v, i) => { const h = v / mx * (H - 4); return `<rect x="${(i * bw + 1).toFixed(1)}" y="${(H - h).toFixed(1)}" width="${Math.max(1, bw - 2).toFixed(1)}" height="${h.toFixed(1)}" rx="2" data-i="${i}" data-v="${v}"/>`; }).join("");
  sv.querySelectorAll("rect").forEach((rc) => { rc.onmousemove = (e) => showTip(e, `vor ${n - 1 - rc.dataset.i} min · ${rc.dataset.v} Anfragen`); rc.onmouseleave = hideTip; });
  $("#reqsum").innerHTML = `${fmt(r.total)} Anfragen · ${r.errors ? `<b style="color:var(--bad)">${r.errors} Serverfehler</b>` : "keine Serverfehler"} · Geräte: ${r.clients.map((c) => `${esc(c.ip)} (${fmt(c.n)})`).join(", ") || "–"}`;
  $("#reqlast").innerHTML = `<tr><th>Zeit</th><th>Gerät</th><th>Aufruf</th><th class="num">Status</th><th class="num">ms</th></tr>` +
    r.last.slice(0, 12).map((x) => `<tr><td>${hm(x.t)}</td><td>${esc(x.ip)}</td><td>${esc(x.method)} ${esc(x.path)}</td><td class="num">${x.status}</td><td class="num">${fmt(x.ms)}</td></tr>`).join("");
}
async function loadStats() {
  try { const d = await api("/api/system/stats"); STATS = d; renderTiles(d); renderJobs(d); renderPower(d.power); renderRequests(d.requests);
    $("#upd").textContent = "aktualisiert " + new Date().toLocaleTimeString("de-DE"); }
  catch (e) { $("#upd").textContent = "keine Verbindung: " + e.message; }
}
const ICON = { ok: "✓", warn: "!", fail: "✗" }, WORD = { ok: "in Ordnung", warn: "Warnung", fail: "Fehler" };
async function loadHealth() {
  try { const d = await api("/api/system/health");
    $("#health").innerHTML = d.checks.map((c) => `<tr><td>${esc(c.name)}</td><td><span class="st ${c.status}">${ICON[c.status]} ${WORD[c.status]}</span></td><td class="muted">${esc(c.detail)}</td></tr>`).join(""); }
  catch (e) { $("#health").innerHTML = `<tr><td class="muted">${esc(e.message)}</td></tr>`; }
}
$("#h-re").onclick = (e) => { e.preventDefault(); $("#health").innerHTML = '<tr><td class="muted">prüft …</td></tr>'; loadHealth(); };

const ASK = { now: "Den Rechner jetzt ausschalten? Laufende Aufträge brechen ab.", current: "Ausschalten, sobald der laufende Auftrag fertig ist?",
  queue: "Ausschalten, wenn alle Aufträge fertig sind?", at: "Ausschalten um {t}?" };
async function power(action) {
  const at = $("#pw-at").value;
  if (action !== "cancel" && !confirm(ASK[action].replace("{t}", at))) return;
  const m = $("#pw-msg"); m.className = "msg"; m.textContent = "…";
  try { const r = await api("/api/system/power", { json: { action, at, confirm: action === "cancel" ? null : "AUS" } });
    renderPower(r.power); m.textContent = action === "now" ? "Der Rechner schaltet sich in wenigen Sekunden aus." : action === "cancel" ? "Ausschalten abgebrochen." : "Vorgemerkt."; }
  catch (e) { m.className = "msg err"; m.textContent = e.message; }
}
document.querySelectorAll(".pw [data-act]").forEach((b) => b.onclick = () => power(b.dataset.act));

loadStats(); loadHealth();
setInterval(loadStats, 5000); setInterval(loadHealth, 60000);
