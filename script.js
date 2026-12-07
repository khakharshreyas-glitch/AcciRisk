// AcciRisk — Simple Vanilla JavaScript (script.js)
// This block initializes authentication state and map layer variables for the app.

let authToken = localStorage.getItem("accirisk_token") || "";
let currentUser = null;
let routeMap = null;
let routeLayer = null;
let hotspotLayer = null;

// This list contains US state abbreviations used by the application.
const US_STATES = [
  "CA", "TX", "FL", "NY", "PA", "OH", "IL", "NC", "GA", "WA", "AZ", "CO", "MI", "NJ", "VA", "TN", "MA",
  "OR", "SC", "MN", "AL", "AR", "CT", "DC", "DE", "IA", "ID", "IN", "KS", "KY", "LA", "MD", "ME", "MO",
  "MS", "MT", "ND", "NE", "NH", "NM", "NV", "OK", "RI", "SD", "UT", "VT", "WI", "WV", "WY",
];

// This helper selects an HTML element using its ID.
function byId(id) {
  return document.getElementById(id);
}

// This helper creates an HTML element, sets its text, and adds CSS classes.
function makeEl(tag, text, classes) {
  const el = document.createElement(tag);
  if (text !== undefined && text !== null) el.textContent = text;
  if (classes) classes.forEach((c) => el.classList.add(c));
  return el;
}

// This helper creates a button and attaches its click handler.
function makeBtn(label, cls, onClick) {
  const btn = makeEl("button", label, ["btn", cls, "btn-sm"]);
  btn.type = "button";
  btn.addEventListener("click", onClick);
  return btn;
}

// This function displays a status or error message in the page banner.
function showBanner(msg, type) {
  const b = byId("status-banner");
  b.textContent = msg;
  b.classList.remove("hidden", "status-info", "status-error", "status-success");
  b.classList.add("status-" + (type || "info"));
}

// This function runs an asynchronous task and displays errors if it fails.
async function runTask(fn) {
  try {
    await fn();
  } catch (err) {
    showBanner(err.message, "error");
  }
}

// This function sends API requests and includes the saved authentication token.
async function apiFetch(url, method, bodyObj) {
  const headers = { "Content-Type": "application/json" };
  if (authToken) headers.Authorization = "Bearer " + authToken;
  const opt = { method: method || "GET", headers: headers };
  if (bodyObj) opt.body = JSON.stringify(bodyObj);

  const resp = await fetch(url, opt);
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) throw new Error(data.detail || data.error || "Request failed");
  return data;
}

// This function renders dashboard statistic tiles inside the selected container.
function renderTiles(boxId, pairs) {
  const box = byId(boxId);
  box.textContent = "";
  pairs.forEach((p) => {
    const tile = makeEl("div", null, ["stat-tile"]);
    tile.appendChild(makeEl("div", p[0], ["label"]));
    tile.appendChild(makeEl("div", p[1], ["value"]));
    box.appendChild(tile);
  });
}

// --- 1. Auth & Role UI ---
// This function loads system status and updates the operations KPI strip.
function refreshOpsStrip() {
  if (!currentUser) return;
  runTask(async () => {
    const st = await apiFetch("/api/status", "GET");
    const c = st.table_counts;
    let roleText = "Road User";
    if (currentUser.role === "safety_analyst") roleText = "Toll Officer / Admin";
    renderTiles("ops-kpi-strip", [
      ["US Highway Records", c.accidents.toLocaleString()],
      ["Active Role", roleText],
      ["Pending Concerns", String(c.pending_investigations)],
      ["Logged Risk Scans", String(c.predictions)],
    ]);
  });
}

// This function adjusts visible sections and controls based on the signed-in user role.
function updateRoleUI() {
  const badge = byId("role-badge");
  const sections = ["ops-kpi-strip", "scanner-section", "route-section", "investigation-section"];
  badge.classList.remove("badge-guest", "badge-user", "badge-analyst");

  if (!currentUser) {
    badge.textContent = "Guest (Sign In Required)";
    badge.classList.add("badge-guest");
    byId("logout-btn").classList.add("hidden");
    byId("auth-forms").classList.remove("hidden");
    byId("logged-in-summary").classList.add("hidden");
    sections.concat(["history-section", "hotspot-summary-box"]).forEach((id) => byId(id).classList.add("hidden"));
    if (routeLayer) routeLayer.clearLayers();
    if (hotspotLayer) hotspotLayer.clearLayers();
    return;
  }

  if (currentUser.role === "safety_analyst") {
    badge.textContent = "Toll Officer / Admin · " + currentUser.name;
    badge.classList.add("badge-analyst");
    byId("history-section").classList.remove("hidden");
    byId("inv-action-col").classList.remove("hidden");
    loadPredictionHistory();
  } else {
    badge.textContent = "Road User · " + currentUser.name;
    badge.classList.add("badge-user");
    byId("history-section").classList.add("hidden");
    byId("inv-action-col").classList.add("hidden");
  }

  byId("logout-btn").classList.remove("hidden");
  byId("auth-forms").classList.add("hidden");
  byId("logged-in-summary").textContent = "Active Session: " + currentUser.name + " (" + currentUser.email + ")";
  byId("logged-in-summary").classList.remove("hidden");
  sections.forEach((id) => byId(id).classList.remove("hidden"));

  initRouteMap();
  refreshOpsStrip();
  loadInvestigations();
  handleLoadHotspots();
}

// This function submits login or registration details and stores the returned token.
function submitAuth(url, bodyObj, msg) {
  byId("status-banner").classList.add("hidden");
  runTask(async () => {
    const data = await apiFetch(url, "POST", bodyObj);
    authToken = data.token;
    localStorage.setItem("accirisk_token", authToken);
    currentUser = data.user;
    updateRoleUI();
    showBanner(msg + " (" + currentUser.name + ")", "success");
  });
}

// --- 2. Severity Scanner ---
// This function submits accident inputs and displays the severity prediction result.
function handlePredict(event) {
  event.preventDefault();
  byId("status-banner").classList.add("hidden");
  runTask(async () => {
    const res = await apiFetch("/api/predict", "POST", {
      date_time: byId("pred-datetime").value, state: byId("pred-state").value,
      latitude: Number(byId("pred-lat").value), longitude: Number(byId("pred-lng").value),
      temperature: Number(byId("pred-temp").value), humidity: Number(byId("pred-humidity").value),
      visibility: Number(byId("pred-visibility").value), weather_condition: byId("pred-weather").value,
    });

    const sev = res.predicted_severity;
    const badge = byId("severity-badge");
    badge.textContent = "Severity " + sev;
    badge.classList.remove("sev-1", "sev-2", "sev-3", "sev-4");
    badge.classList.add("sev-" + sev);
    byId("severity-text").textContent = res.severity_label + " (Record #" + res.prediction_id + ")";
    byId("prediction-disclaimer").textContent = res.disclaimer;

    document.querySelectorAll(".meter-step").forEach((s) => {
      s.classList.remove("active-1", "active-2", "active-3", "active-4");
      if (Number(s.dataset.level) === sev) s.classList.add("active-" + sev);
    });

    const h = res.historical_context;
    const wTxt = h.top_severe_weather.map((w) => w.weather_condition + " (" + w.severe_count + ")").join(", ");
    byId("historical-risk-box").textContent = "Historical " + h.state + ": " + h.total_accidents.toLocaleString() + " crashes, " + h.severe_share_pct + "% severe. Top weather: " + (wTxt || "N/A");
    byId("prediction-result").classList.remove("hidden");
    refreshOpsStrip();
    if (currentUser && currentUser.role === "safety_analyst") loadPredictionHistory();
  });
}

// --- 3. Route Comparison & Toll Hotspots ---
// This function initializes the Leaflet map and its route and hotspot layers.
function initRouteMap() {
  if (typeof L === "undefined") return;
  if (!routeMap) {
    routeMap = L.map("route-map").setView([39.5, -98.35], 4);
    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", { maxZoom: 18, attribution: "&copy; OpenStreetMap" }).addTo(routeMap);
    routeLayer = L.layerGroup().addTo(routeMap);
    hotspotLayer = L.layerGroup().addTo(routeMap);
  }
  routeMap.invalidateSize();
}

// This function draws a route line on the map with its color and popup label.
function drawRouteLine(geom, clr, lbl) {
  return L.polyline(geom.coordinates.map((p) => [p[1], p[0]]), { color: clr, weight: 5, opacity: 0.85 }).bindPopup(lbl).addTo(routeLayer);
}

// This function requests route comparison and displays route distance and accident exposure.
function handleRouteCompare(event) {
  event.preventDefault();
  const box = byId("route-summary-box");
  const btn = byId("route-submit-btn");
  btn.disabled = true;
  btn.textContent = "Comparing...";
  box.textContent = "Calculating road routes and historical exposure...";
  box.classList.remove("hidden");

  runTask(async () => {
    const res = await apiFetch("/api/routes/compare", "POST", {
      start_location: byId("route-start").value.trim(),
      end_location: byId("route-end").value.trim(),
    });
    initRouteMap();
    routeLayer.clearLayers();
    L.circleMarker([res.start.lat, res.start.lng], { radius: 6, color: "#fff" }).bindPopup("Start").addTo(routeLayer);
    L.circleMarker([res.end.lat, res.end.lng], { radius: 6, color: "#fff" }).bindPopup("End").addTo(routeLayer);

    const o = res.original_route;
    let bounds = drawRouteLine(o.geometry, "#ef4444", "Original (" + o.distance_km + " km)").getBounds();
    box.textContent = "";
    box.appendChild(makeEl("p", "Original Route (Red): " + o.distance_km + " km, ~" + o.duration_min + " min | " + o.total_accidents_near_route + " accidents (" + o.severe_accidents_near_route + " severe)", ["route-info", "route-orig"]));

    if (res.alternative_available && res.alternative_route) {
      const a = res.alternative_route;
      bounds = bounds.extend(drawRouteLine(a.geometry, "#22c55e", "Alternative (" + a.distance_km + " km)").getBounds());
      box.appendChild(makeEl("p", "Alternative Route (Green): " + a.distance_km + " km, ~" + a.duration_min + " min | " + a.total_accidents_near_route + " accidents (" + a.severe_accidents_near_route + " severe)", ["route-info", "route-alt"]));
    }
    routeMap.fitBounds(bounds, { padding: [24, 24] });
    box.appendChild(makeEl("p", res.summary + " " + res.disclaimer));
  }).finally(() => {
    btn.disabled = false;
    btn.textContent = "Compare Routes";
  });
}

// This function selects a CSS class based on the recommended safety action.
function getPriorityClass(action) {
  if (action.indexOf("CCTV") !== -1) return "prio-cctv";
  if (action.indexOf("Patrol") !== -1) return "prio-patrol";
  return "prio-routine";
}

// This function fetches accident hotspots and renders them for the user role.
function handleLoadHotspots() {
  const btn = byId("load-hotspots-btn");
  btn.disabled = true;
  btn.textContent = "Loading...";

  runTask(async () => {
    const res = await apiFetch("/api/hotspots?state=" + byId("hotspot-state").value, "GET");
    initRouteMap();
    hotspotLayer.clearLayers();
    const isAdmin = res.view_mode === "analyst_detailed";
    byId("hotspot-role-note").textContent = res.description + " (" + res.hotspots.length + " in " + res.state + ")";

    const tollNote = byId("toll-ops-note");
    if (isAdmin && res.toll_insights) {
      tollNote.textContent = "Toll Dispatch — Peak Severe Hours: " + res.toll_insights.peak_hours.join(", ") + " | Severe Weather: " + res.toll_insights.top_weather.join(", ");
      tollNote.classList.remove("hidden");
    } else {
      tollNote.classList.add("hidden");
    }

    const thead = byId("hotspot-thead");
    const tbody = byId("hotspot-tbody");
    thead.textContent = "";
    tbody.textContent = "";

    const headTr = makeEl("tr");
    let cols = ["#", "Area / City", "Zone Level", "Count"];
    if (isAdmin) cols = ["#", "Highway Stretch / City", "Total", "Severe (3-4)", "Night", "Signal/Junc", "Toll Priority"];
    cols.forEach((c) => headTr.appendChild(makeEl("th", c)));
    thead.appendChild(headTr);

    const pts = [];
    res.hotspots.forEach((s, i) => {
      pts.push([s.lat, s.lng]);
      const tr = makeEl("tr");
      tr.appendChild(makeEl("td", String(i + 1)));
      if (isAdmin) {
        tr.appendChild(makeEl("td", s.city + " · " + s.street));
        tr.appendChild(makeEl("td", String(s.total_accidents)));
        tr.appendChild(makeEl("td", s.severe_accidents + " (" + s.severe_rate_pct + "%)"));
        tr.appendChild(makeEl("td", String(s.night_accidents)));
        tr.appendChild(makeEl("td", String(s.junction_signal_count)));
        const pTd = makeEl("td");
        pTd.appendChild(makeEl("span", s.priority_action, ["pill-priority", getPriorityClass(s.priority_action)]));
        tr.appendChild(pTd);
        L.circleMarker([s.lat, s.lng], { radius: 10, color: "#ef4444", fillColor: "#ef4444", fillOpacity: 0.45 }).bindPopup(s.city + " · " + s.street + " (" + s.priority_action + ")").addTo(hotspotLayer);
      } else {
        tr.appendChild(makeEl("td", s.city + " Area (" + s.lat.toFixed(2) + ", " + s.lng.toFixed(2) + ")"));
        tr.appendChild(makeEl("td", s.zone_level));
        tr.appendChild(makeEl("td", String(s.total_accidents)));
        L.circleMarker([s.lat, s.lng], { radius: 13, color: "#f59e0b", fillColor: "#f59e0b", fillOpacity: 0.35 }).bindPopup(s.city + " — " + s.total_accidents + " accidents").addTo(hotspotLayer);
      }
      tbody.appendChild(tr);
    });

    if (pts.length > 0) routeMap.fitBounds(L.latLngBounds(pts), { padding: [30, 30] });
    byId("hotspot-summary-box").classList.remove("hidden");
  }).finally(() => {
    btn.disabled = false;
    btn.textContent = "Load Toll Hotspots";
  });
}

// --- 4. Investigations & 5. Audit History CRUD ---
// This function loads investigation records and displays their actions and statuses.
function loadInvestigations() {
  if (!currentUser) return;
  runTask(async () => {
    const data = await apiFetch("/api/investigations", "GET");
    const tbody = byId("investigations-tbody");
    tbody.textContent = "";
    const isAdmin = currentUser.role === "safety_analyst";

    data.investigations.forEach((inv) => {
      const tr = makeEl("tr");
      let locText = "";
      if (inv.location) locText = " (" + inv.location + ")";
      tr.appendChild(makeEl("td", String(inv.id)));
      tr.appendChild(makeEl("td", inv.title + locText));
      tr.appendChild(makeEl("td", inv.description));
      tr.appendChild(makeEl("td", inv.status));
      tr.appendChild(makeEl("td", inv.analyst_response || "Awaiting response"));
      if (isAdmin) {
        const td = makeEl("td");
        const inp = makeEl("input");
        inp.type = "text";
        inp.value = inv.analyst_response || "";
        const sel = makeEl("select");
        ["Pending", "Resolved"].forEach((st) => {
          const opt = makeEl("option", st);
          opt.value = st;
          if (inv.status === st) opt.selected = true;
          sel.appendChild(opt);
        });
        td.appendChild(inp);
        td.appendChild(sel);
        td.appendChild(makeBtn("Update", "btn-primary", () => runTask(async () => {
          await apiFetch("/api/investigations/" + inv.id, "PUT", { status: sel.value, analyst_response: inp.value });
          showBanner("Concern #" + inv.id + " updated.", "success");
          loadInvestigations();
          refreshOpsStrip();
        })));
        tr.appendChild(td);
      }
      tbody.appendChild(tr);
    });
  });
}

// This function loads the prediction audit history and its available management actions.
function loadPredictionHistory() {
  if (!currentUser || currentUser.role !== "safety_analyst") return;
  runTask(async () => {
    const data = await apiFetch("/api/predictions", "GET");
    const tbody = byId("history-tbody");
    tbody.textContent = "";

    data.predictions.forEach((p) => {
      const tr = makeEl("tr");
      tr.appendChild(makeEl("td", String(p.id)));
      tr.appendChild(makeEl("td", p.user_name));
      tr.appendChild(makeEl("td", p.state + " (" + Number(p.latitude).toFixed(2) + ", " + Number(p.longitude).toFixed(2) + ")"));
      tr.appendChild(makeEl("td", p.weather_condition + " · " + String(p.accident_datetime).slice(0, 16)));
      tr.appendChild(makeEl("td", "Level " + p.predicted_severity));
      const tdNote = makeEl("td");
      const note = makeEl("input");
      note.type = "text";
      note.value = p.analyst_notes || "";
      tdNote.appendChild(note);
      tr.appendChild(tdNote);

      const tdAct = makeEl("td");
      tdAct.appendChild(makeBtn("Save", "btn-primary", () => runTask(async () => {
        await apiFetch("/api/predictions/" + p.id, "PUT", { analyst_notes: note.value });
        showBanner("Saved note for #" + p.id, "success");
      })));
      tdAct.appendChild(makeBtn("Delete", "btn-danger", () => runTask(async () => {
        await apiFetch("/api/predictions/" + p.id, "DELETE");
        showBanner("Deleted #" + p.id, "info");
        loadPredictionHistory();
        refreshOpsStrip();
      })));
      tr.appendChild(tdAct);
      tbody.appendChild(tr);
    });
  });
}

// --- 6. Model Intelligence Graphs & Confusion Matrix ---
// This function loads model metrics and builds the model intelligence visualizations.
function loadModelIntelligence() {
  return runTask(async () => {
    const info = await apiFetch("/api/model-info", "GET");
    renderTiles("model-stats-grid", [
      ["Dataset", info.dataset_rows.toLocaleString()],
      ["Model", info.selected_model],
      ["Test Accuracy", (info.test_metrics.accuracy * 100).toFixed(2) + "%"],
      ["Macro-F1", info.test_metrics.macro_f1.toFixed(4)],
      ["Balanced Acc", (info.test_metrics.balanced_accuracy * 100).toFixed(2) + "%"],
    ]);

    const s = info.split_counts;
    const tPct = (s.train_le_2020 / info.dataset_rows) * 100;
    const vPct = (s.val_2021 / info.dataset_rows) * 100;
    byId("split-center").textContent = Math.round(info.dataset_rows / 1000) + "k";
    byId("split-donut").style.background = "conic-gradient(#38bdf8 0% " + tPct.toFixed(1) + "%, #22c55e " + tPct.toFixed(1) + "% " + (tPct + vPct).toFixed(1) + "%, #a855f7 " + (tPct + vPct).toFixed(1) + "% 100%)";

    const leg = byId("split-legend");
    leg.textContent = "";
    [["Train <= 2020", tPct, "#38bdf8"], ["Validation 2021", vPct, "#22c55e"], ["Test >= 2022", 100 - tPct - vPct, "#a855f7"]].forEach((r) => {
      const row = makeEl("div");
      const dot = makeEl("span", "", ["dot-swatch"]);
      dot.style.background = r[2];
      row.appendChild(dot);
      row.appendChild(makeEl("span", r[0] + ": " + r[1].toFixed(1) + "%"));
      leg.appendChild(row);
    });

    const svg = byId("algo-area-svg");
    const lblBox = byId("algo-area-labels");
    svg.textContent = "";
    lblBox.textContent = "";
    const ns = "http://www.w3.org/2000/svg";
    let maxF1 = 0.01;
    info.algorithm_comparison.forEach((a) => { if (a.macro_f1 > maxF1) maxF1 = a.macro_f1; });
    const pts = info.algorithm_comparison.map((a, idx) => (Math.round((idx / Math.max(1, info.algorithm_comparison.length - 1)) * 260) + 10) + "," + Math.round(80 - (a.macro_f1 / maxF1) * 65));
    const poly = document.createElementNS(ns, "polygon");
    poly.setAttribute("points", "10,85 " + pts.join(" ") + " 270,85");
    poly.setAttribute("fill", "rgba(56, 189, 248, 0.22)");
    const line = document.createElementNS(ns, "polyline");
    line.setAttribute("points", pts.join(" "));
    line.setAttribute("fill", "none");
    line.setAttribute("stroke", "#38bdf8");
    line.setAttribute("stroke-width", "2.5");
    svg.appendChild(poly);
    svg.appendChild(line);
    info.algorithm_comparison.forEach((a) => lblBox.appendChild(makeEl("span", a.algorithm.split(" ")[0] + " (" + a.macro_f1.toFixed(2) + ")")));

    const bBox = byId("recall-bubbles");
    bBox.textContent = "";
    const rec = info.test_metrics.per_class_recall;
    [["Severity 1", rec.severity_1, "#16a34a"], ["Severity 2", rec.severity_2, "#3b82f6"], ["Severity 3", rec.severity_3, "#ea580c"], ["Severity 4", rec.severity_4, "#a855f7"]].forEach((b) => {
      const item = makeEl("div", null, ["bubble-item"]);
      const sz = Math.round(56 + b[1] * 40);
      const c = makeEl("div", (b[1] * 100).toFixed(1) + "%", ["bubble"]);
      c.style.width = sz + "px";
      c.style.height = sz + "px";
      c.style.background = b[2];
      item.appendChild(c);
      item.appendChild(makeEl("span", b[0], ["bubble-label"]));
      bBox.appendChild(item);
    });

    const fBox = byId("feature-bar-chart");
    fBox.textContent = "";
    const topF = info.top_features.slice(0, 5);
    let maxI = 0.001;
    topF.forEach((f) => { if (f.importance > maxI) maxI = f.importance; });
    topF.forEach((f) => {
      const row = makeEl("div", null, ["bar-row"]);
      row.appendChild(makeEl("span", f.feature));
      const trk = makeEl("div", null, ["bar-track"]);
      const fl = makeEl("div", null, ["bar-fill"]);
      fl.style.width = Math.max(5, Math.round((f.importance / maxI) * 100)) + "%";
      trk.appendChild(fl);
      row.appendChild(trk);
      row.appendChild(makeEl("span", f.importance.toFixed(4), ["bar-val"]));
      fBox.appendChild(row);
    });

    const cmBody = byId("cm-tbody");
    cmBody.textContent = "";
    info.test_metrics.confusion_matrix.forEach((vals, r) => {
      const tr = makeEl("tr");
      tr.appendChild(makeEl("th", "Actual " + (r + 1)));
      vals.forEach((cnt, c) => {
        let cellCls = null;
        if (r === c) cellCls = ["cm-diag"];
        tr.appendChild(makeEl("td", cnt.toLocaleString(), cellCls));
      });
      cmBody.appendChild(tr);
    });

    const cmpBody = byId("model-comparison-tbody");
    cmpBody.textContent = "";
    info.algorithm_comparison.forEach((r) => {
      const tr = makeEl("tr");
      tr.appendChild(makeEl("td", r.algorithm));
      tr.appendChild(makeEl("td", (r.accuracy * 100).toFixed(2) + "%"));
      tr.appendChild(makeEl("td", r.macro_f1.toFixed(4)));
      tr.appendChild(makeEl("td", (r.balanced_accuracy * 100).toFixed(2) + "%"));
      cmpBody.appendChild(tr);
    });
  });
}

// --- App Startup ---
// This function wires up page events, restores authentication, and initializes app sections.
async function initApp() {
  [byId("pred-state"), byId("hotspot-state")].forEach((sel) => {
    US_STATES.forEach((code) => {
      const opt = makeEl("option", code);
      opt.value = code;
      sel.appendChild(opt);
    });
  });
  if (!byId("pred-datetime").value) byId("pred-datetime").value = new Date().toISOString().slice(0, 16);

  byId("login-form").addEventListener("submit", (e) => {
    e.preventDefault();
    submitAuth("/api/auth/login", { email: byId("login-email").value.trim(), password: byId("login-password").value }, "Signed in");
  });
  byId("register-form").addEventListener("submit", (e) => {
    e.preventDefault();
    submitAuth("/api/auth/register", { name: byId("reg-name").value.trim(), email: byId("reg-email").value.trim(), password: byId("reg-password").value }, "Account created");
  });
  byId("logout-btn").addEventListener("click", () => {
    if (authToken) fetch("/api/auth/logout", { method: "POST", headers: { Authorization: "Bearer " + authToken } }).catch(() => { });
    authToken = "";
    currentUser = null;
    localStorage.removeItem("accirisk_token");
    updateRoleUI();
    showBanner("Logged out.", "info");
  });

  byId("pred-city-preset").addEventListener("change", (e) => {
    if (!e.target.value) return;
    const p = e.target.value.split("|");
    byId("pred-state").value = p[0];
    byId("pred-lat").value = p[1];
    byId("pred-lng").value = p[2];
  });
  byId("pred-time-preset").addEventListener("change", (e) => {
    if (e.target.value) byId("pred-datetime").value = byId("pred-datetime").value.slice(0, 10) + "T" + e.target.value;
  });
  byId("fill-sample-scan-btn").addEventListener("click", () => {
    byId("pred-city-preset").value = "CA|34.0537|-118.2428";
    byId("pred-time-preset").value = "18:00";
    byId("pred-datetime").value = "2026-12-03T18:00";
    byId("pred-state").value = "CA";
    byId("pred-lat").value = "34.0537";
    byId("pred-lng").value = "-118.2428";
    byId("pred-temp").value = "62";
    byId("pred-humidity").value = "78";
    byId("pred-visibility").value = "2.5";
    byId("pred-weather").value = "Fog";
  });

  byId("predict-form").addEventListener("submit", handlePredict);
  byId("route-preset").addEventListener("change", (e) => {
    if (!e.target.value) return;
    const p = e.target.value.split("|");
    byId("route-start").value = p[0];
    byId("route-end").value = p[1];
  });
  byId("fill-sample-route-btn").addEventListener("click", () => {
    byId("route-preset").value = "Miami, FL|West Palm Beach, FL";
    byId("route-start").value = "Miami, FL";
    byId("route-end").value = "West Palm Beach, FL";
  });
  byId("route-form").addEventListener("submit", handleRouteCompare);
  byId("load-hotspots-btn").addEventListener("click", handleLoadHotspots);
  byId("investigation-form").addEventListener("submit", (e) => {
    e.preventDefault();
    runTask(async () => {
      await apiFetch("/api/investigations", "POST", { title: byId("inv-title").value.trim(), location: byId("inv-location").value.trim(), description: byId("inv-description").value.trim() });
      e.target.reset();
      showBanner("Concern logged.", "success");
      loadInvestigations();
      refreshOpsStrip();
    });
  });
  byId("refresh-history-btn").addEventListener("click", loadPredictionHistory);

  await loadModelIntelligence();
  if (authToken) {
    await apiFetch("/api/auth/me", "GET").then((r) => { currentUser = r.user; }).catch(() => {
      authToken = "";
      localStorage.removeItem("accirisk_token");
    });
  }
  updateRoleUI();
}

// This starts the application after the HTML document has finished loading.
document.addEventListener("DOMContentLoaded", initApp);