// AcciRisk — Simple Vanilla JavaScript (script.js)

// stores the login token (kept in browser storage), the logged-in user and the map layers
let authToken = localStorage.getItem("accirisk_token") || "";
let currentUser = null;
let routeMap = null;
let routeLayer = null;
let hotspotLayer = null;

// list of US state codes used to fill the state dropdowns
const US_STATES = [
  "CA", "TX", "FL", "NY", "PA", "OH", "IL", "NC", "GA", "WA", "AZ", "CO", "MI", "NJ", "VA", "TN", "MA",
  "OR", "SC", "MN", "AL", "AR", "CT", "DC", "DE", "IA", "ID", "IN", "KS", "KY", "LA", "MD", "ME", "MO",
  "MS", "MT", "ND", "NE", "NH", "NM", "NV", "OK", "RI", "SD", "UT", "VT", "WI", "WV", "WY",
];

// shortcut to get an HTML element by its id
function byId(id) {
  return document.getElementById(id);
}

// shortcut to create an element with text and CSS classes
function makeEl(tag, text, classes) {
  const el = document.createElement(tag);
  if (text !== undefined && text !== null) el.textContent = text;
  if (classes) classes.forEach((c) => el.classList.add(c));
  return el;
}

// shortcut to create a small button with a click action
function makeBtn(label, cls, onClick) {
  const btn = makeEl("button", label, ["btn", cls, "btn-sm"]);
  btn.type = "button";
  btn.addEventListener("click", onClick);
  return btn;
}

// shows a message (info / success / error) in the top banner
function showBanner(msg, type) {
  const b = byId("status-banner");
  b.textContent = msg;
  b.classList.remove("hidden", "status-info", "status-error", "status-success");
  b.classList.add("status-" + (type || "info"));
}

// runs any async job and shows the error in the banner if it fails
async function runTask(fn) {
  try {
    await fn();
  } catch (err) {
    showBanner(err.message, "error");
  }
}

// calls the backend API and attaches the login token to every request
async function apiFetch(url, method, bodyObj) {
  // build the request headers (JSON + login token)
  const headers = { "Content-Type": "application/json" };
  if (authToken) headers.Authorization = "Bearer " + authToken;
  // build the request options, add the body only when data is being sent
  const opt = { method: method || "GET", headers: headers };
  if (bodyObj) opt.body = JSON.stringify(bodyObj);

  // send the request and read the JSON reply
  const resp = await fetch(url, opt);
  const data = await resp.json().catch(() => ({}));
  // if the server returns an error, throw it so the banner can show it
  if (!resp.ok) throw new Error(data.detail || data.error || "Request failed");
  return data;
}

// draws the small stat boxes (label + value) inside a container
function renderTiles(boxId, pairs) {
  // clear the container, then add one tile per label/value pair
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
// updates the top KPI strip (records, role, pending concerns, scans)
function refreshOpsStrip() {
  // do nothing if nobody is logged in
  if (!currentUser) return;
  runTask(async () => {
    // get the table counts from the backend
    const st = await apiFetch("/api/status", "GET");
    const c = st.table_counts;
    // pick the role name to display
    let roleText = "Road User";
    if (currentUser.role === "safety_analyst") roleText = "Toll Officer / Admin";
    // show the four KPI tiles
    renderTiles("ops-kpi-strip", [
      ["US Highway Records", c.accidents.toLocaleString()],
      ["Active Role", roleText],
      ["Pending Concerns", String(c.pending_investigations)],
      ["Logged Risk Scans", String(c.predictions)],
    ]);
  });
}

// shows or hides sections depending on who is logged in (guest / road user / officer)
function updateRoleUI() {
  // get the role badge and the list of sections to show or hide
  const badge = byId("role-badge");
  const sections = ["ops-kpi-strip", "scanner-section", "route-section", "investigation-section"];
  badge.classList.remove("badge-guest", "badge-user", "badge-analyst");

  // guest: show login forms, hide everything else and clear the map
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

  // officer: show the audit log and the officer action column
  if (currentUser.role === "safety_analyst") {
    badge.textContent = "Toll Officer / Admin · " + currentUser.name;
    badge.classList.add("badge-analyst");
    byId("history-section").classList.remove("hidden");
    byId("inv-action-col").classList.remove("hidden");
    loadPredictionHistory();
  } else {
    // normal road user: hide the officer-only parts
    badge.textContent = "Road User · " + currentUser.name;
    badge.classList.add("badge-user");
    byId("history-section").classList.add("hidden");
    byId("inv-action-col").classList.add("hidden");
  }

  // logged in: show logout, hide the forms, show the session summary and sections
  byId("logout-btn").classList.remove("hidden");
  byId("auth-forms").classList.add("hidden");
  byId("logged-in-summary").textContent = "Active Session: " + currentUser.name + " (" + currentUser.email + ")";
  byId("logged-in-summary").classList.remove("hidden");
  sections.forEach((id) => byId(id).classList.remove("hidden"));

  // load the map and all data panels for the logged-in user
  initRouteMap();
  refreshOpsStrip();
  loadInvestigations();
  handleLoadHotspots();
}

// sends login / register details, saves the token and opens the app
function submitAuth(url, bodyObj, msg) {
  // hide any old message
  byId("status-banner").classList.add("hidden");
  runTask(async () => {
    // call the API, save the token and the user, then refresh the screen
    const data = await apiFetch(url, "POST", bodyObj);
    authToken = data.token;
    localStorage.setItem("accirisk_token", authToken);
    currentUser = data.user;
    updateRoleUI();
    showBanner(msg + " (" + currentUser.name + ")", "success");
  });
}

// --- 2. Severity Scanner ---
// reads the scanner form, calls the ML model API and shows the severity result
function handlePredict(event) {
  // stop the page from reloading when the form is submitted
  event.preventDefault();
  byId("status-banner").classList.add("hidden");
  runTask(async () => {
    // send the form inputs to the backend model
    const res = await apiFetch("/api/predict", "POST", {
      date_time: byId("pred-datetime").value, state: byId("pred-state").value,
      latitude: Number(byId("pred-lat").value), longitude: Number(byId("pred-lng").value),
      temperature: Number(byId("pred-temp").value), humidity: Number(byId("pred-humidity").value),
      visibility: Number(byId("pred-visibility").value), weather_condition: byId("pred-weather").value,
    });

    // show the predicted level in a colored badge
    const sev = res.predicted_severity;
    const badge = byId("severity-badge");
    badge.textContent = "Severity " + sev;
    badge.classList.remove("sev-1", "sev-2", "sev-3", "sev-4");
    badge.classList.add("sev-" + sev);
    byId("severity-text").textContent = res.severity_label + " (Record #" + res.prediction_id + ")";
    byId("prediction-disclaimer").textContent = res.disclaimer;

    // highlight the matching step on the 1-4 severity meter
    document.querySelectorAll(".meter-step").forEach((s) => {
      s.classList.remove("active-1", "active-2", "active-3", "active-4");
      if (Number(s.dataset.level) === sev) s.classList.add("active-" + sev);
    });

    // show historical crash stats for that state
    const h = res.historical_context;
    const wTxt = h.top_severe_weather.map((w) => w.weather_condition + " (" + w.severe_count + ")").join(", ");
    byId("historical-risk-box").textContent = "Historical " + h.state + ": " + h.total_accidents.toLocaleString() + " crashes, " + h.severe_share_pct + "% severe. Top weather: " + (wTxt || "N/A");
    // reveal the result box, refresh the counts and the officer audit log
    byId("prediction-result").classList.remove("hidden");
    refreshOpsStrip();
    if (currentUser && currentUser.role === "safety_analyst") loadPredictionHistory();
  });
}

// --- 3. Route Comparison & Toll Hotspots ---
// creates the Leaflet map once (US view) with route and hotspot layers
function initRouteMap() {
  // skip if the map library did not load
  if (typeof L === "undefined") return;
  // first time only: create the map, add map tiles and two empty layers
  if (!routeMap) {
    routeMap = L.map("route-map").setView([39.5, -98.35], 4);
    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", { maxZoom: 18, attribution: "&copy; OpenStreetMap" }).addTo(routeMap);
    routeLayer = L.layerGroup().addTo(routeMap);
    hotspotLayer = L.layerGroup().addTo(routeMap);
  }
  // fix the map size in case it was hidden before
  routeMap.invalidateSize();
}

// draws one route as a colored line on the map with a popup label
function drawRouteLine(geom, clr, lbl) {
  return L.polyline(geom.coordinates.map((p) => [p[1], p[0]]), { color: clr, weight: 5, opacity: 0.85 }).bindPopup(lbl).addTo(routeLayer);
}

// asks the backend to compare routes and shows distance + accident counts
function handleRouteCompare(event) {
  event.preventDefault();
  // disable the button and show a loading message
  const box = byId("route-summary-box");
  const btn = byId("route-submit-btn");
  btn.disabled = true;
  btn.textContent = "Comparing...";
  box.textContent = "Calculating road routes and historical exposure...";
  box.classList.remove("hidden");

  runTask(async () => {
    // send the start and end place names to the backend
    const res = await apiFetch("/api/routes/compare", "POST", {
      start_location: byId("route-start").value.trim(),
      end_location: byId("route-end").value.trim(),
    });
    // clear old routes and mark the start and end points
    initRouteMap();
    routeLayer.clearLayers();
    L.circleMarker([res.start.lat, res.start.lng], { radius: 6, color: "#fff" }).bindPopup("Start").addTo(routeLayer);
    L.circleMarker([res.end.lat, res.end.lng], { radius: 6, color: "#fff" }).bindPopup("End").addTo(routeLayer);

    // draw the original route in red and show its details
    const o = res.original_route;
    let bounds = drawRouteLine(o.geometry, "#ef4444", "Original (" + o.distance_km + " km)").getBounds();
    box.textContent = "";
    box.appendChild(makeEl("p", "Original Route (Red): " + o.distance_km + " km, ~" + o.duration_min + " min | " + o.total_accidents_near_route + " accidents (" + o.severe_accidents_near_route + " severe)", ["route-info", "route-orig"]));

    // if a safer alternative exists, draw it in green and show its details
    if (res.alternative_available && res.alternative_route) {
      const a = res.alternative_route;
      bounds = bounds.extend(drawRouteLine(a.geometry, "#22c55e", "Alternative (" + a.distance_km + " km)").getBounds());
      box.appendChild(makeEl("p", "Alternative Route (Green): " + a.distance_km + " km, ~" + a.duration_min + " min | " + a.total_accidents_near_route + " accidents (" + a.severe_accidents_near_route + " severe)", ["route-info", "route-alt"]));
    }
    // zoom the map to fit the routes and show the summary text
    routeMap.fitBounds(bounds, { padding: [24, 24] });
    box.appendChild(makeEl("p", res.summary + " " + res.disclaimer));
  }).finally(() => {
    // put the button back to normal when finished
    btn.disabled = false;
    btn.textContent = "Compare Routes";
  });
}

// returns the CSS color class for the recommended action (CCTV / patrol / routine)
function getPriorityClass(action) {
  if (action.indexOf("CCTV") !== -1) return "prio-cctv";
  if (action.indexOf("Patrol") !== -1) return "prio-patrol";
  return "prio-routine";
}

// loads accident hotspots from the backend and shows them on the map and table
function handleLoadHotspots() {
  // disable the button while loading
  const btn = byId("load-hotspots-btn");
  btn.disabled = true;
  btn.textContent = "Loading...";

  runTask(async () => {
    // get the hotspots for the selected state
    const res = await apiFetch("/api/hotspots?state=" + byId("hotspot-state").value, "GET");
    initRouteMap();
    hotspotLayer.clearLayers();
    // officers get the detailed view, road users get a simple one
    const isAdmin = res.view_mode === "analyst_detailed";
    byId("hotspot-role-note").textContent = res.description + " (" + res.hotspots.length + " in " + res.state + ")";

    // show the peak hours and severe weather note for officers only
    const tollNote = byId("toll-ops-note");
    if (isAdmin && res.toll_insights) {
      tollNote.textContent = "Toll Dispatch — Peak Severe Hours: " + res.toll_insights.peak_hours.join(", ") + " | Severe Weather: " + res.toll_insights.top_weather.join(", ");
      tollNote.classList.remove("hidden");
    } else {
      tollNote.classList.add("hidden");
    }

    // clear the table and build the header row (columns differ by role)
    const thead = byId("hotspot-thead");
    const tbody = byId("hotspot-tbody");
    thead.textContent = "";
    tbody.textContent = "";

    const headTr = makeEl("tr");
    let cols = ["#", "Area / City", "Zone Level", "Count"];
    if (isAdmin) cols = ["#", "Highway Stretch / City", "Total", "Severe (3-4)", "Night", "Signal/Junc", "Toll Priority"];
    cols.forEach((c) => headTr.appendChild(makeEl("th", c)));
    thead.appendChild(headTr);

    // add one table row and one map circle for each hotspot
    const pts = [];
    res.hotspots.forEach((s, i) => {
      pts.push([s.lat, s.lng]);
      const tr = makeEl("tr");
      tr.appendChild(makeEl("td", String(i + 1)));
      // officer view: street, counts, priority label and a red circle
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
        // road user view: area, zone level and an amber circle
        tr.appendChild(makeEl("td", s.city + " Area (" + s.lat.toFixed(2) + ", " + s.lng.toFixed(2) + ")"));
        tr.appendChild(makeEl("td", s.zone_level));
        tr.appendChild(makeEl("td", String(s.total_accidents)));
        L.circleMarker([s.lat, s.lng], { radius: 13, color: "#f59e0b", fillColor: "#f59e0b", fillOpacity: 0.35 }).bindPopup(s.city + " — " + s.total_accidents + " accidents").addTo(hotspotLayer);
      }
      tbody.appendChild(tr);
    });

    // zoom the map to all hotspots and show the table
    if (pts.length > 0) routeMap.fitBounds(L.latLngBounds(pts), { padding: [30, 30] });
    byId("hotspot-summary-box").classList.remove("hidden");
  }).finally(() => {
    // put the button back to normal when finished
    btn.disabled = false;
    btn.textContent = "Load Toll Hotspots";
  });
}

// --- 4. Investigations & 5. Audit History CRUD ---
// loads the concerns table, officers also get response and status controls
function loadInvestigations() {
  if (!currentUser) return;
  runTask(async () => {
    // get all concerns from the backend
    const data = await apiFetch("/api/investigations", "GET");
    const tbody = byId("investigations-tbody");
    tbody.textContent = "";
    const isAdmin = currentUser.role === "safety_analyst";

    // build one table row per concern
    data.investigations.forEach((inv) => {
      const tr = makeEl("tr");
      let locText = "";
      if (inv.location) locText = " (" + inv.location + ")";
      tr.appendChild(makeEl("td", String(inv.id)));
      tr.appendChild(makeEl("td", inv.title + locText));
      tr.appendChild(makeEl("td", inv.description));
      tr.appendChild(makeEl("td", inv.status));
      tr.appendChild(makeEl("td", inv.analyst_response || "Awaiting response"));
      // officers get a text box, a status dropdown and an Update button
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
        // Update button saves the response and status to the database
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

// officer only: loads saved predictions with a notes box, Save and Delete buttons
function loadPredictionHistory() {
  if (!currentUser || currentUser.role !== "safety_analyst") return;
  runTask(async () => {
    // get the saved predictions from the backend
    const data = await apiFetch("/api/predictions", "GET");
    const tbody = byId("history-tbody");
    tbody.textContent = "";

    // build one row per prediction with a notes box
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
      // Save button stores the officer dispatch note
      tdAct.appendChild(makeBtn("Save", "btn-primary", () => runTask(async () => {
        await apiFetch("/api/predictions/" + p.id, "PUT", { analyst_notes: note.value });
        showBanner("Saved note for #" + p.id, "success");
      })));
      // Delete button removes the prediction record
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
// loads the model results from the backend and draws all the charts in section 6
function loadModelIntelligence() {
  return runTask(async () => {
    // get the saved model results
    const info = await apiFetch("/api/model-info", "GET");
    // top tiles: dataset size, model name, accuracy, macro-F1, balanced accuracy
    renderTiles("model-stats-grid", [
      ["Dataset", info.dataset_rows.toLocaleString()],
      ["Model", info.selected_model],
      ["Test Accuracy", (info.test_metrics.accuracy * 100).toFixed(2) + "%"],
      ["Macro-F1", info.test_metrics.macro_f1.toFixed(4)],
      ["Balanced Acc", (info.test_metrics.balanced_accuracy * 100).toFixed(2) + "%"],
    ]);

    // donut chart: train / validation / test split percentages
    const s = info.split_counts;
    const tPct = (s.train_le_2020 / info.dataset_rows) * 100;
    const vPct = (s.val_2021 / info.dataset_rows) * 100;
    byId("split-center").textContent = Math.round(info.dataset_rows / 1000) + "k";
    byId("split-donut").style.background = "conic-gradient(#38bdf8 0% " + tPct.toFixed(1) + "%, #22c55e " + tPct.toFixed(1) + "% " + (tPct + vPct).toFixed(1) + "%, #a855f7 " + (tPct + vPct).toFixed(1) + "% 100%)";

    // donut legend with colored dots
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

    // area chart: macro-F1 of each algorithm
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

    // bubbles: recall for each severity level (bigger = better)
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

    // bar chart: top 5 most important features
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

    // confusion matrix table (the diagonal is correct predictions)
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

    // table comparing all the algorithms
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
// runs once on page load: fills dropdowns, connects buttons, restores login
async function initApp() {
  // fill both state dropdowns and set the default date-time to now
  [byId("pred-state"), byId("hotspot-state")].forEach((sel) => {
    US_STATES.forEach((code) => {
      const opt = makeEl("option", code);
      opt.value = code;
      sel.appendChild(opt);
    });
  });
  if (!byId("pred-datetime").value) byId("pred-datetime").value = new Date().toISOString().slice(0, 16);

  // login, register and logout buttons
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

  // scanner quick-select: city and shift presets fill the form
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
  // "Fill Sample" button puts demo values (LA, foggy evening) in the form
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

  // connect the scanner submit and the route preset dropdown
  byId("predict-form").addEventListener("submit", handlePredict);
  byId("route-preset").addEventListener("change", (e) => {
    if (!e.target.value) return;
    const p = e.target.value.split("|");
    byId("route-start").value = p[0];
    byId("route-end").value = p[1];
  });
  // "Fill Sample Corridor" button puts Miami to West Palm Beach in the form
  byId("fill-sample-route-btn").addEventListener("click", () => {
    byId("route-preset").value = "Miami, FL|West Palm Beach, FL";
    byId("route-start").value = "Miami, FL";
    byId("route-end").value = "West Palm Beach, FL";
  });
  // connect route comparison and hotspot loading
  byId("route-form").addEventListener("submit", handleRouteCompare);
  byId("load-hotspots-btn").addEventListener("click", handleLoadHotspots);
  // submitting the concern form saves it to the database and refreshes the table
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
  // refresh button reloads the officer audit log
  byId("refresh-history-btn").addEventListener("click", loadPredictionHistory);

  // load the model charts, then check if the saved token is still valid
  await loadModelIntelligence();
  if (authToken) {
    await apiFetch("/api/auth/me", "GET").then((r) => { currentUser = r.user; }).catch(() => {
      authToken = "";
      localStorage.removeItem("accirisk_token");
    });
  }
  // show the right screen for guest / road user / officer
  updateRoleUI();
}

// start the app after the page has finished loading
document.addEventListener("DOMContentLoaded", initApp);