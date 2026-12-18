"use strict";

const $ = (id) => document.getElementById(id);
const dates = ["before-start", "before-end", "after-start", "after-end"].map($);
const stages = ["Check setup", "Discover local imagery", "Acquire imagery", "Align rasters",
  "Run AI inference", "Load roads and facilities", "Calculate severity", "Publish layers"];
const empty = {type: "FeatureCollection", features: []};
const groups = {
  severity: ["Severity", ["severity-fill", "severity-edge"]],
  damage: ["Building damage", ["damage-fill", "damage-edge"]],
  debris: ["Debris", ["debris-fill", "debris-edge"]],
  road: ["Roads", ["roads", "roads-caution"]],
  facility: ["Essential facilities", ["facilities-fill", "facilities-edge", "facility-points", "facility-labels"]]
};
const interactive = ["debris-fill", "damage-fill", "facility-labels", "facility-points", "facilities-fill", "roads", "roads-caution", "severity-fill"];
let map, presets, preset, bounds, coverage, result, picking = false, corner, busy = false;
let reopeningLatest = false;
let apiBase = "";
const visible = new Set(["damage"]);

async function request(url, payload) {
  const response = await fetch(url, payload === undefined ? {cache: "no-store"} : {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Request failed.");
  return data;
}

function ring([w, s, e, n]) {
  return {type: "Feature", properties: {}, geometry: {
    type: "Polygon", coordinates: [[[w,s],[e,s],[e,n],[w,n],[w,s]]]
  }};
}

function fit(box) {
  if (map?.loaded() || map?.getSource("area")) {
    map.fitBounds([[box[0],box[1]],[box[2],box[3]]], {padding: 46, maxZoom: 17, duration: 450});
  }
}

function drawBounds() {
  map?.getSource("area")?.setData(ring(bounds));
  map?.getSource("coverage")?.setData(coverage ? ring(coverage) : empty);
  $("coordinates").textContent = bounds.map((n) => n.toFixed(8)).join(", ") + " (W, S, E, N)";
}

function selectPreset() {
  reopeningLatest = false;
  preset = presets.find((item) => item.key === $("event").value);
  $("live-type").value = preset.type;
  $("occurred").value = "";
  bounds = [...preset.bounds];
  [...preset.before, ...preset.after].forEach((date, index) => { dates[index].value = date; });
  $("location").textContent = preset.label;
  clearResult();
  setPicking(false);
  $("status").hidden = true;
  $("imagery").hidden = !preset.images.length;
  $("images").replaceChildren(...preset.images.map(({sensor, phase, date, file}) => {
    const item = document.createElement("li");
    const link = document.createElement("a");
    link.href = "/saved/" + preset.key + "/" + encodeURIComponent(file);
    link.download = file;
    link.textContent = sensor + " " + phase + " · " + date;
    item.append(link);
    return item;
  }));
  drawBounds();
  fit(bounds);
}

function setupMap() {
  if (!window.maplibregl) {
    mapMessage("MapLibre could not load. Check internet access for the map library.");
    return;
  }
  map = new maplibregl.Map({
    container: "map", center: [(bounds[0]+bounds[2])/2,(bounds[1]+bounds[3])/2], zoom: 12,
    maxZoom: 19, pitchWithRotate: false, dragRotate: false,
    style: {version: 8, glyphs: "https://fonts.openmaptiles.org/{fontstack}/{range}.pbf", sources: {
      imagery: {type: "raster", tiles: ["https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"],
        tileSize: 256, maxzoom: 19, attribution: "Imagery: Esri, Maxar, Earthstar Geographics, GIS User Community"}
      ,
      osm: {type: "raster", tiles: ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"],
        tileSize: 256, maxzoom: 19, attribution: '<a href="https://www.openstreetmap.org/copyright">© OpenStreetMap contributors</a>'},
      places: {type: "raster",
        tiles: ["https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}"],
        tileSize: 256, maxzoom: 16, attribution: "Place names: Esri, DeLorme, AND"
      }
    }, layers: [
      {id: "imagery", type: "raster", source: "imagery", paint: {"raster-brightness-max": 0.86}},
      {id: "osm", type: "raster", source: "osm", layout: {visibility: "none"}}
    ]}
  });
  map.addControl(new maplibregl.NavigationControl({showCompass:false}), "top-right");
  map.addControl(new maplibregl.ScaleControl({unit:"metric"}));
  map.on("error", (event) => { if (event.sourceId === "imagery") mapMessage("Satellite tiles unavailable. Assessment layers can still load."); });
  map.on("load", () => {
    for (const id of ["area","coverage","features"]) map.addSource(id, {type:"geojson", data:empty});
    const kind = (value) => ["==", ["get","kind"], value];
    const polygon = ["==", ["geometry-type"], "Polygon"];
    const point = ["==", ["geometry-type"], "Point"];
    const layer = (id,type,source,paint,filter) => map.addLayer({id,type,source,paint,...(filter ? {filter} : {})});
    const severity = ["match", ["get","severity_zone"], "CRITICAL","#ff346b","HIGH","#ff6c67",
      "MEDIUM","#ffc063","LOW","#35d9bd","#62a4ba"];
    const damage = damageColor();
    layer("severity-fill","fill","features",{"fill-color":severity,"fill-opacity":["match",["get","severity_zone"],"MINIMAL",0.035,"LOW",0.09,0.22]},kind("severity"));
    layer("severity-edge","line","features",{"line-color":severity,"line-opacity":0.32,"line-width":1},kind("severity"));
    layer("damage-fill","fill","features",{"fill-color":damage,"fill-opacity":0.84},kind("damage"));
    layer("damage-edge","line","features",{"line-color":damage,"line-width":0.7},kind("damage"));
    layer("debris-fill","fill","features",{"fill-color":"#ff9a37","fill-opacity":0.10},kind("debris"));
    layer("debris-edge","line","features",{"line-color":"#ffd682","line-width":1.3},kind("debris"));
    const caution = ["all", kind("road"), ["==", ["get","damage_proximity"], true],
      ["!=", ["get","is_blocked"], true]];
    layer("roads-caution","line","features",{"line-color":"#ff547b","line-width":2.5,"line-dasharray":[2,2]},caution);
    layer("roads","line","features",{"line-color":["case",["==",["get","is_blocked"],true],"#ff547b","#91bad6"],
      "line-width":["case",["==",["get","is_blocked"],true],3,1.3]},["all",kind("road"),["!",caution]]);
    layer("facilities-fill","fill","features",{"fill-color":"#a6a6ff","fill-opacity":0.36},["all",kind("facility"),polygon]);
    layer("facilities-edge","line","features",{"line-color":"#b9baff","line-width":2},["all",kind("facility"),polygon]);
    const icon = document.createElement("canvas");
    icon.width = 32;
    icon.height = 40;
    const ink = icon.getContext("2d");
    ink.fillStyle = "#a6a6ff";
    ink.strokeStyle = "#171a37";
    ink.lineWidth = 2;
    const pin = new Path2D("M16 2 C8 2 3 8 3 15 C3 24 16 38 16 38 C16 38 29 24 29 15 C29 8 24 2 16 2 Z");
    ink.fill(pin);
    ink.stroke(pin);
    ink.beginPath();
    ink.arc(16, 15, 5, 0, Math.PI * 2);
    ink.fillStyle = "#171a37";
    ink.fill();
    map.addImage("facility-pin", ink.getImageData(0, 0, 32, 40), {pixelRatio: 2});
    map.addLayer({id:"facility-points",type:"symbol",source:"features",
      filter:["all",kind("facility"),point],
      layout:{"icon-image":"facility-pin","icon-anchor":"bottom","icon-allow-overlap":true}});
    map.addLayer({
      id: "facility-labels",
      type: "symbol",
      source: "features",
      filter: kind("facility"),
      layout: {
        "text-field": ["case",
          ["==", ["coalesce", ["get", "name"], ""], ""],
          ["coalesce", ["get", "facility_type"], "Essential facility"],
          ["concat", ["coalesce", ["get", "facility_type"], "Essential facility"], "\n", ["get", "name"]]
        ],
        "text-font": ["Open Sans Regular"],
        "text-size": 12,
        "text-max-width": 18,
        "text-offset": [0, 0.4],
        "text-anchor": "top"
      },
      paint: {"text-color": "#f3f0ff", "text-halo-color": "#16132c", "text-halo-width": 2}
    });
    layer("selected-region","line","area",{"line-color":"#80dcff","line-width":2,"line-dasharray":[3,2]});
    layer("assessed-coverage","line","coverage",{"line-color":"#bd9aff","line-width":2.5});
    map.addLayer({id: "place-labels", type: "raster", source: "places"});
    $("basemap").disabled = false;
    $("basemap").addEventListener("change", displayLayers);
    $("place-labels").addEventListener("change", displayLayers);
    drawBounds();
    fit(bounds);
    map.getSource("features").setData(result ?? empty);
    displayLayers();
    map.on("click", mapClick);
  });
}

function mapMessage(message) {
  $("map-message").hidden = !message;
  $("map-message").textContent = message || "";
}

function setPicking(value) {
  picking = value;
  corner = undefined;
  $("pick").textContent = picking ? "Cancel selection" : "Select region";
  if (map) map.getCanvas().style.cursor = picking ? "crosshair" : "";
  mapMessage(picking ? "Click the first corner of the region." : "");
}

function mapClick(event) {
  if (picking) {
    if (!corner) {
      corner = event.lngLat;
      mapMessage("Click the opposite corner of the region.");
      return;
    }
    const {lng,lat} = event.lngLat;
    const next = [Math.min(corner.lng,lng),Math.min(corner.lat,lat),Math.max(corner.lng,lng),Math.max(corner.lat,lat)];
    if (next[2]-next[0] <= 0 || next[3]-next[1] <= 0 || next[2]-next[0] > 0.15 || next[3]-next[1] > 0.15) {
      mapMessage("Choose a rectangle with two distinct corners and sides no larger than 0.15 degrees.");
      corner = undefined;
      return;
    }
    bounds = next;
    setPicking(false);
    clearResult();
    drawBounds();
    fit(bounds);
    if (reopeningLatest) {
      reopeningLatest = false;
      openLatestImagery();
    }
    return;
  }
  const layers = interactive.filter((id) => map.getLayoutProperty(id,"visibility") !== "none");
  if (!layers.length) return;
  const hits = map.queryRenderedFeatures(event.point, {layers});
  const priority = ["facility","severity","damage","road","debris"];
  const props = priority.map((kind) => hits.find((f) => f.properties.kind === kind)).find(Boolean)?.properties;
  if (!props) return;
  showFeatureReport(true);
  const details = $("inspection");
  const title = document.createElement("strong");
  const text = {
    severity: [props.severity_zone + " severity", "Score " + props.severity_score,
      "Damaged structures: " + (props.damaged_building_count ?? "Unavailable"), "Road access: " + props.isolation_status,
      "Building damage sets the score. Restricted road access and damage overlapping essential facilities can raise it."],
    damage: [result?.experimental ? "Unvalidated building preview" : "Building damage",
      isUnclassified(props) ? (!result?.event_time_utc && result?.assumed_damaged_count ? "Unclassified (assumed damaged)" : "Unclassified") : props.damage_class],
    debris: ["Estimated debris", "Buffer radius: " + Math.round(props.scatter_radius_m) + " m"],
    road: ["Road", props.is_blocked ? "Modeled restriction" : props.damage_proximity ? "Caution near damaged buildings" : "No modeled restriction"],
    facility: [props.name || props.facility_type, props.facility_type, props.damage_overlap ? "Overlaps modeled damage" : "Mapped facility"]
  }[props.kind];
  title.textContent = text[0];
  details.replaceChildren(title, ...text.slice(1).map((value) => {
    const row = document.createElement("div"); row.textContent = value; return row;
  }));
}

function isUnclassified(properties) {
  return properties.model_damage_class === "unclassified" || properties.damage_class === "unclassified";
}

function damageColor() {
  const unknown = ["any", ["==", ["get","model_damage_class"], "unclassified"],
    ["==", ["get","damage_class"], "unclassified"]];
  return ["case", unknown, $("unclassified-as-damaged").checked ? "#ee414e" : "#9ca3af",
    ["match", ["get","damage_class"], ["intact","no-damage"],"#16a6df",
      ["damaged","minor-damage","major-damage","destroyed"],"#ee414e","#b4beca"]];
}

function displayLayers() {
  const streetMap = $("basemap").value === "osm";
  const facilitiesShown = Boolean(result) && visible.has("facility");
  const placeNames = $("place-labels");
  if (map?.getLayer("place-labels")) {
    placeNames.disabled = streetMap || facilitiesShown;
    map.setLayoutProperty("imagery", "visibility", streetMap ? "none" : "visible");
    map.setLayoutProperty("osm", "visibility", streetMap ? "visible" : "none");
    map.setLayoutProperty("place-labels", "visibility",
      !placeNames.disabled && placeNames.checked ? "visible" : "none");
  }
  const live = Boolean(result?.event_time_utc);
  $("unclassified-as-damaged").closest("details").hidden = live;
  if (live) $("unclassified-as-damaged").checked = false;
  const gray = !$("unclassified-as-damaged").checked;
  $("classification-note").hidden = !result;
  $("classification-note").textContent = result?.assumed_damaged_count != null
    ? "Color only. Calculations always count unclassified buildings as damaged."
    : "Color only. Saved calculations stay unchanged.";
  $("damage-label").textContent = gray ? "Predicted damaged" : "Damaged or unclassified";
  if (result?.event_time_utc) {
    $("classification-note").textContent = "Grey buildings are unclassified. Live assessments exclude them from damage and road risk calculations.";
  }
  $("unclassified-key").hidden = !gray || !result || !visible.has("damage");
  for (const [id, property] of [["damage-fill", "fill-color"], ["damage-edge", "line-color"]]) {
    if (map?.getLayer(id)) map.setPaintProperty(id, property, damageColor());
  }
  for (const item of document.querySelectorAll("[data-legend-layer]")) {
    item.hidden = !result || !visible.has(item.dataset.legendLayer);
  }
  $("coverage-key").hidden = !coverage;
  $("layers").replaceChildren(...Object.entries(groups).map(([key,[label,ids]]) => {
    const active = visible.has(key);
    for (const id of ids) {
      if (map?.getLayer(id)) {
        const show = active && (id !== "facility-labels" || !streetMap);
        map.setLayoutProperty(id, "visibility", show ? "visible" : "none");
      }
    }
    const button = document.createElement("button");
    button.textContent = label;
    button.setAttribute("aria-pressed", String(active));
    button.onclick = () => { if (active) visible.delete(key); else visible.add(key); displayLayers(); };
    return button;
  }));
}

function showFeatureReport(open) {
  $("assessment-controls").hidden = open;
  $("feature-report").hidden = !open;
  if (open) $("feature-report").scrollIntoView({block: "nearest"});
}

let retryTimer;
function clearResult() {
  $("optical-retry").hidden = true;
  clearTimeout(retryTimer);
  $("live-evidence").hidden = true;
  result = undefined;
  configureOptical(preset?.reference_previews ?? {});
  showFeatureReport(false);
  $("map-summary").hidden = true;
  $("preview-warning").hidden = true;
  result = undefined;
  coverage = undefined;
  $("results").hidden = true;
  displayLayers();
  map?.getSource("features")?.setData(empty);
  map?.getSource("coverage")?.setData(empty);
}

let standardUnknownColor = true;
function captureTime(value) {
  const time = new Date(value);
  if (!value || !Number.isFinite(time.getTime())) return "Time unavailable";
  return time.toLocaleString("en-GB", {day:"2-digit", month:"short", year:"numeric",
    hour:"2-digit", minute:"2-digit", second:"2-digit", hour12:false});
}

function showLiveEvidence(data) {
  const panel = $("live-evidence");
  panel.hidden = !data.event_time_utc;
  if (panel.hidden) return;
  panel.replaceChildren();
  function line(tag, text) {
    const row = document.createElement(tag);
    row.textContent = text;
    panel.append(row);
  }
  line("h2", "Images used in this run");
  line("small", "Device time (" + Intl.DateTimeFormat().resolvedOptions().timeZone + ")");
  const images = data.imagery ?? {};
  for (const [role, label] of [["s2_pre","Before"], ["event","Event"], ["s2_post","After"]]) {
    if (role === "event") {
      line("p", "Event entered: " + captureTime(data.event_time_utc));
      continue;
    }
    const scene = images[role];
    if (!scene) continue;
    const provider = scene.source === "cdse" ? "Copernicus CDSE" : scene.source;
    line("strong", label + " / Sentinel-2");
    line("div", captureTime(scene.acquisition_datetime_utc));
    line("small", [provider, scene.acquisition_datetime_utc].filter(Boolean).join(" / "));
  }
  line("p", data.sensor_mode === "optical_pair" ? "Optical-only preview. No real radar pair was used." :
    "Sensor mode: " + (data.sensor_mode ?? "Unavailable"));
  line("small", "The satellite basemap is separate from these dated inputs.");
  const buildings = data.features.filter(f => f.properties.kind === "damage" && f.properties.footprint);
  if (!buildings.length) return;
  const labels = buildings.map(({properties:p}) => p.model_damage_class ?? p.damage_class);
  const intact = labels.filter(c => ["intact","no-damage"].includes(c)).length;
  const damaged = labels.filter(c => ["damaged","minor-damage","major-damage","destroyed"].includes(c)).length;
  const unknown = labels.length - intact - damaged;
  line("h2", "Original labels / " + labels.length + " buildings");
  line("div", damaged + " damaged    /    " + intact + " intact    /    " + unknown + " unclassified");
  line("small", "Unclassified means no label was assigned. It does not confirm damage or safety.");
}

function showResult(data, assetBase) {
  result = data;
  $("unclassified-as-damaged").checked = data.event_time_utc ? false : standardUnknownColor;
  $("imagery").hidden = Boolean(data.event_time_utc) || !preset.images.length;
  showLiveEvidence(data);
  $("preview-warning").hidden = !data.experimental;
  coverage = data.bbox;
  map?.getSource("features")?.setData(data);
  drawBounds();
  displayLayers();
  $("results").hidden = false;
  $("fit").disabled = !coverage;
  $("map-summary").hidden = !data.summary?.total_grid_cells_assessed;
  map?.resize();
  const summary = data.summary ?? {};
  const entries = [["Peak severity",summary.peak_severity], ["Buildings damaged",summary.damaged_structures_count],
    ["Buildings intact",summary.intact_structures_count], ["Restricted road links",summary.blocked_road_segments],
    ["Caution road links",summary.caution_road_segments], ["Estimated debris zones",summary.debris_scatter_zones_generated],
    ["Essential facilities",summary.essential_facilities_count], ["Facilities overlapping damage",summary.essential_facilities_with_damage_overlap]];
  if (!data.event_time_utc && summary.assumed_damaged_count != null) {
    entries.splice(2, 0, ["Of which assumed damaged", summary.assumed_damaged_count]);
  }
  const zones = [["Critical","critical"],["High","high"],["Medium","moderate"],["Low","low"],["Minimal","minimal"]];
  $("zone-breakdown").replaceChildren(...(summary.total_grid_cells_assessed ? zones.map(([label, key]) => {
    const item = document.createElement("span");
    item.textContent = label + " " + (summary[key + "_severity_zones"] ?? 0);
    return item;
  }) : []));
  configureOptical((data.event_time_utc || data.experimental ? data.optical_previews : preset.reference_previews ?? data.optical_previews) ?? {}, assetBase);
  if (data.event_time_utc) $("optical-controls").lastElementChild?.click();
  $("metrics").replaceChildren(...(data.summary && !data.experimental ? entries.map(([label,value]) => {
    const card = document.createElement("div"); card.className = "metric";
    const amount = document.createElement("strong"); amount.textContent = value ?? "—";
    card.append(amount,label); return card;
  }) : []));
  $("notes").replaceChildren(...(data.notes ?? []).map((text) => {
    const paragraph = document.createElement("p"); paragraph.textContent = text; return paragraph;
  }));
}

function showStatus(title, message, step, error = false) {
  $("status").hidden = false;
  $("status").dataset.error = error;
  $("step").textContent = title;
  $("message").textContent = message;
  $("progress").hidden = step === undefined;
  if (step !== undefined) $("progress").value = step;
}

function payload(savedOnly) {
  return {location:preset.location,type:preset.type,bounds,before:dates.slice(0,2).map((input) => input.value),
    after:dates.slice(2).map((input) => input.value),saved_only:savedOnly};
}

function exactPreset() {
  return bounds.every((n,i) => n === preset.bounds[i]) &&
    dates.every((input,i) => input.value === [...preset.before,...preset.after][i]);
}

async function assess(savedOnly, recent = false, live = false, retryId = null) {
  if (busy) return;
  if (!live && !recent && !$("form").reportValidity()) return;
  const event = new Date($("occurred").value);
  const latestSaved = live && savedOnly && !$("occurred").value;
  if (live && !latestSaved && (!(event < new Date()) || !$("live-type").value.trim())) {
    showStatus("Live assessment", "Enter a past disaster time and type.", undefined, true);
    return;
  }
  busy = true;
  setPicking(false);
  clearResult();
  if (live) { $("imagery").hidden = true; configureOptical({}); }
  const controls = [...dates,...["run","saved","full-grid","live","live-saved","occurred","live-type","recent-saved","pick","reset","event"].map($)];
  controls.forEach((element) => { element.disabled = true; });
  let stage = "Assessment";
  try {
    if (!live && !recent && savedOnly && preset.run && exactPreset()) {
      const base = "/saved/" + preset.key;
      showResult(await request(base + "/map.geojson"), base);
      showStatus(preset.partial ? "Saved AI damage only" : "Saved result",
        (preset.partial ? "Roads were unavailable, so severity and routing did not finish. Run " : "Loaded from disk. Run ") + preset.run);
      return;
    }
    showStatus(savedOnly ? "Finding saved result" : "Starting assessment", "", 0);
    // The local Studio server owns the saved archive and supports blank event times.
    const runBase = live && savedOnly ? "" : apiBase;
    const run = await request(runBase + "/admin/assessments", {
      ...(retryId ? {optical_retry: retryId} : {}),
      ...payload(savedOnly), sensor_mode: recent ? "optical_pair" : "paired",
      force_full_predictions: !recent && $("full-grid").checked,
      ...(live ? {sensor_mode: "live", type: $("live-type").value.trim(), event_time_utc: latestSaved ? null : event.toISOString()} : {})
    });
    const endpoint = runBase + "/admin/assessments/" + run.id;
    for (;;) {
      const status = await request(endpoint);
      stage = stages[status.step] ?? "Assessment";
      if (status.state === "waiting") {
        showStatus("Waiting for verified imagery", status.message + ($("monitor").checked ? " Retrying in 30 minutes." : ""));
        if ($("monitor").checked) retryTimer = setTimeout(() => assess(false, false, true), 1800000);
        break;
      }
      if (status.state === "complete") {
        showResult(await request(endpoint + "/map"), endpoint);
        showStatus(result.experimental ? "Unvalidated experimental preview" : savedOnly ? "Saved result" : "Assessment complete", "Run " + run.id, 8);
        break;
      }
      if (status.state === "failed") {
        if (status.optical_retry) {
          const retry = $("optical-retry");
          retry.hidden = false;
          retry.onclick = () => assess(false, true, false, run.id);
        }
        try { showResult(await request(endpoint + "/map"), endpoint); } catch { /* No partial map was published. */ }
        throw new Error(status.message + " Run " + run.id);
      }
      showStatus(stage,status.message,status.step);
      await new Promise((resolve) => setTimeout(resolve,1100));
    }
  } catch (error) {
    showStatus(stage,error.message,undefined,true);
  } finally {
    controls.forEach((element) => { element.disabled = false; });
    busy = false;
  }
}

function configureOptical(previews, base) {
  const phases = Object.keys(previews);
  $("optical").hidden = !phases.length || (!base && !phases.every((phase) => previews[phase].url || previews[phase].path));
  $("optical-title").textContent = (!result?.event_time_utc && !result?.experimental && preset?.reference_previews) || phases.some((phase) => previews[phase].path) ? "Reference imagery" : "Optical imagery";
  $("optical-images").replaceChildren();
  if ($("optical").hidden) return;
  $("optical-controls").replaceChildren(...[...phases, ...(phases.length === 2 ? ["compare"] : [])].map((mode) => {
    const button = document.createElement("button");
    button.textContent = mode[0].toUpperCase() + mode.slice(1);
    button.onclick = () => {
      for (const control of $("optical-controls").children) control.setAttribute("aria-pressed", String(control === button));
      $("optical-images").replaceChildren(...(mode === "compare" ? phases : [mode]).map((phase) => {
        const figure = document.createElement("figure");
        const image = document.createElement("img");
        const caption = document.createElement("figcaption");
        caption.textContent = (phase === "before" ? "Before" : "After") + " · " + (previews[phase].date ?? "Date unavailable");
        image.alt = caption.textContent;
        image.src = previews[phase].url ?? previews[phase].path ?? (base + "/" + previews[phase].file);
        if (previews[phase].credit) caption.append(" · " + previews[phase].credit);
        const enlarge = document.createElement("button");
        enlarge.type = "button";
        enlarge.className = "optical-thumbnail";
        enlarge.setAttribute("aria-label", "Enlarge " + image.alt);
        enlarge.append(image);
        enlarge.onclick = () => {
          const expanded = $("optical-viewer-image");
          expanded.src = image.src;
          expanded.alt = image.alt;
          $("optical-viewer-caption").textContent = caption.textContent;
          $("optical-viewer").showModal();
        };
        figure.append(enlarge, caption);
        return figure;
      }));
    };
    return button;
  }));
}

function openLatestImagery() {
  $("latest-status").textContent = "";
  $("latest-result").replaceChildren();
  $("latest-bounds").textContent = bounds.map((value) => value.toFixed(5)).join(", ") + " (W, S, E, N)";
  $("latest-region").disabled = !map?.getSource("area");
  $("latest-viewer").showModal();
}

async function fetchLatestImagery() {
  const button = $("latest-fetch");
  button.disabled = true;
  $("latest-status").textContent = "Checking for at least 90% usable area…";
  const output = $("latest-result");
  output.replaceChildren();
  try {
    const data = await request(apiBase + "/admin/latest-imagery", {bounds});
    const scene = data.scene;
    $("latest-status").textContent = scene ? (data.cached ? "Saved preview (no new search). " : "") + "Usable area: " + scene.valid_percent.toFixed(1) + "% (" + scene.provider + ")" : "No image with at least 90% verified usable area retrieved in the last 30 days.";
    for (const [label, value] of [
      ["Requested (UTC)", data.requested_at],
      ...(scene ? [["Captured (UTC)", scene.captured_at], ["Scene ID", scene.id]] : []),
    ]) {
      const row = document.createElement("p");
      row.textContent = label + " · " + value;
      output.append(row);
    }
    if (scene?.preview_png) {
      const image = document.createElement("img");
      image.alt = "Copernicus Sentinel-2 image cropped to your selected area";
      image.onerror = () => { image.replaceWith(document.createTextNode("Scene found. Copernicus preview could not be loaded.")); };
      image.src = "data:image/png;base64," + scene.preview_png;
      image.onclick = () => {
        $("optical-viewer-image").src = image.src;
        $("optical-viewer-caption").textContent = "Sentinel-2 crop, enlarged for viewing. RGB resolution about 10 m per pixel.";
        $("optical-viewer").showModal();
      };
      output.append(image, "Click to enlarge. Sentinel-2 RGB has about 10 m per pixel.");
    } else if (scene) {
      output.append(scene.preview_error ?? "Scene found. The cropped image is unavailable.");
    }
  } catch (error) {
    $("latest-status").textContent = error.message;
  } finally {
    button.disabled = false;
  }
}

async function init() {
  // Use the Flutter API when running together. Keep standalone Studio usable offline.
  const shared = "http://127.0.0.1:8090";
  try {
    const response = await fetch(shared + "/admin/assessment-modes", {
      cache: "no-store", signal: AbortSignal.timeout(1200)
    });
    if (response.ok && (await response.json()).live) apiBase = shared;
  } catch {
    apiBase = "";
  }
  const hiddenPresets = new Set(["goalpara", "antakya", "venezuela"]);
  presets = (await request("/presets.json")).filter(({key}) => !hiddenPresets.has(key));
  $("event").replaceChildren(...presets.map(({key,title}) => new Option(title,key)));
  selectPreset();
  $("latest-open").disabled = false;
  $("latest-open").onclick = openLatestImagery;
  $("latest-fetch").onclick = fetchLatestImagery;
  $("latest-region").onclick = () => {
    $("latest-viewer").close();
    reopeningLatest = true;
    setPicking(true);
  };
  $("event").onchange = selectPreset;
  $("reset").onclick = selectPreset;
  $("fit").onclick = () => { if (coverage) fit(coverage); };
  $("back-to-assessment").onclick = () => showFeatureReport(false);
  $("unclassified-as-damaged").onchange = () => {
    if (!result?.event_time_utc) standardUnknownColor = $("unclassified-as-damaged").checked;
    displayLayers();
  };
  $("zone").textContent = Intl.DateTimeFormat().resolvedOptions().timeZone;
  $("live").onclick = () => assess(false, false, true);
  $("live-saved").onclick = () => assess(true, false, true);
  for (const id of ["monitor","occurred","live-type","pick"]) {
    $(id).addEventListener(id === "pick" ? "click" : "input", () => clearTimeout(retryTimer));
  }
  $("recent-saved").onclick = () => assess(true, true);
  $("saved").onclick = () => assess(true);
  $("form").onsubmit = (event) => { event.preventDefault(); assess(false); };
  $("pick").onclick = () => {
    reopeningLatest = false;
    if (map?.getSource("area")) setPicking(!picking);
    else mapMessage("Wait for the map to finish loading.");
  };
  dates.forEach((input) => input.addEventListener("change", () => {
    clearResult();
    $("status").hidden = true;
  }));
  try { setupMap(); } catch (error) { mapMessage("Map unavailable: " + error.message); }
}

init().catch((error) => showStatus("Could not start the Studio", error.message, undefined, true));
