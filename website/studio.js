"use strict";

const $ = (id) => document.getElementById(id);
const dates = ["before-start", "before-end", "after-start", "after-end"].map($);
const stages = ["Check setup", "Discover local imagery", "Acquire imagery", "Align rasters",
  "Run AI inference", "Load roads and facilities", "Calculate severity", "Publish layers"];
const empty = {type: "FeatureCollection", features: []};
const groups = {
  severity: ["Severity", ["severity-fill", "severity-edge"]],
  damage: ["AI damage", ["damage-fill", "damage-edge"]],
  debris: ["Debris", ["debris-glow", "debris-fill", "debris-edge"]],
  road: ["Roads", ["roads"]],
  facility: ["Facilities", ["facilities-fill", "facilities-edge", "facility-points"]]
};
const interactive = ["debris-fill", "damage-fill", "facility-points", "facilities-fill", "roads", "severity-fill"];
let map, presets, preset, bounds, coverage, result, picking = false, corner, busy = false;
const visible = new Set(["damage"]);

async function request(url, payload) {
  const response = await fetch(url, payload === undefined ? {} : {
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
  preset = presets.find((item) => item.key === $("event").value);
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
    style: {version: 8, sources: {
      imagery: {type: "raster", tiles: ["https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"],
        tileSize: 256, maxzoom: 19, attribution: "Imagery: Esri, Maxar, Earthstar Geographics, GIS User Community"}
      ,
      places: {type: "raster",
        tiles: ["https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}"],
        tileSize: 256, maxzoom: 16, attribution: "Place names: Esri, DeLorme, AND"
      }
    }, layers: [{id: "imagery", type: "raster", source: "imagery", paint: {"raster-brightness-max": 0.86}}]}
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
    const damage = ["match", ["get","damage_class"],"intact","#16a6df","no-damage","#16a6df","damaged","#ee414e","#b4beca"];
    layer("severity-fill","fill","features",{"fill-color":severity,"fill-opacity":["match",["get","severity_zone"],"MINIMAL",0.035,"LOW",0.09,0.22]},kind("severity"));
    layer("severity-edge","line","features",{"line-color":severity,"line-opacity":0.32,"line-width":1},kind("severity"));
    layer("damage-fill","fill","features",{"fill-color":damage,"fill-opacity":0.84},kind("damage"));
    layer("damage-edge","line","features",{"line-color":damage,"line-width":0.7},kind("damage"));
    layer("debris-glow","line","features",{"line-color":"#ff9a37","line-width":5,"line-blur":3,"line-opacity":0.28},kind("debris"));
    layer("debris-fill","fill","features",{"fill-color":"#ff9a37","fill-opacity":0.10},kind("debris"));
    layer("debris-edge","line","features",{"line-color":"#ffd682","line-width":1.3},kind("debris"));
    layer("roads","line","features",{"line-color":["case",["==",["get","is_blocked"],true],"#ff547b","#91bad6"],
      "line-width":["case",["==",["get","is_blocked"],true],3,1.3]},kind("road"));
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
    layer("selected-region","line","area",{"line-color":"#80dcff","line-width":2,"line-dasharray":[3,2]});
    layer("assessed-coverage","line","coverage",{"line-color":"#bd9aff","line-width":2.5});
    map.addLayer({id: "place-labels", type: "raster", source: "places"});
    const labels = $("place-labels");
    labels.disabled = false;
    const updateLabels = () => map.setLayoutProperty(
      "place-labels", "visibility", labels.checked ? "visible" : "none"
    );
    labels.addEventListener("change", updateLabels);
    updateLabels();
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
    return;
  }
  const layers = interactive.filter((id) => map.getLayoutProperty(id,"visibility") !== "none");
  if (!layers.length) return;
  const hits = map.queryRenderedFeatures(event.point, {layers});
  const priority = ["facility","damage","road","severity","debris"];
  const props = priority.map((kind) => hits.find((f) => f.properties.kind === kind)).find(Boolean)?.properties;
  if (!props) return;
  const details = $("inspection");
  const title = document.createElement("strong");
  const text = {
    severity: [props.severity_zone + " severity", "Score " + props.severity_score,
      "Predicted structures: " + props.total_buildings, "Road access: " + props.isolation_status],
    damage: ["Model-predicted structure", props.damage_class],
    debris: ["Estimated debris", "Buffer radius: " + Math.round(props.scatter_radius_m) + " m"],
    road: ["Road", props.is_blocked ? "Modeled restriction" : "No modeled restriction"],
    facility: ["Mapped facility", props.name || props.amenity || props.power || "Infrastructure"]
  }[props.kind];
  title.textContent = text[0];
  details.replaceChildren(title, ...text.slice(1).map((value) => {
    const row = document.createElement("div"); row.textContent = value; return row;
  }));
}

function displayLayers() {
  for (const item of document.querySelectorAll("[data-legend-layer]")) {
    item.hidden = !result || !visible.has(item.dataset.legendLayer);
  }
  $("coverage-key").hidden = !coverage;
  $("layers").replaceChildren(...Object.entries(groups).map(([key,[label,ids]]) => {
    const active = visible.has(key);
    for (const id of ids) if (map?.getLayer(id)) map.setLayoutProperty(id,"visibility",active ? "visible" : "none");
    const button = document.createElement("button");
    button.textContent = label;
    button.setAttribute("aria-pressed", String(active));
    button.onclick = () => { if (active) visible.delete(key); else visible.add(key); displayLayers(); };
    return button;
  }));
}

function clearResult() {
  result = undefined;
  coverage = undefined;
  $("results").hidden = true;
  displayLayers();
  map?.getSource("features")?.setData(empty);
  map?.getSource("coverage")?.setData(empty);
}

function showResult(data) {
  result = data;
  coverage = data.bbox;
  map?.getSource("features")?.setData(data);
  drawBounds();
  displayLayers();
  $("results").hidden = false;
  $("fit").disabled = !coverage;
  $("inspection").textContent = "Select a map feature to inspect it.";
  const summary = data.summary ?? {};
  const entries = [["Cells assessed",summary.total_grid_cells_assessed],
    ["Medium or higher",(summary.moderate_severity_zones ?? 0)+(summary.high_severity_zones ?? 0)+(summary.critical_severity_zones ?? 0)],
    ["Debris estimates",summary.debris_scatter_zones_generated]];
  $("metrics").replaceChildren(...(data.summary ? entries.map(([label,value]) => {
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

async function assess(savedOnly) {
  if (busy || !$("form").reportValidity()) return;
  busy = true;
  setPicking(false);
  clearResult();
  const controls = [...dates,...["run","saved","pick","reset","event"].map($)];
  controls.forEach((element) => { element.disabled = true; });
  let stage = "Assessment";
  try {
    if (savedOnly && preset.run && exactPreset()) {
      showResult(await request("/saved/" + preset.key + "/map.geojson"));
      showStatus("Saved result", "Loaded from disk. Run " + preset.run);
      return;
    }
    showStatus(savedOnly ? "Finding saved result" : "Starting assessment", "", 0);
    const run = await request("/admin/assessments",payload(savedOnly));
    const endpoint = "/admin/assessments/" + run.id;
    for (;;) {
      const status = await request(endpoint);
      stage = stages[status.step] ?? "Assessment";
      if (status.state === "complete") {
        showResult(await request(endpoint + "/map"));
        showStatus(savedOnly ? "Saved result" : "Assessment complete", "Run " + run.id, 8);
        break;
      }
      if (status.state === "failed") {
        try { showResult(await request(endpoint + "/map")); } catch { /* No partial map was published. */ }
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

async function init() {
  presets = await request("/presets.json");
  $("event").replaceChildren(...presets.map(({key,title}) => new Option(title,key)));
  selectPreset();
  $("event").onchange = selectPreset;
  $("reset").onclick = selectPreset;
  $("fit").onclick = () => { if (coverage) fit(coverage); };
  $("saved").onclick = () => assess(true);
  $("form").onsubmit = (event) => { event.preventDefault(); assess(false); };
  $("pick").onclick = () => {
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
